"""지표 5 — 심은 신호 복원. 사전등록: prereg/COMMON.md 지표 5.

"같은 파이프라인에 알려진 세기(1σ·3σ·8σ·20σ)의 1차원 신호를 심어 되찾는 AUC.
 `label_audit.py` 가 쓴 그 방식과 같다."

실제 특징 행렬(차원·공분산이 실제)에 **합성 신호**를 심고 **합성 라벨**로 학습해
held-out(시험지 A 행) 에서 되찾는 AUC 를 잰다.

심는 방식: 표준화 공간에서 단위벡터 u 를 골라  Z <- Z + sigma * g_i * u.
라벨은 그 잠재값 g 에서 만든다. **통제 변수는 방향이 아니라 rho(g, log단어수) 다** —
M3 의 잔차화는 '길이로 예측되는 성분' 을 지우므로, g 가 길이와 무상관이면 심은 신호는
애초에 지워질 대상이 아니다. (첫 구현은 방향을 u_len 으로 바꿨는데 그게 틀렸다.)

  팔 A (등록판)  좌표축 e_0 · g = y − p (라벨 무작위, 길이와 무상관). sigma 격자.
  팔 B (탐색)    u = u_orth 고정 · g 를 두 가지로:
                   len   g = −z(log단어수)  = 신호가 곧 길이 (짧을수록 robust)
                   indep g = 독립 난수      = 길이와 무상관
                 -> M3 는 len 칸을 **지워야** 하고 indep 칸은 **보존해야** 한다.
                    둘 다 지우면 과잉 제거, 둘 다 보존하면 계측기 자체가 안 듣는 것이다.
  팔 C (탐색)    u_orth · g 독립 · **라벨에 k=8 이항 잡음**을 넣는다.
                 -> 잡음 없는 라벨에서는 soft(M1)·신뢰도가중(M2)이 구조상 B0 과 같아지므로
                    그 둘이 의미를 갖는 유일한 조건이다.

팔 C 의 생성 모형 (우리 라벨 생성 규칙을 그대로 모사, base_acc = 1.0):
    r_i = Phi(g_i + c)                샘플 하나가 변형에서 정답을 유지할 확률
    n_hit[t] ~ Binomial(8, r_i)       유형 t = 1..3
    md_i = 1 − min_t n_hit[t]/8  ->  관측 라벨 = 1 (md<=0.10 = 세 유형 8/8) ·
                                      제외 (md=0.125 = 최소 7/8) · 0 (md>=0.25)
    **참 라벨** = k=inf 극한: md_inf = 1 − r_i -> 1 (r>=0.90) · 0 (r<=0.75) · 제외
  c 는 관측 robust 비율이 그 모델의 실제 robust 비율과 같아지도록 수치로 맞춘다
  (안 맞추면 관측 라벨이 거의 전부 spurious 가 되어 학습이 불가능하다 — 스모크에서 확인).
학습은 관측 라벨로, 평가는 참 라벨로 한다 = "해상도 1/k 잡음을 뚫고 참값을 되찾나".

실행: .venv/Scripts/python.exe analysis/aaai_planted.py [--reps 5]
출력: experiments/results/aaai/planted.json · aaai_planted_report.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm as _norm
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
OUT = ROOT / "experiments/results/aaai"

import aaai_data as D          # noqa: E402
import aaai_probe as P         # noqa: E402
from probe_final_eval import auc_of  # noqa: E402

SIGMAS = [1.0, 3.0, 8.0, 20.0]
LO, HI = D.LO, D.HI
R_HI, R_LO = 1.0 - LO, 1.0 - HI        # 참 라벨 경계: r>=0.90 robust · r<=0.75 spurious
NT, KK = 3, 8                          # 변형 유형 수 · 샘플 수


def zs(v):
    v = np.asarray(v, dtype=float)
    s = v.std()
    return (v - v.mean()) / (s if s > 1e-12 else 1.0)


def dirs(Ztr, lw_tr, seed=0):
    """표준화 공간의 두 방향(단위벡터): 좌표축 e_0 · 길이 방향에 직교한 u_orth."""
    d = Ztr.shape[1]
    e = np.zeros(d)
    e[0] = 1.0
    A = np.column_stack([np.ones(len(lw_tr)), lw_tr])
    B, *_ = np.linalg.lstsq(A, Ztr, rcond=None)
    u_len = B[1]
    nl = np.linalg.norm(u_len)
    u_len = u_len / nl if nl > 1e-12 else e.copy()
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(d)
    v = v - u_len * float(v @ u_len)
    return dict(dim=e, orth=v / np.linalg.norm(v)), u_len


def solve_c(p_target, n=20000, seed=0):
    """E_g[ Phi(g+c)^(NT*KK) ] = p_target 을 만족하는 c (이분법)."""
    g = np.random.default_rng(seed).standard_normal(n)
    lo, hi = -6.0, 12.0
    for _ in range(60):
        c = 0.5 * (lo + hi)
        v = float(np.mean(np.clip(_norm.cdf(g + c), 0, 1) ** (NT * KK)))
        if v < p_target:
            lo = c
        else:
            hi = c
    return 0.5 * (lo + hi)


def noisy(g, c, rng):
    """심은 잠재값 -> (관측 라벨, soft, 참 라벨)."""
    r = np.clip(_norm.cdf(g + c), 0.0, 1.0)
    hits = rng.binomial(KK, r, size=(NT, len(g)))
    soft = hits.min(axis=0) / KK
    md = 1.0 - soft
    y_obs = np.where(md <= LO, 1, np.where(md >= HI, 0, -1))
    y_true = np.where(r >= R_HI, 1, np.where(r <= R_LO, 0, -1))
    return y_obs, soft, y_true


def latent(kind, n, lw, p, rng):
    """팔별 잠재값 g 와 (잡음 없는 경우의) 라벨."""
    if kind == "dim":                                  # 팔 A: 라벨 무작위, g = y − p
        y = (rng.random(n) < p).astype(int)
        return y - p, y
    if kind == "len":                                  # 신호가 곧 길이 (짧을수록 robust)
        g = -zs(lw)
    else:                                              # 길이와 무상관
        g = rng.standard_normal(n)
    thr = np.quantile(g, 1.0 - p)                      # 상위 p 비율 = robust
    return g, (g >= thr).astype(int)


def one(tr, te, variant, u, sig, kind, mode, c_off, seed):
    """한 칸: 심기 -> 라벨 -> 학습 -> held-out 참 라벨 AUC. rho(g, lw) 도 돌려준다."""
    rng = np.random.default_rng(seed)
    sc = StandardScaler().fit(tr["X"])
    Ztr, Zte = sc.transform(tr["X"]), sc.transform(te["X"])
    lw_tr = np.log(np.maximum(1, tr["words"]))
    lw_te = np.log(np.maximum(1, te["words"]))
    n, m = len(Ztr), len(Zte)
    p = float(np.mean(tr["y"]))

    g_tr, y_tr = latent(kind, n, lw_tr, p, rng)
    g_te, y_te = latent(kind, m, lw_te, float(np.mean(te["y"])), rng)
    rho = float(np.corrcoef(g_tr, lw_tr)[0, 1])

    if mode == "clean":
        soft_tr, y_eval, keep = y_tr.astype(float), y_te, np.ones(n, bool)
    else:
        y_obs, soft_tr, _ = noisy(g_tr, c_off, rng)
        _, _, y_eval = noisy(g_te, c_off, rng)
        y_tr, keep = y_obs, y_obs >= 0

    Xtr2 = (Ztr + sig * np.outer(g_tr, u)) * sc.scale_ + sc.mean_
    Xte2 = (Zte + sig * np.outer(g_te, u)) * sc.scale_ + sc.mean_

    ev = np.asarray(y_eval) >= 0
    if keep.sum() < 8 or ev.sum() < 8:
        return float("nan"), rho
    yk = np.asarray(y_tr)[keep]
    if len(set(yk.tolist())) < 2 or int(min(np.bincount(yk, minlength=2))) < 2:
        return float("nan"), rho
    sub = dict(X=Xtr2[keep], y=yk, soft=np.asarray(soft_tr)[keep], words=tr["words"][keep])
    tes = dict(X=Xte2, y=y_eval, words=te["words"])
    s, _, _ = P.test_a(sub, tes, variant, seed=0)
    return float(auc_of(np.asarray(y_eval)[ev], s[ev])), rho


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="b0,m1,m2,m3,m5")
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    variants = [v.strip() for v in a.variants.split(",") if v.strip()]

    L, res, rhos = [], {}, {}

    def say(s=""):
        print(s, flush=True)
        L.append(s)

    say("지표 5 — 심은 신호 복원 (사전등록 prereg/COMMON.md 지표 5)")
    say("팔 A 등록판 · 팔 B 탐색(잠재값이 길이인가 vs 무상관인가) · 팔 C 탐색(k=8 라벨 잡음)")
    say("반복 %d회 · 평가는 held-out(시험지 A 33행) 의 **참 라벨**" % a.reps)
    say("=" * 98)

    data = {}
    for m in D.MODELS:
        tr, te = D.load_train(m), D.load_testA(m)
        D.check_no_leak(tr, te)
        sc = StandardScaler().fit(tr["X"])
        us, u_len = dirs(sc.transform(tr["X"]), np.log(np.maximum(1, tr["words"])))
        p = float(np.mean(tr["y"]))
        c = solve_c(p)
        data[m] = (tr, te, us, c)
        say("%-28s d=%-5d robust 비율 %.3f -> 팔 C 보정 c = %+.3f · |u_orth·u_len| = %.1e"
            % (m, tr["X"].shape[1], p, c, abs(float(us["orth"] @ u_len))))
    say()

    arms = [("A", "dim", "clean"), ("B", "len", "clean"), ("B", "indep", "clean"),
            ("C", "indep", "noisy")]

    for arm, kind, mode in arms:
        say("#" * 98)
        say("## 팔 %s — 잠재값 %s · 라벨 %s"
            % (arm, kind, "잡음 없음" if mode == "clean" else "k=8 이항 잡음"))
        say()
        say("%-6s %s" % ("변종", "".join("%15s" % ("sigma=%g" % s) for s in SIGMAS)))
        say("-" * 68)
        for v in variants:
            cells = []
            for sig in SIGMAS:
                vals, rs = [], []
                for m in D.MODELS:
                    tr, te, us, c = data[m]
                    u = us["dim"] if kind == "dim" else us["orth"]
                    for r in range(a.reps):
                        au, rho = one(tr, te, v, u, sig, kind, mode, c, seed=100 * r + 7)
                        rs.append(rho)
                        if not np.isnan(au):
                            vals.append(au)
                key = "%s|%s|%s|%s|%g" % (arm, kind, mode, v, sig)
                rhos[key] = float(np.mean(rs)) if rs else float("nan")
                if vals:
                    res[key] = dict(mean=float(np.mean(vals)), sd=float(np.std(vals)),
                                    n=len(vals))
                    cells.append("%.3f+-%.3f" % (np.mean(vals), np.std(vals)))
                else:
                    cells.append("(유효 0)")
            say("%-6s %s" % (v.upper(), "".join("%15s" % c for c in cells)))
        k0 = "%s|%s|%s|%s|%g" % (arm, kind, mode, variants[0], SIGMAS[0])
        say()
        say("   rho(잠재값 g, log단어수) = %+.3f" % rhos.get(k0, float("nan")))
        say()

    # 왜 팔 A 는 납작한가 — 파이프라인이 심은 방향을 얼마나 남기나
    say("#" * 98)
    say("## 진단 — PCA 24 가 심은 방향을 얼마나 남기나  [탐색]")
    say()
    say("팔 A(좌표축 e_0)와 팔 B(조밀한 u_orth)는 같은 sigma 인데 결과가 크게 다르다.")
    say("기제 후보: StandardScaler 가 분산 우위를 없앤 뒤 PCA 는 **분산으로** 성분을 고르므로")
    say("신호가 한 좌표에 몰려 있으면(희소) 3584 분의 1 이 되어 버려진다. 직접 잰다 —")
    say("심은 데이터를 표준화·PCA 한 뒤 그 방향이 24성분 부분공간에 남은 에너지 비율이다.")
    say()
    say("%-28s %8s %14s %14s" % ("모델", "sigma", "e_0 (희소)", "u_orth (조밀)"))
    say("-" * 68)
    from sklearn.decomposition import PCA as _PCA
    from probe_final_eval import NPC as _NPC
    keep_e = {}
    for m in D.MODELS:
        tr, te, us, c = data[m]
        sc0 = StandardScaler().fit(tr["X"])
        Z0 = sc0.transform(tr["X"])
        lw0 = np.log(np.maximum(1, tr["words"]))
        p0 = float(np.mean(tr["y"]))
        for sig in (1.0, 20.0):
            row = []
            for nm in ("dim", "orth"):
                rng0 = np.random.default_rng(7)
                g0, _ = latent("dim" if nm == "dim" else "indep", len(Z0), lw0, p0, rng0)
                X2 = (Z0 + sig * np.outer(g0, us[nm])) * sc0.scale_ + sc0.mean_
                sc2 = StandardScaler().fit(X2)
                Z2 = sc2.transform(X2)
                npc = int(min(_NPC, Z2.shape[0] - 1, Z2.shape[1]))
                pc = _PCA(npc, random_state=0).fit(Z2)
                #  표준화 뒤의 심은 방향 (원 공간 방향을 새 스케일로 옮긴다)
                w = us[nm] * sc0.scale_ / sc2.scale_
                w = w / np.linalg.norm(w)
                frac = float(np.sum((pc.components_ @ w) ** 2))
                row.append(frac)
                keep_e["%s|%s|%g" % (m, nm, sig)] = frac
            say("%-28s %8g %13.3f %14.3f" % (m, sig, row[0], row[1]))
    say()
    say("1.0 이면 그 방향이 24성분 안에 온전히 들어 있다는 뜻이고, 0 에 가까우면 버려졌다.")
    say()

    # 핵심 대조
    say("#" * 98)
    say("## 핵심 대조 — M3(길이 제거)가 두 조건에서 신호를 얼마나 잃나  [탐색]")
    say()
    say("%-7s %26s %26s" % ("sigma", "잠재값 = 길이 (M3-B0)", "잠재값 무상관 (M3-B0)"))
    say("-" * 62)
    for sig in SIGMAS:
        row = []
        for kind in ("len", "indep"):
            b = res.get("B|%s|clean|b0|%g" % (kind, sig))
            t = res.get("B|%s|clean|m3|%g" % (kind, sig))
            row.append("%+.3f (%.3f->%.3f)" % (t["mean"] - b["mean"], b["mean"], t["mean"])
                       if b and t else "—")
        say("%-7s %26s %26s" % ("%g" % sig, row[0], row[1]))
    say()
    say("설계대로면 왼쪽은 크게 음수(길이 신호를 지운다)·오른쪽은 0 근처(무상관 신호는 보존).")
    say("왼쪽이 0 근처면 **계측기가 안 듣는 것**이고, 오른쪽도 음수면 **과잉 제거**다.")
    say("실제 데이터에서 M3 가 0.628 -> 0.545 로 떨어진 것을 '길이였다' 로 읽으려면")
    say("왼쪽만 음수여야 한다.")
    say()
    say("## 한계")
    say()
    say("* 팔 A·B 의 라벨은 **잡음이 없다** -> soft(M1)·신뢰도가중(M2)이 구조상 B0 과 같아진다.")
    say("  그 두 방법을 재는 칸은 팔 C 하나뿐이다.")
    say("* **팔 C 가 M2 에 불리하게 치우쳐 있다 — 이 칸으로 M2 를 기각하면 안 된다.**")
    say("  팔 C 는 base_acc = 1.0 으로 고정했다. 그러면 robust <=> max_drop=0 <=> soft=1.0 이")
    say("  되어 robust 클래스의 soft 가 **한 값으로 붕괴**하고, 클래스 질량 보정 뒤 남는")
    say("  '클래스 안 재분배' 가 그쪽에서 0 이 된다. 실제 라벨은 robust 행도 base_acc 가")
    say("  달라(soft 0.5~1.0) 클래스 안 가중치가 3.8~4.8배 퍼진다 — 그래서 실제 데이터의")
    say("  M2 는 무효가 아니고 +0.008 이다. 팔 C 의 M2 = B0 은 시뮬레이션의 성질이다.")
    say("* 심은 신호는 **선형·1차원**이다. 실제 신호가 비선형이면 이 표는 상한도 하한도 아니다.")
    say("* 팔 B 의 len 조건은 라벨이 길이로 **완전히** 정해진다(rho = -1 쪽). 실제 데이터의")
    say("  길이-라벨 관계는 AUC 0.67 수준이므로 이 칸은 극단 조건이다.")
    say("* held-out 이 33행이라 n=33 밴드 폭이 그대로 적용된다 — sigma 작은 칸은 해상도 밖이다.")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT.parent / "aaai_planted_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (OUT / "planted.json").write_text(
        json.dumps(dict(auc=res, rho=rhos), ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n[기록] %s" % (OUT.parent / "aaai_planted_report.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
