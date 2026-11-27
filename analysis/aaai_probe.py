"""AAAI M1~M5 공통 하네스 — B0 기준선과 변종을 **같은 폴드·같은 분류기**로 비교한다 (GPU 0).

사전등록: `prereg/COMMON.md` · `prereg/M1.md` · `prereg/M3.md`

바뀌는 것은 하나씩이다:
  B0  하드 라벨 y · 특징 그대로
  M1  soft 타깃(= clip(base_acc − max_drop, 0, 1)) · 표본 복제로 soft BCE 와 동치
  M2  라벨 신뢰도 가중 (이항 분산의 역수)
  M3  특징에서 log(단어수) 를 **폴드 학습분 계수로** 잔차화
  M5  M1 + M2 + M3

파이프라인은 전부 같다: StandardScaler → (M3 면 잔차화) → PCA 24 → ℓ2 로지스틱.
C 는 폴드 학습분 내부 CV 로만 고른다. 층은 **L//2 고정**(시험지 A 가 그 층만 떠 있다).

주지표 = 시험지 A(주최측 33문제) AUC. 그 null 은 **점수를 고정하고 라벨만 섞는다** —
시험지 A 의 점수는 주최측 라벨을 전혀 보지 않고 만들어지므로 재적합이 필요 없다.

사용: .venv/Scripts/python.exe analysis/aaai_probe.py [--variants b0,m1,m3,m5] [--perms 1000]
출력: experiments/results/aaai/probe_<변종>.json · aaai_probe_report.txt
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
OUT_DIR = ROOT / "experiments/results/aaai"

import aaai_data as D                                           # noqa: E402
from probe_final_eval import CS, NPC, auc_of, resid             # noqa: E402

GEN_K = 8.0


# ── 전처리 ────────────────────────────────────────────────────────────
def prep(Xtr, Xte, lw_tr, lw_te, erase):
    """표준화 → (길이 잔차화) → PCA. 전부 **학습분으로만** 적합한다."""
    sc = StandardScaler().fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    info = {}
    if erase:
        A = np.column_stack([np.ones(len(lw_tr)), lw_tr])        # [1, log words]
        B, *_ = np.linalg.lstsq(A, Ztr, rcond=None)              # 차원별 OLS 계수
        Ztr = Ztr - A @ B
        Zte = Zte - np.column_stack([np.ones(len(lw_te)), lw_te]) @ B
        #  계측 게이트: 잔차 특징과 log(단어수) 의 최대 |상관|
        s = Ztr.std(0)
        keep = s > 1e-12
        if keep.any():
            c = np.corrcoef(np.column_stack([lw_tr, Ztr[:, keep]]), rowvar=False)[0, 1:]
            info["max_abs_corr_after"] = float(np.nanmax(np.abs(c)))
        else:
            info["max_abs_corr_after"] = 0.0
    npc = int(min(NPC, Xtr.shape[0] - 1, Xtr.shape[1]))
    pc = PCA(npc, random_state=0).fit(Ztr)
    return pc.transform(Ztr), pc.transform(Zte), info


# ── 표본 만들기 (변종별로 여기만 다르다) ──────────────────────────────
def samples(variant, y, soft):
    """(지역 행 위치, 목표 라벨, 표본 가중치). **입력은 이미 잘라 온 지역 배열**이다.

    전역 인덱스를 섞으면 정렬 가정에 기대는 버그가 생기므로(이 저장소에서 pidx 매칭으로
    한 번 겪었다) 전부 지역 위치로만 다룬다.
    하드: 각 행 1개. soft: 각 행 2개(가중 p 와 1−p) — soft-target BCE 와 **수학적으로 같다**.
    클래스 균형은 두 경우 모두 '유효 클래스 질량의 역수' 로 넣어 B0 과 M1 이 공정하게 비교된다.
    """
    use_soft = variant in ("m1", "m5")
    use_rel = variant in ("m2", "m5")
    n = len(y)
    pos0 = np.arange(n)

    if use_soft:
        pos = np.concatenate([pos0, pos0])
        lab = np.concatenate([np.ones(n), np.zeros(n)]).astype(int)
        w = np.concatenate([soft, 1.0 - soft])
    else:
        pos = pos0
        lab = np.asarray(y).astype(int)
        w = np.ones(n, dtype=float)

    if use_rel:
        p = np.clip((GEN_K * soft + 0.5) / (GEN_K + 1.0), 1e-6, 1 - 1e-6)   # Jeffreys 평활
        rel = GEN_K / (p * (1.0 - p))
        rel = rel / rel.mean()
        w = w * (np.concatenate([rel, rel]) if use_soft else rel)

    mass = {c: max(w[lab == c].sum(), 1e-12) for c in (0, 1)}
    w = w * np.array([1.0 / mass[c] for c in lab])
    keep = w > 1e-12
    return pos[keep], lab[keep], w[keep]


def fit_score(Ztr, Zte, variant, y_loc, soft_loc, C):
    pos, lab, w = samples(variant, y_loc, soft_loc)
    if len(set(lab.tolist())) < 2:
        return np.zeros(len(Zte))
    m = LogisticRegression(C=C, max_iter=5000)
    m.fit(Ztr[pos], lab, sample_weight=w)
    return m.decision_function(Zte)


def pick_C(Ztr, variant, y_loc, soft_loc, seed=0):
    """폴드 학습분 내부 CV 로 C 를 고른다 (외부 라벨 미사용)."""
    y_loc = np.asarray(y_loc)
    kmin = int(min(np.bincount(y_loc, minlength=2)))
    if kmin < 2:
        return CS[0]
    inner = list(StratifiedKFold(min(4, kmin), shuffle=True, random_state=seed).split(Ztr, y_loc))
    best, bestC = -1.0, CS[0]
    for C in CS:
        s = np.zeros(len(y_loc))
        for itr, ite in inner:
            s[ite] = fit_score(Ztr[itr], Ztr[ite], variant,
                               y_loc[itr], soft_loc[itr], C)
        a = auc_of(y_loc, s)
        if not np.isnan(a) and a > best:
            best, bestC = a, C
    return bestC


# ── 평가 ──────────────────────────────────────────────────────────────
def self_cv(tr, variant, folds=5, seed=0):
    """자체 라벨 문제 단위 CV → 폴드 밖 점수 · AUC."""
    y, soft, X = tr["y"], tr["soft"], tr["X"]
    lw = np.log(np.maximum(1, tr["words"]))
    kmin = int(min(np.bincount(y, minlength=2)))
    if kmin < 2:
        return float("nan"), np.zeros(len(y)), []
    outer = list(StratifiedKFold(min(folds, kmin), shuffle=True, random_state=seed).split(X, y))
    s = np.zeros(len(y))
    picks = []
    for a, b in outer:
        Ztr, Zte, _ = prep(X[a], X[b], lw[a], lw[b], variant in ("m3", "m5"))
        C = pick_C(Ztr, variant, y[a], soft[a], seed)
        picks.append(C)
        s[b] = fit_score(Ztr, Zte, variant, y[a], soft[a], C)
    return auc_of(y, s), s, picks


def test_a(tr, te, variant, seed=0):
    """시험지 A: 자체 라벨 **전체**로 적합 → 공식 33문제 점수."""
    y, soft, X = tr["y"], tr["soft"], tr["X"]
    lw_tr = np.log(np.maximum(1, tr["words"]))
    lw_te = np.log(np.maximum(1, te["words"]))
    Ztr, Zte, info = prep(X, te["X"], lw_tr, lw_te, variant in ("m3", "m5"))
    C = pick_C(Ztr, variant, y, soft, seed)
    return fit_score(Ztr, Zte, variant, y, soft, C), C, info


def null_fixed(y, s, perms=1000, seed=0):
    """점수 고정 · 라벨만 섞기 → AUC 의 셔플 null (시험지 A 용)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    v = [auc_of(rng.permutation(y), s) for _ in range(perms)]
    v = np.array([x for x in v if not np.isnan(x)])
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def boot_ci(y, s, reps=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, s, n = np.asarray(y), np.asarray(s), len(y)
    v = []
    for _ in range(reps):
        b = rng.integers(0, n, n)
        if len(set(y[b].tolist())) > 1:
            v.append(auc_of(y[b], s[b]))
    v = np.array(v)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="b0,m1,m3,m5")
    ap.add_argument("--perms", type=int, default=1000)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    variants = [v.strip() for v in a.variants.split(",") if v.strip()]

    L = []

    def out(s=""):
        print(s, flush=True)
        L.append(s)

    out("AAAI — B0 vs M1/M2/M3/M5 · 주지표 = 시험지 A(주최측 33문제) AUC")
    out("사전등록 prereg/COMMON.md · M1.md · M3.md · null %d · 부트스트랩 %d" % (a.perms, a.boot))
    out("=" * 92)

    data = {}
    for m in D.MODELS:
        tr, te = D.load_train(m), D.load_testA(m)
        D.check_no_leak(tr, te)
        data[m] = (tr, te)
    out("게이트 통과 — 세 모델 로드 · 학습∩시험지A 겹침 0")

    #  길이 단독 기준선 (학습 없음)
    out()
    out("[길이 단독] 시험지 A 에서 −log(단어수) 의 AUC")
    for m in D.MODELS:
        tr, te = data[m]
        lw = np.log(np.maximum(1, te["words"]))
        out("  %-28s %.3f   (학습셋에서 같은 양: %.3f)"
            % (m, auc_of(te["y"], -lw), auc_of(tr["y"], -np.log(np.maximum(1, tr["words"])))))

    res = {}
    for v in variants:
        out()
        out("#" * 92)
        out("## 변종 %s" % v.upper())
        rows = {}
        for m in D.MODELS:
            tr, te = data[m]
            cv_auc, cv_s, picks = self_cv(tr, v)
            s, C, info = test_a(tr, te, v)
            lw = np.log(np.maximum(1, te["words"]))
            ta = auc_of(te["y"], s)
            lo, hi = null_fixed(te["y"], s, a.perms)
            blo, bhi = boot_ci(te["y"], s, a.boot)
            rho = spearman(s, lw)
            ra = auc_of(te["y"], resid(s, lw))
            rows[m] = dict(testA=ta, null=[lo, hi], boot=[blo, bhi], selfcv=cv_auc,
                           rho_len=rho, resid_auc=ra, C=C, picks=[float(x) for x in picks],
                           erase_info=info, n_train=int(len(tr["y"])),
                           spur_train=int((1 - tr["y"]).sum()))
            out("  %-28s 시험지A **%.3f** [null %.2f, %.2f] [boot %.2f, %.2f] · 자체CV %.3f"
                % (m, ta, lo, hi, blo, bhi, cv_auc))
            out("  %28s rho(점수,log단어) %+.3f · 길이잔차 AUC %.3f · C %s%s"
                % ("", rho, ra, C,
                   " · 잔차 후 최대|corr| %.4f" % info["max_abs_corr_after"]
                   if "max_abs_corr_after" in info else ""))
        mt = float(np.mean([rows[m]["testA"] for m in D.MODELS]))
        mn = float(np.mean([rows[m]["null"][1] for m in D.MODELS]))
        mc = float(np.mean([rows[m]["selfcv"] for m in D.MODELS]))
        mr = float(np.mean([rows[m]["rho_len"] for m in D.MODELS]))
        out("  → 모델평균 시험지A **%.4f** · null 상단평균 %.3f · 자체CV %.4f · rho 평균 %+.3f"
            % (mt, mn, mc, mr))
        res[v] = dict(per_model=rows, mean_testA=mt, mean_null_hi=mn,
                      mean_selfcv=mc, mean_rho=mr)
        (OUT_DIR / ("probe_%s.json" % v)).write_text(
            json.dumps(res[v], indent=1), encoding="utf-8")

    #  판정표
    out()
    out("#" * 92)
    out("## 판정 — 통과 기준: 시험지A 모델평균 ≥ B0+0.05 **그리고** 자기 null 상단 초과")
    b0 = res.get("b0", {}).get("mean_testA")
    out("  %-6s %-10s %-10s %-10s %-10s %-8s" % ("변종", "시험지A", "B0대비", "null상단", "자체CV", "판정"))
    for v in variants:
        r = res[v]
        d = (r["mean_testA"] - b0) if b0 is not None else float("nan")
        ok = (b0 is not None and d >= 0.05 and r["mean_testA"] > r["mean_null_hi"])
        out("  %-6s %-10.4f %-+10.4f %-10.3f %-10.4f %-8s"
            % (v.upper(), r["mean_testA"], d, r["mean_null_hi"], r["mean_selfcv"],
               "통과" if ok else ("기준" if v == "b0" else "미달")))

    p = ROOT / "experiments/results/aaai_probe_report.txt"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    out()
    out("저장 %s" % p)


if __name__ == "__main__":
    main()
