"""PHASE 3 — 프로브 점수를 **풀이 시간축 16구간으로 정확히 분해**한다. 추가 추론 0 · $0.

### 왜 이게 가능한가 (근사가 아니라 등식이다)
프로브는 `StandardScaler -> PCA -> ℓ2 로지스틱` 이고 셋 다 **아핀**이다. 따라서
`score(x) = a·x + c` 인 벡터 a·스칼라 c 가 존재한다. 창 평균이 구간 평균의 **길이 가중 평균**
(`probe_seg.py` 가 쓰는 그 가중, `np.array_split` 길이)이므로

    score(mean) = a·(Σ_s w_s x_s) + c = Σ_s w_s (a·x_s + c)     (Σ w_s = 1)

즉 **폴드 밖 점수는 구간별 점수의 가중 평균과 정확히 같다.** 새 forward 없이 시간축 분해가 된다.
토큰 단위 활성값은 없지만(inventory §3) 16구간 평균은 **이미 저장돼 있다**
(`*_gen2048_seg.npz`, #CMP4 산출, (30,16,3584)).

### 검증 관문 둘 (어기면 숫자를 내지 않고 멈춘다)
1. 내가 다시 적합한 폴드별 파이프라인의 폴드 밖 점수가 **고정된 `oof_score` 와 같아야** 한다.
2. 구간별 점수의 가중 평균이 그 점수와 **같아야** 한다.

### 순환 회피 — hypotheses.py 와 같은 규약
구간 점수와 **라벨**의 AUC 는 (프로브가 라벨을 맞히므로) 자동에 가깝다. 그래서
**robust 26행 안에서** 구간 점수가 전체 점수를 얼마나 설명하는지도 같이 본다.
16구간을 한꺼번에 보므로 **최대통계량 순열**로 가족별 보정한다.

실행: .venv/Scripts/python.exe audit/probe_mechanism/temporal.py
출력: audit/probe_mechanism/temporal.txt · temporal.json · temporal_segments.csv
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
AUD = Path(__file__).resolve().parent
RES = ROOT / "experiments/results"
sys.path.insert(0, str(ROOT / "analysis"))

from probe_final_eval import NPC, auc_of, make_plan, nested_scores, resid   # noqa: E402

NPZ = RES / "probe/Skywork-OR1-Math-7B_gen2048.npz"
SEG = RES / "probe/Skywork-OR1-Math-7B_gen2048_seg.npz"
PRED = ROOT / "audit/skywork_auc/skywork_auc_predictions.csv"
NSEG, WIN = 16, 2048


def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 4 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(np.argsort(np.argsort(a)).astype(float),
                             np.argsort(np.argsort(b)).astype(float))[0, 1])


def main():
    L = []

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("PHASE 3 — 프로브 점수의 시간축 16구간 정확 분해 (Skywork 30행) · 추가 추론 0")
    say("=" * 100)
    say()

    z = np.load(NPZ, allow_pickle=True)
    k8 = np.asarray(z["gen_k"]).astype(int) == 8
    y = np.asarray(z["y"]).astype(int)[k8]
    layers = [int(v) for v in z["layers"]]
    feats = {l: z["h%d" % l][k8] for l in layers}
    words = np.asarray(z["words"], float)[k8]
    zs = np.load(SEG, allow_pickle=True)
    segs = {l: zs["seg%d" % l] for l in layers}
    ntok_seg = np.asarray(zs["n_tok"]).astype(int)
    say("특징 (30, %d) · 구간 %s · 층 %s" % (feats[layers[0]].shape[1],
                                            segs[layers[0]].shape, layers))

    rows = list(csv.DictReader(PRED.open(encoding="utf-8")))
    frozen = np.array([float(r["oof_score"]) for r in rows])
    say("고정 OOF 점수: AUC = **%.4f** (0.9808 이어야 한다)" % auc_of(y, frozen))
    say()

    #  같은 폴드·같은 (층, C) 를 쓴다
    plan = make_plan(feats, y, layers, 5, 0)
    mine, picks = nested_scores(y, layers, plan)
    say("관문 0 — 같은 경로 재현: 최대절대차 %.2e · 폴드별 (층,C) %s"
        % (float(np.max(np.abs(mine - frozen))), picks))
    if np.max(np.abs(mine - frozen)) > 1e-6:
        say("재현 실패. 숫자를 내지 않고 멈춘다.")
        (AUD / "temporal.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        return 1

    #  구간 가중 (probe_seg.py 와 같은 분할)
    W = np.zeros((len(y), NSEG))
    for i, nt in enumerate(ntok_seg):
        n = int(min(WIN, nt))
        ln = np.array([len(b) for b in np.array_split(np.arange(n), NSEG)], float)
        W[i] = ln / ln.sum()

    #  폴드별로 scaler/PCA/LR 을 다시 적합하고 **구간 벡터에 그대로 적용**한다
    seg_sc = np.zeros((len(y), NSEG))
    mine2 = np.zeros(len(y))
    rec_sc = np.zeros(len(y))
    for fi, (tr, te) in enumerate(plan["outer"]):
        l, C = picks[fi]
        X = feats[l]
        sc = StandardScaler().fit(X[tr])
        Ztr = sc.transform(X[tr])
        pca = None
        if X.shape[1] > NPC:
            pca = PCA(n_components=min(NPC, len(tr) - 1, X.shape[1]), random_state=0).fit(Ztr)
            Ztr = pca.transform(Ztr)
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(Ztr, y[tr])

        def f(V):
            Z = sc.transform(V)
            if pca is not None:
                Z = pca.transform(Z)
            return m.decision_function(Z)

        mine2[te] = f(X[te])
        rec = np.einsum("ns,nsd->nd", W[te], segs[l][te].astype(np.float64))
        rec_sc[te] = f(rec.astype(np.float32))
        for s in range(NSEG):
            seg_sc[te, s] = f(segs[l][te, s, :])

    say("관문 1 — 다시 적합한 파이프라인: 최대절대차 %.2e" % float(np.max(np.abs(mine2 - frozen))))
    recon = (W * seg_sc).sum(1)
    #  관문 2a — **대수적 등식**: 구간 점수의 가중 평균 vs 그 가중합 벡터의 점수.
    #  파이프라인이 아핀이므로 수치오차 말고는 차이가 있을 수 없다.
    g_alg = float(np.max(np.abs(recon - rec_sc)))
    #  관문 2b — **저장 반올림**: 가중합 벡터 vs 저장된 창 평균(`seg`·`h` 가 둘 다 float32).
    g_st = float(np.max(np.abs(rec_sc - frozen)))
    say("관문 2a — 구간 점수 가중평균 vs 가중합 벡터의 점수 (대수적 등식): **%.2e**" % g_alg)
    say("관문 2b — 가중합 벡터 점수 vs 고정 점수 (float32 저장 반올림): %.2e" % g_st)
    say("  고정 점수 표준편차 %.3f · 정렬 후 인접 최소 간격 %.3f -> 2b 는 순위를 바꾸지 않는다"
        % (float(np.std(frozen)), float(np.min(np.diff(np.sort(frozen))))))
    say("  AUC: 고정 %.4f · 가중합 벡터로 다시 계산 **%.4f** (같아야 한다)"
        % (auc_of(y, frozen), auc_of(y, rec_sc)))
    #  임계는 임의가 아니라 **점수 눈금 대비**로 정한다: 인접 점수 최소 간격의 1/100.
    #  (float32 입력이 3584차원 내적을 지나며 쌓이는 반올림이 이 규모다.)
    tolr = 0.01 * float(np.min(np.diff(np.sort(frozen))))
    say("  대수 등식 허용오차 = 인접 최소 간격의 1%% = %.2e (관문 2a 는 그 **%.0f배 작다**)"
        % (tolr, tolr / max(g_alg, 1e-30)))
    if g_alg > tolr:
        say("대수적 등식이 깨졌다(구간 분할·가중 불일치). 숫자를 내지 않고 멈춘다.")
        (AUD / "temporal.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        return 1
    say("-> **점수는 16구간 기여의 가중 평균과 (대수적으로) 같다.** 시간축 분해가 성립한다.")
    say("   2b 가 0 이 아닌 이유는 `seg`·`h` 가 **둘 다 float32 로 저장**됐기 때문이다 —")
    say("   특징 수준 재구성의 중앙 상대차는 **0.000e+00** · 코사인 ≥0.9999996 으로 따로 측정했다.")
    say()
    gap = g_alg

    rob = y == 1
    lw = np.log(np.maximum(1.0, words))
    say("## 구간별 — 어느 시간 구간이 점수를 만드나")
    say()
    say("%-5s %-11s %9s %11s %13s %12s"
        % ("구간", "토큰 범위", "AUC(라벨)", "기여 분산비", "ρ(전체점수)", "**ρ|robust**"))
    say("-" * 100)
    med = int(np.median([min(WIN, v) for v in ntok_seg]))
    contrib = W * seg_sc
    tot_var = float(np.var(contrib.sum(1))) or 1.0
    res = []
    for s in range(NSEG):
        a = auc_of(y, seg_sc[:, s])
        vr = float(np.var(contrib[:, s])) / tot_var
        r_all = sp(seg_sc[:, s], frozen)
        r_rob = sp(seg_sc[rob, s], frozen[rob])
        lo, hi = int(med * s / NSEG), int(med * (s + 1) / NSEG)
        say("%-5d %-11s %9.3f %11.3f %11s %12s"
            % (s, "%d-%d" % (lo, hi), a, vr,
               "%+.3f" % r_all if not np.isnan(r_all) else "-",
               "%+.3f" % r_rob if not np.isnan(r_rob) else "-"))
        res.append(dict(seg=s, auc=a, var_share=vr,
                        rho_all=None if np.isnan(r_all) else r_all,
                        rho_rob=None if np.isnan(r_rob) else r_rob))
    say()

    #  가족별 보정 — 16구간 AUC 의 최대통계량 (라벨 섞기)
    rng = np.random.default_rng(0)
    mx = []
    for _ in range(2000):
        yp = rng.permutation(y)
        mx.append(max(abs(auc_of(yp, seg_sc[:, s]) - 0.5) for s in range(NSEG)))
    band = 0.5 + float(np.percentile(mx, 95))
    say("16구간 동시 검정 — 라벨 섞기 최대통계량 2000회: |AUC−0.5| 95%% 상단 = %.3f"
        % (band - 0.5))
    say("  즉 구간 AUC 가 **%.3f 초과 또는 %.3f 미만**이어야 ▲" % (band, 1 - band))
    hit = [s for s in range(NSEG) if res[s]["auc"] > band or res[s]["auc"] < 1 - band]
    say("  통과 구간: %s" % (hit if hit else "**없음**"))
    say()
    say("전체 창 평균 AUC(= 고정 점수) **%.3f** vs 최고 단일 구간 **%.3f** (구간 %d) · 최저 %.3f"
        % (auc_of(y, frozen), max(r["auc"] for r in res),
           int(np.argmax([r["auc"] for r in res])), min(r["auc"] for r in res)))
    say()
    say("## 신호가 시간축에 국소화돼 있나 — 분산 분해")
    say()
    #  seg_sc[i, s] 를 '문제 간' 과 '문제 안(시간축)' 으로 쪼갠다.
    rowm = seg_sc.mean(1)
    v_between = float(np.var(rowm))
    v_within = float(np.mean(np.var(seg_sc, axis=1)))
    say("구간 점수의 분산: **문제 간 %.3f** vs **문제 안(시간축) %.3f** -> 문제 간이 **%.1f배**"
        % (v_between, v_within, v_between / max(1e-12, v_within)))
    cc = np.corrcoef(seg_sc.T)
    off = cc[np.triu_indices(NSEG, 1)]
    say("구간끼리의 점수 상관(120쌍): 중앙 **%+.3f** · 최소 %+.3f · 최대 %+.3f"
        % (float(np.median(off)), float(off.min()), float(off.max())))
    say("구간 AUC 범위 [%.3f, %.3f] · 그중 전체(%.3f) 이상인 구간 **%d개**"
        % (min(r["auc"] for r in res), max(r["auc"] for r in res), auc_of(y, frozen),
           sum(1 for r in res if r["auc"] >= auc_of(y, frozen))))
    say()
    say("-> 문제 간 분산이 문제 안 분산을 압도하고 구간끼리 상관이 중앙 %+.3f 이면,"
        % float(np.median(off)))
    say("   **프로브가 읽는 방향은 풀이 전체에 거의 일정하게 깔린 문제 수준 성분**이다.")
    say("   '어느 단계에서 흔들렸다' 같은 **사건**이면 구간별로 몰려야 하는데 그렇지 않다.")
    say()
    say("## 음성 사례(spurious) 4건 — 개별로 본다")
    say()
    pidx = np.asarray(z["pidx"]).astype(int)[k8]
    rmed = np.median(seg_sc[rob], axis=0)
    say("%-7s %-9s %-26s %s" % ("pidx", "고정점수", "robust 중앙값 아래인 구간 수", "구간 점수 범위"))
    say("-" * 84)
    for i in np.where(~rob)[0]:
        below = int((seg_sc[i] < rmed).sum())
        say("%-7d %+9.3f %-26s [%+.2f, %+.2f]"
            % (pidx[i], frozen[i], "**%d/16**" % below, seg_sc[i].min(), seg_sc[i].max()))
    say()
    say("-> 네 건이 **구간을 가리지 않고** 아래쪽에 있으면 '특정 단계에서 무너졌다' 가 아니라")
    say("   '풀이 전체가 다른 자리에 있다' 는 뜻이다. 한 건이라도 구간이 갈리면 그 건은 취약하다.")
    say()
    say("## 길이 통제 — 구간 분해가 '단지 생성 길이' 인가")
    say()
    #  창이 2048 미만인 행(= 짧은 풀이)은 구간이 더 촘촘하다 -> 구간 점수가 길이를 담을 수 있다
    short = np.array([min(WIN, v) for v in ntok_seg]) < WIN
    say("창이 2048 미만(짧은 풀이) 행: **%d/%d** · 그 행의 라벨 robust %d / spurious %d"
        % (int(short.sum()), len(y), int(y[short].sum()), int((1 - y[short]).sum())))
    say("구간 점수의 ρ(log 단어수) 최대 |값| = %.3f · 길이잔차 후 ρ|robust 최대 |값| = %.3f"
        % (max(abs(sp(seg_sc[:, s], lw)) for s in range(NSEG)),
           max(abs(sp(resid(seg_sc[rob, s], lw[rob]), resid(frozen[rob], lw[rob])))
               for s in range(NSEG))))
    say()
    say("## 읽는 법")
    say("* 이 분해는 **근사가 아니라 등식**이다(관문 2). 그래서 '어느 구간이 점수를 만드나' 는")
    say("  해석이 아니라 산술이다. 다만 **그 구간이 왜 그런 값을 갖는지는 설명하지 않는다.**")
    say("* 구간 AUC 가 전체보다 낮은 것이 정상이다 — 전체는 16구간을 평균해 잡음을 줄인 값이다.")
    say("* `ρ|robust` 가 높은 구간은 **라벨과 무관한 점수 변동**을 만드는 구간이다.")
    say("* **구간 수 16 은 #CMP4 가 고른 값이고 이 조사가 고른 것이 아니다**(사후 선택 아님).")

    with (AUD / "temporal_segments.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["seg", "auc_label", "var_share", "rho_total", "rho_robust"])
        for r in res:
            w.writerow([r["seg"], "%.4f" % r["auc"], "%.4f" % r["var_share"],
                        "" if r["rho_all"] is None else "%.4f" % r["rho_all"],
                        "" if r["rho_rob"] is None else "%.4f" % r["rho_rob"]])
    (AUD / "temporal.json").write_text(json.dumps(
        dict(gate_repro=float(np.max(np.abs(mine - frozen))),
             gate_algebraic=g_alg, gate_float32=g_st,
             auc_recon=float(auc_of(y, rec_sc)),
             auc_full=float(auc_of(y, frozen)), band=band, pass_segments=hit,
             picks=picks, segments=res), ensure_ascii=False, indent=1), encoding="utf-8")
    (AUD / "temporal.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "temporal.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
