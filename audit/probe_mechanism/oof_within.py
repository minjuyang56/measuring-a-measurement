"""라벨 공개 칸을 **OOF 점수로** 다시 낸다 — `exemplars.py` 의 그 칸은 쓸 수 없다.

왜 다시 내나: `exemplars.py` 는 기술용 **전체적합** 방향을 썼다. 그 방향은 30행 전부로
적합됐으므로 in-sample AUC 가 1.0000 이고, '문제 내부 변동의 AUC 0.0865' 같은 수는
**적합이 점수를 극단으로 밀어낸 결과**일 수 있다. 라벨과 관련된 주장은 **폴드 밖(OOF)**
점수로만 한다 — 폴드별 파이프라인을 그 폴드의 **테스트 행 구간 벡터**에만 적용한다.

같이 재는 것:
  * 문제 내부 변동(폭·표준편차)이 라벨을 가르나 -> 가르면 '사건' 해석에 유리하다
  * 같은 문제가 상위·하위 극단에 **동시에** 나타나는가 -> 나타나면 극단이 의미로 안 갈린다
  * 구간 기여의 문제 간/문제 안 분산비 (OOF 판)

실행: .venv/Scripts/python.exe audit/probe_mechanism/oof_within.py
출력: oof_within.txt · oof_within.json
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
NSEG = 16


def main():
    L = []

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("라벨 공개 칸 — **OOF 구간 점수**로 재계산")
    say("=" * 94)
    say("`exemplars.py` 의 같은 칸은 전체적합(in-sample) 방향이라 쓰지 않는다.")
    say()

    z = np.load(NPZ, allow_pickle=True)
    k8 = np.asarray(z["gen_k"]).astype(int) == 8
    y = np.asarray(z["y"]).astype(int)[k8]
    pidx = np.asarray(z["pidx"]).astype(int)[k8]
    words = np.asarray(z["words"], float)[k8]
    layers = [int(v) for v in z["layers"]]
    feats = {l: z["h%d" % l][k8] for l in layers}
    zs = np.load(SEG, allow_pickle=True)
    segs = {l: zs["seg%d" % l] for l in layers}
    rows = list(csv.DictReader(PRED.open(encoding="utf-8")))
    frozen = np.array([float(r["oof_score"]) for r in rows])

    plan = make_plan(feats, y, layers, 5, 0)
    mine, picks = nested_scores(y, layers, plan)
    say("관문 — 고정 OOF 재현 최대절대차 %.2e · AUC %.4f"
        % (float(np.max(np.abs(mine - frozen))), auc_of(y, frozen)))

    S = np.zeros((len(y), NSEG))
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
        for s in range(NSEG):
            Zs = sc.transform(segs[l][te, s, :])
            if pca is not None:
                Zs = pca.transform(Zs)
            S[te, s] = m.decision_function(Zs)
    say("구간 점수 S: 문제 %d × 구간 %d (**각 행은 그 행이 테스트였던 폴드의 파이프라인**)"
        % S.shape)
    say()

    say("## 1. 분산 분해 (OOF 판)")
    vb = float(np.var(S.mean(1)))
    vw = float(np.mean(np.var(S, axis=1)))
    say("문제 간 %.3f vs 문제 안 %.3f -> **%.1f배**" % (vb, vw, vb / max(1e-12, vw)))
    cc = np.corrcoef(S.T)
    off = cc[np.triu_indices(NSEG, 1)]
    say("구간끼리 상관(120쌍) 중앙 **%+.3f** · 최소 %+.3f" % (float(np.median(off)), off.min()))
    say()

    say("## 2. 문제 내부 변동이 라벨을 가르나 — '사건' 해석의 직접 검정")
    rngw = S.max(1) - S.min(1)
    sdw = S.std(1)
    say("내부 폭(최대−최소) AUC(라벨) = **%.4f** · 내부 표준편차 AUC = **%.4f**"
        % (auc_of(y, rngw), auc_of(y, sdw)))
    say("  robust 내부폭 중앙 %.2f vs spurious %.2f"
        % (float(np.median(rngw[y == 1])), float(np.median(rngw[y == 0]))))
    #  셔플 null (라벨만 섞음 -> n·클래스비율로 폭이 정해진다)
    rng = np.random.default_rng(0)
    nb = [auc_of(rng.permutation(y), rngw) for _ in range(2000)]
    lo, hi = float(np.percentile(nb, 2.5)), float(np.percentile(nb, 97.5))
    say("  셔플 null 95%% 구간 [%.3f, %.3f] -> 내부 폭은 %s"
        % (lo, hi, "**밖**" if (auc_of(y, rngw) > hi or auc_of(y, rngw) < lo) else "**안**"))
    say("  (전체 점수 AUC 0.9808 과 비교하라 — 사건 해석이 맞다면 내부 변동도 가려야 한다)")
    say()
    say("### 가장 뻔한 교란 — 분산이 **점수 크기에 비례**하는 것뿐인가")
    mu = S.mean(1)
    rho_mu = float(np.corrcoef(np.argsort(np.argsort(rngw)).astype(float),
                               np.argsort(np.argsort(mu)).astype(float))[0, 1])
    rho_abs = float(np.corrcoef(np.argsort(np.argsort(rngw)).astype(float),
                                np.argsort(np.argsort(np.abs(mu))).astype(float))[0, 1])
    say("ρ(내부폭, 문제 평균점수) = %+.3f · ρ(내부폭, |평균점수|) = %+.3f" % (rho_mu, rho_abs))
    r_mu = resid(rngw, mu)
    r_abs = resid(rngw, np.abs(mu))
    say("평균점수 잔차화 후 내부폭 AUC = **%.4f** · |평균점수| 잔차화 후 = **%.4f**"
        % (auc_of(y, r_mu), auc_of(y, r_abs)))
    nb2 = [auc_of(rng.permutation(y), r_mu) for _ in range(2000)]
    lo2, hi2 = float(np.percentile(nb2, 2.5)), float(np.percentile(nb2, 97.5))
    say("  (평균 잔차판) 셔플 null 95%% [%.3f, %.3f] -> %s"
        % (lo2, hi2, "**밖**" if (auc_of(y, r_mu) > hi2 or auc_of(y, r_mu) < lo2) else "**안**"))
    cv = rngw / np.maximum(1e-9, np.abs(mu))
    say("변동계수(내부폭/|평균점수|) AUC = %.4f · robust 중앙 %.2f vs spurious %.2f"
        % (auc_of(y, cv), float(np.median(cv[y == 1])), float(np.median(cv[y == 0]))))
    say("-> 잔차화 후에도 null 밖이면 '크기 비례' 로는 설명되지 않는다.")
    say("   **다만 이 양은 사전등록된 적이 없고 이 30행에서 처음 본 것이다 = 탐색이다.**")
    say()

    say("## 3. 같은 문제가 양쪽 극단에 동시에 나오나")
    D = S - S.mean(1, keepdims=True)
    flat = sorted(((float(D[i, s]), i, s) for i in range(len(y)) for s in range(NSEG)),
                  key=lambda t: -t[0])
    top = flat[:20]
    bot = flat[-20:]
    both = sorted({i for _, i, _ in top} & {i for _, i, _ in bot})
    say("상위 20 · 하위 20 (문제내 중심화 d) 에 **둘 다** 나오는 문제: **%d개** %s"
        % (len(both), [int(pidx[i]) for i in both]))
    say("  상위 20 의 고유 문제 %d개 · 하위 20 의 고유 문제 %d개"
        % (len({i for _, i, _ in top}), len({i for _, i, _ in bot})))
    say("-> 같은 문제가 양쪽 극단을 차지하면, 극단 문맥의 **의미 차이로 방향을 설명할 수 없다**")
    say("   (문제를 고정하면 d 는 평균 0 이므로 구성상 그렇게 되기 쉽다는 점도 같이 적는다).")
    say()

    say("## 4. 길이")
    lw = np.log(np.maximum(1.0, words))
    say("ρ(문제 평균 구간점수, log 단어수) = %+.3f"
        % float(np.corrcoef(np.argsort(np.argsort(S.mean(1))).astype(float),
                            np.argsort(np.argsort(lw)).astype(float))[0, 1]))
    say("길이잔차 AUC = %.4f (고정 OOF 0.9808 · F-7 기록 0.978 과 맞대라)"
        % auc_of(y, resid(S.mean(1), lw)))

    (AUD / "oof_within.json").write_text(json.dumps(
        dict(var_between=vb, var_within=vw, seg_corr_median=float(np.median(off)),
             auc_range=float(auc_of(y, rngw)), auc_std=float(auc_of(y, sdw)),
             null_lo=lo, null_hi=hi, both_extremes=[int(pidx[i]) for i in both],
             auc_len_resid=float(auc_of(y, resid(S.mean(1), lw)))),
        ensure_ascii=False, indent=1), encoding="utf-8")
    (AUD / "oof_within.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "oof_within.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
