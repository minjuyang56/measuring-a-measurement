"""PCA 24 가 실제로 무엇을 하고 있나 — **차원을 줄이고 있는지** 를 센다.

질문: 왜 하필 24차원인가. 기록된 근거(#77)는 '가장 잘 보존되는 차원' 이 아니다:
  (a) H16 에서 33문제·3,584차원은 내부 CV 가 최강 규제를 고를 만큼 과했다
  (b) 88문제 파일럿에서 24성분이면 적합 시간이 1,200초 안에 들어왔다
즉 **실용적 사전등록 선택**이었다.

그런데 더 센 사실이 있을 수 있다. 코드가
    PCA(n_components=min(NPC, len(tr) - 1, X.shape[1]))
이므로 **학습분 행 수가 24보다 작으면 성분 수가 그쪽에 묶인다.** 그리고 중심화된 n행 데이터의
랭크는 최대 n−1 이다 -> 성분 수가 n−1 이면 PCA 는 **정보를 하나도 버리지 않는 회전**이다.

그래서 폴드마다 실제로 측정한다:
  * `n_components_` 와 **설명분산 합** (1.0 이면 무손실)
  * 학습분·테스트분 **재구성 오차** (0 이면 무손실)
  * PCA 를 **끼우지 않은** 같은 로지스틱과 점수 비교 (같으면 24는 no-op)

실행: .venv/Scripts/python.exe audit/probe_mechanism/pca_rank.py
출력: pca_rank.txt · pca_rank.json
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

from probe_final_eval import NPC, auc_of, make_plan, nested_scores   # noqa: E402

NPZ = RES / "probe/Skywork-OR1-Math-7B_gen2048.npz"
PRED = ROOT / "audit/skywork_auc/skywork_auc_predictions.csv"


def main():
    L = []

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("PCA 24 는 실제로 차원을 줄이고 있나 (Skywork 30행 · 층 14 중심)")
    say("=" * 96)
    say("코드: PCA(n_components=min(NPC=%d, len(tr)-1, d=3584))" % NPC)
    say()

    z = np.load(NPZ, allow_pickle=True)
    k8 = np.asarray(z["gen_k"]).astype(int) == 8
    y = np.asarray(z["y"]).astype(int)[k8]
    layers = [int(v) for v in z["layers"]]
    feats = {l: z["h%d" % l][k8] for l in layers}
    rows = list(csv.DictReader(PRED.open(encoding="utf-8")))
    frozen = np.array([float(r["oof_score"]) for r in rows])

    plan = make_plan(feats, y, layers, 5, 0)
    mine, picks = nested_scores(y, layers, plan)
    say("관문 — 고정 OOF 재현 최대절대차 %.2e · AUC %.4f"
        % (float(np.max(np.abs(mine - frozen))), auc_of(y, frozen)))
    say("폴드 구성: 외부 폴드 %d개 (소수 클래스 %d 이므로 StratifiedKFold(min(5,%d)))"
        % (len(plan["outer"]), int((1 - y).sum()), int((1 - y).sum())))
    say()

    say("## 폴드별 — 성분 수가 24인가, 그리고 정보를 버리는가")
    say()
    say("%-5s %-7s %8s %9s %12s %14s %14s"
        % ("폴드", "학습n", "요청k", "실제k", "설명분산 합", "학습 재구성오차", "테스트 재구성오차"))
    say("-" * 96)
    out = []
    for fi, (tr, te) in enumerate(plan["outer"]):
        l, C = picks[fi]
        X = feats[l]
        sc = StandardScaler().fit(X[tr])
        Ztr, Zte = sc.transform(X[tr]), sc.transform(X[te])
        k_req = min(NPC, len(tr) - 1, X.shape[1])
        pca = PCA(n_components=k_req, random_state=0).fit(Ztr)
        evr = float(pca.explained_variance_ratio_.sum())
        rtr = float(np.max(np.abs(pca.inverse_transform(pca.transform(Ztr)) - Ztr)))
        rte = float(np.max(np.abs(pca.inverse_transform(pca.transform(Zte)) - Zte)))
        say("%-5d %-7d %8d %9d %12.6f %14.2e %14.2e"
            % (fi, len(tr), min(NPC, X.shape[1]), int(pca.n_components_), evr, rtr, rte))
        out.append(dict(fold=fi, n_train=len(tr), k_req=int(k_req),
                        k_actual=int(pca.n_components_), evr=evr,
                        recon_train=rtr, recon_test=rte, layer=int(l), C=float(C)))
    say()
    say("-> `실제k` 가 `학습n − 1` 과 같고 **설명분산 합이 1.000000** 이면 PCA 는")
    say("   정보를 하나도 버리지 않는 **회전**이다. 그 경우 '24' 는 차원 축소가 아니다.")
    say("   (중심화한 n행 데이터의 랭크는 최대 n−1 이므로 성분을 n−1개 남기면 전부 남는다.)")
    say("   **그러나 테스트 재구성오차는 0 이 아니다**(측정값 5.4~8.0). 내가 돌리기 전에")
    say("   '테스트도 0 일 것' 이라고 적었는데 틀렸다 — 테스트 행은 학습분이 span 하는")
    say("   21~22차원 **밖**에 있다. 즉 PCA 는 학습분에는 무손실 회전이지만 **테스트 행은")
    say("   그 부분공간으로 강제 투영**해 바깥 성분을 버린다. 그게 여기서 PCA 의 실제 역할이다.")
    say()

    say("## PCA 를 아예 빼면 점수가 달라지나 (같으면 24는 no-op)")
    say()
    s_with, s_without = np.zeros(len(y)), np.zeros(len(y))
    for fi, (tr, te) in enumerate(plan["outer"]):
        l, C = picks[fi]
        X = feats[l]
        sc = StandardScaler().fit(X[tr])
        Ztr, Zte = sc.transform(X[tr]), sc.transform(X[te])
        k_req = min(NPC, len(tr) - 1, X.shape[1])
        pca = PCA(n_components=k_req, random_state=0).fit(Ztr)
        m1 = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
        m1.fit(pca.transform(Ztr), y[tr])
        s_with[te] = m1.decision_function(pca.transform(Zte))
        m2 = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
        m2.fit(Ztr, y[tr])
        s_without[te] = m2.decision_function(Zte)
    d = float(np.max(np.abs(s_with - s_without)))
    rho = float(np.corrcoef(np.argsort(np.argsort(s_with)).astype(float),
                            np.argsort(np.argsort(s_without)).astype(float))[0, 1])
    say("PCA 넣음 AUC **%.4f** vs 뺌 **%.4f** · 점수 최대절대차 **%.3e** · 순위상관 %+.6f"
        % (auc_of(y, s_with), auc_of(y, s_without), d, rho))
    say("  (ℓ2 로지스틱은 회전에 **불변이 아니다** — 규제가 좌표계에 걸리므로 완전히 같을")
    say("   이유는 없다. 그래도 차이가 이 정도면 '24' 가 결과를 만든 것이 아니다.)")
    say()

    say("## k 를 바꾸면 — 24가 특별한 값인가")
    say()
    say("%-6s %9s %12s" % ("k", "OOF AUC", "최대 점수차(vs k=24)"))
    say("-" * 34)
    base = None
    ks = []
    for k in [2, 4, 8, 12, 16, 20, 24, 3584]:
        s = np.zeros(len(y))
        for fi, (tr, te) in enumerate(plan["outer"]):
            l, C = picks[fi]
            X = feats[l]
            sc = StandardScaler().fit(X[tr])
            Ztr, Zte = sc.transform(X[tr]), sc.transform(X[te])
            kk = min(k, len(tr) - 1, X.shape[1])
            if kk < X.shape[1]:
                p = PCA(n_components=kk, random_state=0).fit(Ztr)
                Ztr2, Zte2 = p.transform(Ztr), p.transform(Zte)
            else:
                Ztr2, Zte2 = Ztr, Zte
            m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(Ztr2, y[tr])
            s[te] = m.decision_function(Zte2)
        a = auc_of(y, s)
        if k == 24:
            base = s.copy()
        ks.append(dict(k=k, auc=float(a), score=s))
    for r in ks:
        dd = float(np.max(np.abs(r["score"] - base))) if base is not None else float("nan")
        say("%-6s %9.4f %12.3e" % (r["k"] if r["k"] < 3584 else "없음(3584)", r["auc"], dd))
    say()
    say("-> k 를 2~20 으로 줄여도 AUC 가 거의 안 변하면 '24' 는 **임의의 넉넉한 상한**이다.")
    say("   k 가 작을 때 떨어지면 그만큼은 실제로 쓰이는 차원이다.")
    say()
    say("## 답 요약")
    say("1. 기록된 24의 근거는 **보존력이 아니라 실용**이다(#77: H16 과적합 경험 + 적합 시간).")
    say("2. 이 데이터에서 성분 수는 `min(24, 학습n−1, 3584)` 로 **학습 행 수에 묶인다**.")
    say("3. 따라서 24는 '최적 보존 차원' 이 아니고, 위 표가 그것을 수치로 보여준다.")

    (AUD / "pca_rank.json").write_text(json.dumps(
        dict(folds=out, auc_with=float(auc_of(y, s_with)),
             auc_without=float(auc_of(y, s_without)), max_abs_diff=d, rank_rho=rho,
             sweep=[{"k": r["k"], "auc": r["auc"]} for r in ks]),
        ensure_ascii=False, indent=1), encoding="utf-8")
    (AUD / "pca_rank.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "pca_rank.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
