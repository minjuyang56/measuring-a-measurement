"""TASK 1 — 프로브 방향을 **원 hidden-state 공간에서** 복원하고 수치로 검증한다.

파이프라인 `StandardScaler -> PCA -> ℓ2 로지스틱` 은 셋 다 아핀이므로 폴드마다
`score(x) = w·x + b` 인 (w, b) 가 **정확히 하나** 존재한다. 그걸 손으로 접어 낸다:

    z = (x − m) / s                      (StandardScaler: m=mean_, s=scale_)
    p = V (z − mu)                       (PCA: V=components_ (k×d), mu=mean_)
    score = c·p + b0                     (LR: c=coef_[0], b0=intercept_[0])
          = (cV)·z − (cV)·mu + b0
          = Σ_j (cV)_j (x_j − m_j)/s_j − (cV)·mu + b0

  => w_j = (cV)_j / s_j
     b   = b0 − (cV)·mu − Σ_j (cV)_j m_j / s_j

**지시대로 폴드 계수를 섞지 않는다.** 폴드가 4개면 방향도 4개다. 그 4개가 **서로 같은
방향인지**를 코사인으로 재는 것이 이 작업의 핵심 산출물이다 — 낮으면 '그 프로브 방향' 이라는
단일 대상이 애초에 없다는 뜻이고, 그러면 특징 해석의 전제가 깨진다.

추가로 **전체 발견셋에 적합한 기술용(descriptive) 프로브** 하나를 낸다. 층·C 는 **폴드 최빈값**
으로 미리 정한다(결과를 보고 고르지 않는다). 그 in-sample 성능은 **일반화 증거가 아니다** —
보고서에 그렇게 적는다.

실행: .venv/Scripts/python.exe audit/probe_mechanism/direction.py
출력: audit/probe_mechanism/direction.txt · direction.json · direction_w.npz
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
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


def fold_fit(X, y, tr, C):
    """폴드 학습분으로 파이프라인을 적합하고 (모델, 변환함수, 유효 w, 유효 b) 를 돌려준다."""
    sc = StandardScaler().fit(X[tr])
    Ztr = sc.transform(X[tr])
    pca = None
    if X.shape[1] > NPC:
        pca = PCA(n_components=min(NPC, len(tr) - 1, X.shape[1]), random_state=0).fit(Ztr)
        Ztr = pca.transform(Ztr)
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(Ztr, y[tr])

    def f(V):
        Z = sc.transform(np.asarray(V, dtype=np.float32))
        if pca is not None:
            Z = pca.transform(Z)
        return m.decision_function(Z)

    c = m.coef_[0]
    if pca is not None:
        cv = c @ pca.components_                    # (d,)  = cV
        off = float(c @ (pca.components_ @ pca.mean_))
    else:
        cv = c.copy()
        off = 0.0
    w = cv / sc.scale_
    b = float(m.intercept_[0]) - off - float(np.sum(cv * sc.mean_ / sc.scale_))
    return f, w, b


def main():
    L = []

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("TASK 1 — 프로브 방향의 원 공간 복원과 수치 검증 (Skywork 30행)")
    say("=" * 98)
    say("폴드 계수를 섞지 않는다. 폴드가 4개면 방향도 4개다.")
    say()

    z = np.load(NPZ, allow_pickle=True)
    k8 = np.asarray(z["gen_k"]).astype(int) == 8
    y = np.asarray(z["y"]).astype(int)[k8]
    layers = [int(v) for v in z["layers"]]
    feats = {l: z["h%d" % l][k8] for l in layers}
    rows = list(csv.DictReader(PRED.open(encoding="utf-8")))
    frozen = np.array([float(r["oof_score"]) for r in rows])
    say("고정 OOF 점수 AUC = **%.4f** · n=%d (robust %d / spurious %d)"
        % (auc_of(y, frozen), len(y), int(y.sum()), int((1 - y).sum())))

    plan = make_plan(feats, y, layers, 5, 0)
    mine, picks = nested_scores(y, layers, plan)
    say("폴드별 (층, C): %s · 경로 재현 최대절대차 %.2e"
        % (picks, float(np.max(np.abs(mine - frozen)))))
    say()

    say("## 1. 폴드별 복원 — `score(x) = w·x + b` 가 decision_function 과 같은가")
    say()
    say("%-5s %-9s %7s %10s %13s %13s %12s"
        % ("폴드", "(층,C)", "테스트n", "|w| 노름", "w·x+b vs df", "vs 고정점수", "비영 성분"))
    say("-" * 98)
    Ws, Bs, info = [], [], []
    for fi, (tr, te) in enumerate(plan["outer"]):
        l, C = picks[fi]
        X = feats[l]
        f, w, b = fold_fit(X, y, tr, C)
        s_df = f(X[te])
        s_w = X[te].astype(np.float64) @ w + b
        g1 = float(np.max(np.abs(s_w - s_df)))
        g2 = float(np.max(np.abs(s_df - frozen[te])))
        nz = int(np.sum(np.abs(w) > 1e-12))
        say("%-5d %-9s %7d %10.4f %13.2e %13.2e %12d"
            % (fi, "(%d,%g)" % (l, C), len(te), float(np.linalg.norm(w)), g1, g2, nz))
        Ws.append(w)
        Bs.append(b)
        info.append(dict(fold=fi, layer=int(l), C=float(C), n_test=len(te),
                         norm=float(np.linalg.norm(w)), gap_df=g1, gap_frozen=g2, nonzero=nz))
    gmax = max(i["gap_df"] for i in info)
    say()
    say("관문 — 복원 식 vs sklearn `decision_function`: 최대 **%.2e** (전 폴드)" % gmax)
    if gmax > 1e-6:
        say("복원 식이 틀렸다. 숫자를 내지 않고 멈춘다.")
        (AUD / "direction.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        return 1
    say("-> 아핀 접기가 맞다. **PCA 중심화·성분 방향·스케일링이 모두 반영됐다.**")
    say("   (PCA 성분의 부호는 임의지만 `c @ V` 가 그 부호를 흡수하므로 w 는 유일하다.)")
    say()

    say("## 2. 네 폴드의 방향이 서로 같은가 — **이게 해석의 전제다**")
    say()
    say("같은 층을 쓴 폴드끼리만 코사인이 의미를 갖는다(층이 다르면 공간이 다르다).")
    say("폴드 층: %s" % [i["layer"] for i in info])
    say()
    say("%-9s %-9s %9s %11s" % ("폴드 i", "폴드 j", "같은 층", "cos(w_i, w_j)"))
    say("-" * 50)
    cos_same, cos_all = [], []
    for a in range(len(Ws)):
        for bq in range(a + 1, len(Ws)):
            same = info[a]["layer"] == info[bq]["layer"]
            if same:
                c = float(np.dot(Ws[a], Ws[bq])
                          / (np.linalg.norm(Ws[a]) * np.linalg.norm(Ws[bq])))
                cos_same.append(c)
                cos_all.append(c)
                say("%-9d %-9d %9s %11.4f" % (a, bq, "예", c))
            else:
                say("%-9d %-9d %9s %11s" % (a, bq, "아니오", "비교 불가"))
    say()
    if cos_same:
        say("같은 층 폴드쌍 코사인: 중앙 **%+.4f** · 최소 %+.4f · 최대 %+.4f (쌍 %d개)"
            % (float(np.median(cos_same)), min(cos_same), max(cos_same), len(cos_same)))
        #  무작위 방향 기준선 — 3584차원에서 두 난수 방향의 코사인 분포
        rng = np.random.default_rng(0)
        d = Ws[0].shape[0]
        rc = []
        for _ in range(2000):
            a1 = rng.standard_normal(d)
            a2 = rng.standard_normal(d)
            rc.append(float(np.dot(a1, a2) / (np.linalg.norm(a1) * np.linalg.norm(a2))))
        say("무작위 방향 기준선(%d차원, 2000쌍): |cos| 95%% 상단 **%.4f**"
            % (d, float(np.percentile(np.abs(rc), 95))))
    say()

    say("## 3. 기술용(descriptive) 전체 적합 프로브 — **일반화 증거가 아니다**")
    say()
    ml = Counter(i["layer"] for i in info).most_common(1)[0][0]
    mc = Counter(i["C"] for i in info).most_common(1)[0][0]
    say("층·C 는 **폴드 최빈값**으로 미리 정했다 (결과를 보고 고르지 않았다): 층 **%d** · C **%g**"
        % (ml, mc))
    say("  폴드 층 분포 %s · C 분포 %s"
        % (dict(Counter(i["layer"] for i in info)), dict(Counter(i["C"] for i in info))))
    Xf = feats[ml]
    allidx = np.arange(len(y))
    f_all, w_all, b_all = fold_fit(Xf, y, allidx, mc)
    s_all = Xf.astype(np.float64) @ w_all + b_all
    say("  검증: w·x+b vs decision_function 최대절대차 %.2e"
        % float(np.max(np.abs(s_all - f_all(Xf)))))
    say("  **in-sample** AUC = %.4f  <- 같은 데이터로 적합했으므로 **성능 주장에 쓰지 않는다**"
        % auc_of(y, s_all))
    say("  고정 OOF 점수와의 순위상관(스피어만) = %+.4f"
        % float(np.corrcoef(np.argsort(np.argsort(s_all)).astype(float),
                            np.argsort(np.argsort(frozen)).astype(float))[0, 1]))
    cs = []
    for a in range(len(Ws)):
        if info[a]["layer"] == ml:
            cs.append(float(np.dot(Ws[a], w_all)
                            / (np.linalg.norm(Ws[a]) * np.linalg.norm(w_all))))
    if cs:
        say("  같은 층 폴드 방향과의 코사인: %s" % ["%+.4f" % v for v in cs])
    say()
    say("이 벡터를 **TASK 2 의 활성 기여 계산에 쓴다** — 폴드 방향 4개는 테스트 분할이 달라")
    say("전 문제에 일관되게 적용할 수 없기 때문이다. 그 대가(in-sample 적합)를 여기 명시해 둔다.")
    say()

    say("## 4. 방향의 집중도 — 몇 개 차원이 점수를 만드나")
    say()
    for nm, w in [("기술용 전체", w_all)] + [("폴드 %d" % i["fold"], Ws[i["fold"]])
                                            for i in info if i["layer"] == ml]:
        a = np.abs(w)
        o = np.sort(a)[::-1]
        tot = o.sum()
        say("%-12s 상위 1차원 %.3f · 상위 10 %.3f · 상위 50 %.3f · 상위 24 %.3f (|w| 합 비중)"
            % (nm, o[0] / tot, o[:10].sum() / tot, o[:50].sum() / tot, o[:24].sum() / tot))
    say()
    say("PCA 24 성분으로 줄였으므로 w 는 원 공간에서 **24차원 부분공간에 놓인다**(랭크 ≤ 24).")
    say("그러나 그 24차원이 원 좌표계에서 희소하다는 뜻은 아니다 — 위 비중이 그걸 보여준다.")

    np.savez_compressed(AUD / "direction_w.npz",
                        w_descriptive=w_all.astype(np.float32),
                        b_descriptive=np.array([b_all]),
                        layer=np.array([ml]), C=np.array([mc]),
                        **{("w_fold%d" % i["fold"]): Ws[i["fold"]].astype(np.float32)
                           for i in info},
                        **{("b_fold%d" % i["fold"]): np.array([Bs[i["fold"]]]) for i in info},
                        fold_layer=np.array([i["layer"] for i in info]),
                        fold_C=np.array([i["C"] for i in info]))
    (AUD / "direction.json").write_text(json.dumps(
        dict(folds=info, gate_max=gmax, cos_same_layer=cos_same,
             desc_layer=int(ml), desc_C=float(mc),
             desc_insample_auc=float(auc_of(y, s_all))), ensure_ascii=False, indent=1),
        encoding="utf-8")
    (AUD / "direction.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "direction.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
