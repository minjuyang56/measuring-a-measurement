"""이 조사가 쓴 네 장치의 단위검사. **합성 데이터만** 쓴다(실제 라벨·특징 미사용).

검사하는 것:
  T1 아핀 분해 등식 — `score(Σ w_s x_s) == Σ w_s score(x_s)` (temporal.py 의 전제)
  T2 **가족별 최대통계량 보정의 교정** — 신호를 심지 않은 데이터에서 통과율이 약 5% 여야 한다.
     이게 hypotheses.py 의 '통과 0개' 를 믿을 수 있게 만드는 유일한 검사다.
  T3 Spearman 구현 — 알려진 값과 맞대고, 분산 0 에서 nan 을 돌려주는지
  T4 특징 계산기 — 손으로 셀 수 있는 작은 문자열에서
  T5 **순환 가드** — 특징이 라벨과 같으면 robust 안에서 상수가 되어 판정 불가가 나와야 한다

실행: .venv/Scripts/python.exe audit/probe_mechanism/tests.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(HERE))

from hypotheses import feats, sp                        # noqa: E402

OK = []


def chk(name, cond, detail=""):
    OK.append(bool(cond))
    print("%s %-46s %s" % ("PASS" if cond else "FAIL", name, detail), flush=True)


def t1_affine():
    rng = np.random.default_rng(0)
    n, d, ns = 40, 60, 16
    X = rng.standard_normal((n, d)).astype(np.float32)
    y = (rng.random(n) < 0.5).astype(int)
    segs = rng.standard_normal((n, ns, d)).astype(np.float32)
    ln = np.array([len(b) for b in np.array_split(np.arange(1000), ns)], float)
    w = ln / ln.sum()
    sc = StandardScaler().fit(X)
    pca = PCA(n_components=12, random_state=0).fit(sc.transform(X))
    m = LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)
    m.fit(pca.transform(sc.transform(X)), y)

    def f(V):
        return m.decision_function(pca.transform(sc.transform(V)))

    rec = np.einsum("s,nsd->nd", w, segs.astype(np.float64)).astype(np.float32)
    lhs = f(rec)
    rhs = np.stack([f(segs[:, s, :]) for s in range(ns)], 1) @ w
    gap = float(np.max(np.abs(lhs - rhs)))
    chk("T1 아핀 분해 등식", gap < 1e-4, "최대절대차 %.2e" % gap)


def t2_fwer():
    """신호 없는 데이터에서 가족별 보정의 통과율이 약 5% 여야 한다."""
    rng = np.random.default_rng(1)
    n, nf, reps = 26, 27, 200
    hits = 0
    for _ in range(reps):
        F = rng.standard_normal((n, nf))
        s = rng.standard_normal(n)
        obs = max(abs(sp(F[:, j], s)) for j in range(nf))
        mx = [max(abs(sp(F[:, j], rng.permutation(s))) for j in range(nf)) for _ in range(200)]
        hits += int(obs > np.percentile(mx, 95))
    rate = hits / reps
    chk("T2 가족별 보정 교정 (신호 0)", 0.01 <= rate <= 0.12,
        "통과율 %.3f (이론 0.05, 200회 SD≈0.015)" % rate)


def t3_spearman():
    a = np.array([1.0, 2, 3, 4, 5])
    chk("T3a 완전 단조 ρ=+1", abs(sp(a, a) - 1.0) < 1e-12, "%.6f" % sp(a, a))
    chk("T3b 역단조 ρ=−1", abs(sp(a, -a) + 1.0) < 1e-12, "%.6f" % sp(a, -a))
    chk("T3c 분산 0 -> nan", np.isnan(sp(np.ones(5), a)), "%s" % sp(np.ones(5), a))
    #  타이가 있는 알려진 사례 (순위 평균이 아니라 argsort 기반이라 타이 처리가 다를 수 있다)
    b = np.array([1.0, 1, 2, 3, 4])
    chk("T3d 타이 포함 유한값", np.isfinite(sp(b, a)), "%.4f" % sp(b, a))


def t4_feats():
    txt = r"Let $x$ be a number. Then $x + y = 3$. Wait, that is wrong. Let me recheck: $x=1$."
    o = feats(txt)
    chk("T4a 기호 종류 >= 2 (x, y)", o["h1_n_sym_distinct"] >= 2, "%g" % o["h1_n_sym_distinct"])
    chk("T4b 등호 2개", o["h1_n_eq"] == 2, "%g" % o["h1_n_eq"])
    chk("T4c wait 1건", o["h2_wait"] == 1, "%g" % o["h2_wait"])
    chk("T4d recheck 1건", o["h2_recheck"] == 1, "%g" % o["h2_recheck"])
    chk("T4e mistake 1건 (wrong)", o["h2_mistake"] == 1, "%g" % o["h2_mistake"])
    chk("T4f 치환 표현 >= 2 (Let x2)", o["h1_n_subst"] >= 2, "%g" % o["h1_n_subst"])
    chk("T4g 수식 비율 0~1", 0.0 < o["h1_span_frac"] < 1.0, "%.3f" % o["h1_span_frac"])


def t5_circular_guard():
    """특징 == 라벨 이면 robust 안에서 상수 -> 비순환 칸이 nan(판정 불가)이어야 한다.
    동시에 AUC(라벨)는 1.0 이 나와야 한다 — '라벨을 맞히지만 설명하지 않는다' 의 극단 사례."""
    from probe_final_eval import auc_of
    rng = np.random.default_rng(2)
    n = 30
    y = np.array([1] * 26 + [0] * 4)
    s = rng.standard_normal(n)
    v = y.astype(float)                       # 특징 = 라벨
    a = auc_of(y, v)
    r = sp(v[y == 1], s[y == 1])
    chk("T5a 특징=라벨 -> AUC 1.0", abs(a - 1.0) < 1e-12, "%.4f" % a)
    chk("T5b 특징=라벨 -> ρ|robust nan", np.isnan(r), "%s" % r)


def main():
    print("프로브 기제 조사 — 단위검사 (합성 데이터만)")
    print("=" * 76)
    t1_affine()
    t2_fwer()
    t3_spearman()
    t4_feats()
    t5_circular_guard()
    print("=" * 76)
    print("%d/%d 통과" % (sum(OK), len(OK)))
    return 0 if all(OK) else 1


if __name__ == "__main__":
    raise SystemExit(main())
