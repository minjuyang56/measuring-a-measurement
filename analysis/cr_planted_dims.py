"""Camera-ready C3-(5) — 심은 신호(planted signal) 검정력을 **실제 차원까지** 확장.

리뷰어 EJxd (5): "심은 신호 실험의 차원이 24인지 400인지 확인해서 통일하고 σ 정의를 적어라."

사실관계(코드 확인): `label_audit.py` (e) 는 d ∈ {10, 40, 400} 에서만 쟀고,
우리 실제 특징 차원은 **3584(Skywork) · 4096(Olmo·DeepSeek)** 이다. PCA 24 는
그 안에서 돌아가는 **축소 단계**이지 심은 차원이 아니다. 두 숫자는 다른 단계를 가리킨다.
그 간격을 추측으로 메우지 않고 **d = 24 · 400 · 3584 · 4096 을 직접 재서** 채운다.

σ 정의 (label_audit.py:316 과 **같은 식**):
    X ~ N(0, 1)^{n x d};  X[:, 0] += shift * y
즉 신호는 **열 0 하나**에만 있고 단위는 그 차원의 표준편차다. robust 행만 +shift.
평가 경로는 `probe_final_eval.make_plan` / `nested_scores` — 실제 프로브와 같다
(d > 24 면 폴드 학습분에서 PCA 24 로 줄인다).

라벨은 공식 33문제의 실제 라벨 분포(robust 20 / spurious 13)를 쓴다.

실행: .venv/Scripts/python.exe analysis/cr_planted_dims.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from probe_final_eval import auc_of, make_plan, nested_scores  # noqa: E402

DIMS = (10, 24, 40, 400, 3584, 4096)
SHIFTS = (1.0, 3.0, 8.0, 20.0)
REPS = 5           # label_audit 은 1회였다 — 같은 시드 1회 + 반복 평균을 둘 다 적는다
OUT = []


def say(m=""):
    print(m, flush=True)
    OUT.append(m)


def main():
    #  **label_audit 과 같은 y 를 쓴다** — 공식 33문제의 실제 라벨을 실제 순서로.
    #  처음에는 정렬된 [1]*20+[0]*13 을 썼는데 `label_audit.txt` 를 재현하지 못했다:
    #  StratifiedKFold 의 폴드 분할이 y 의 **순서**에 의존하므로 같은 분포라도 값이 달라진다.
    #  (측정으로 확인: d=10/3σ 가 0.885 vs 원본 0.996.)
    sys.path.insert(0, str(ROOT / "experiments"))
    from h21_uncertainty import problems          # label_audit.py:56 과 같은 출처
    rows = problems()
    y = np.array([r["y"] for r in rows], int)
    n = len(y)
    say("# C3-(5) 심은 신호 검정력 — 차원을 **실제 규모까지** 확장")
    say("=" * 96)
    say(f"n {n} (robust {int(y.sum())} / spurious {int((1 - y).sum())}) · 평가 경로 = 실제 프로브와 동일")
    say("σ 정의: X ~ N(0,1)^(n×d) · X[:,0] += σ·y  →  신호는 **열 하나**, 단위는 그 차원의 SD")
    say("PCA 24 는 경로 **안**의 축소 단계다(d>24 일 때). 심은 차원 d 와 혼동하면 안 된다.")
    say("")
    say("## (a) label_audit.py 와 같은 1회 실행 (seed 0) — 그 표를 재현하고 확장한다")
    say("   **재현 게이트**: d=10·40·400 이 label_audit.txt 와 같아야 한다. 어긋나면 멈춘다.")
    say(f"   {'차원':>6}" + "".join(f"{f'{s}σ':>10}" for s in SHIFTS))
    single = {}
    for d in DIMS:
        cells = []
        for sh in SHIFTS:
            r2 = np.random.default_rng(0)
            Xd = r2.normal(0, 1, (n, d))
            Xd[:, 0] += sh * y
            pl = make_plan({0: Xd}, y, [0])
            sd = nested_scores(y, [0], pl)
            sd = sd[0] if isinstance(sd, tuple) else sd
            cells.append(float(auc_of(y, sd)))
        single[d] = cells
        mark = "  <- 우리 특징 차원" if d in (3584, 4096) else ("  <- PCA 성분 수" if d == 24 else "")
        say(f"   {d:>6}" + "".join(f"{c:>10.3f}" for c in cells) + mark)
    #  커밋된 label_audit.txt (e) 와 대조 — 세 줄이 같아야 이 확장을 믿을 수 있다
    REF = {10: [0.669, 0.996, 1.000, 1.000], 40: [0.715, 0.873, 0.927, 0.946],
           400: [0.515, 0.585, 0.685, 0.696]}
    bad = [(d, i, single[d][i], v) for d, vs in REF.items()
           for i, v in enumerate(vs) if abs(single[d][i] - v) > 5e-4]
    say("")
    if bad:
        for d, i, got, want in bad:
            say(f"   **불일치** d={d} {SHIFTS[i]}σ: {got:.3f} vs label_audit {want:.3f}")
        raise SystemExit("label_audit.txt (e) 를 재현하지 못했다 — 중단한다")
    say("   재현 게이트: d=10·40·400 × 4σ = 12칸 **전부 일치** (label_audit.txt (e))")
    say("")
    say("## (b) 시드 %d회 평균 ± 표준편차 — 1회 값이 시드 운인지 본다" % REPS)
    say(f"   {'차원':>6}" + "".join(f"{f'{s}σ':>18}" for s in SHIFTS))
    multi = {}
    t0 = time.time()
    for d in DIMS:
        cells, txt = [], []
        for sh in SHIFTS:
            v = []
            for rep in range(REPS):
                r2 = np.random.default_rng(1000 + rep)
                Xd = r2.normal(0, 1, (n, d))
                Xd[:, 0] += sh * y
                pl = make_plan({0: Xd}, y, [0])
                sd = nested_scores(y, [0], pl)
                sd = sd[0] if isinstance(sd, tuple) else sd
                v.append(float(auc_of(y, sd)))
            cells.append((float(np.mean(v)), float(np.std(v))))
            txt.append(f"{np.mean(v):.3f}±{np.std(v):.3f}")
        multi[d] = cells
        say(f"   {d:>6}" + "".join(f"{t:>18}" for t in txt))
    say("")
    say(f"(소요 {time.time() - t0:.0f}s)")
    say("")
    say("## 읽는 법")
    say("* 같은 신호 세기에서 차원이 오르면 AUC 가 내려간다 = n=33 에서 이 경로의 **검정력 상한**이다.")
    say("* 실제 차원(3584·4096)에서 20σ 가 어디까지 올라오는지가 리포트에 쓸 수다 —")
    say("  d=400 은 그 상한을 **낙관적으로** 보여 주는 대리값이었다.")
    say("* 이 표는 통과/실패 판정이 아니다. 어떤 null 도 이 값으로 다시 읽지 않는다.")

    rep = ROOT / "experiments" / "results" / "cr_planted_dims.txt"
    rep.write_text("\n".join(OUT) + "\n", encoding="utf-8")
    (ROOT / "experiments" / "results" / "cr_planted_dims.json").write_text(
        json.dumps(dict(n=n, n_pos=20, n_neg=13, dims=list(DIMS), shifts=list(SHIFTS),
                        reps=REPS, single=single, multi=multi),
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n저장 " + str(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
