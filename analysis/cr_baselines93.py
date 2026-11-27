"""Camera-ready C3-(3) — 93개 자체 라벨에서 **길이 단독 · base_acc 단독** AUC.

리뷰어 EJxd (3) 요구: "프로브와 **같은 fold** 로 문제 길이만 쓴 AUC, 기본 정답률만 쓴 AUC".
`probe_gen_report_supp_w2048.txt`(프로브 0.872 를 낸 그 실행)는 기준선 셋에
base_acc·greedy정답여부·greedy토큰수만 있었고 **길이가 없었다** → 그 칸을 채운다.

평가 경로는 `probe_final_eval` 의 함수를 import 한다(폴드·PCA 건너뛰기·nested 선택).
여기서 다시 구현하면 0.872 와 비교가 안 된다.

**재현 게이트**: 세 모델 프로브 AUC 가 커밋된 보고서 값(0.981 · 0.762 · 0.874)과
소수 셋째 자리까지 같지 않으면 **멈춘다**. 행 집합이 어긋난 채로 기준선을 내면 비교가 깨진다.

실행: .venv/Scripts/python.exe analysis/cr_baselines93.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from probe_final_eval import (auc_of, bacc_of, make_plan, nested_scores,  # noqa: E402
                              resid)

P = ROOT / "experiments" / "results" / "probe"
#  93행 = 30 + 31 + 32.  DeepSeek 은 보충판이다 — 기본 npz 는 사전등록 교집합판(21행)으로
#  되돌려 놓았으므로(#DS-RELABEL 기록) 0.872 를 낸 그 행 집합은 `_supp` 에 있다.
MODELS = [("Skywork", "Skywork-OR1-Math-7B_gen2048.npz", 30, 0.981),
          ("Olmo", "Olmo-3-7B-Think_gen2048.npz", 31, 0.762),
          ("DeepSeek", "DeepSeek-R1-0528-Qwen3-8B_gen2048_supp.npz", 32, 0.874)]
NPERM = 10000
OUT = []


def say(m=""):
    print(m, flush=True)
    OUT.append(m)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rank_null(n_pos, n_neg, rng):
    """순위 AUC 의 라벨 셔플 null — (n_pos, n_neg) 만으로 정해진다."""
    y = np.r_[np.ones(n_pos, bool), np.zeros(n_neg, bool)]
    x = np.arange(n_pos + n_neg, dtype=float)
    v = np.empty(NPERM)
    for i in range(NPERM):
        v[i] = auc_of(rng.permutation(y).astype(int), x)
    return float(np.percentile(v, 5)), float(np.percentile(v, 95))


def fitted(X, y):
    """1차원 특징을 같은 nested 경로로 통과시킨 AUC. PCA 는 d<=24 라 자동 건너뜀."""
    if float(np.std(X)) == 0:
        return None
    pb = make_plan({0: X.reshape(-1, 1)}, y, [0], 5, 0)
    if pb is None:
        return None
    s, _ = nested_scores(y, [0], pb)
    return float(auc_of(y, s))


def main():
    rng = np.random.default_rng(0)
    say("# C3-(3) 자체 라벨 93행 — 길이 단독 · base_acc 단독 AUC (프로브와 같은 폴드)")
    say("=" * 100)
    say("경로: probe_final_eval.make_plan / nested_scores (창 2048 프로브와 글자 그대로 같다)")
    say("각 칸 두 숫자: **적합**(1차원을 같은 nested 로지스틱에 통과) · **순위**(학습 없이 그 값 자체)")
    say("")

    feats_names = [("len", "log(단어수)"), ("base_acc", "base_acc (k=8)"),
                   ("n_tok", "greedy 토큰수"), ("correct", "greedy 정답여부")]
    acc = {k: {"fit": [], "rank": []} for k, _ in feats_names}
    probe_aucs, bands = [], []
    rows_total = 0

    for alias, fname, n_exp, auc_exp in MODELS:
        f = P / fname
        z = np.load(f, allow_pickle=True)
        layers = [int(x) for x in z["layers"]]
        k8 = np.asarray(z["gen_k"], int) == 8
        y = np.asarray(z["y"], int)[k8]
        words = np.asarray(z["words"], float)[k8]
        n = len(y)
        rows_total += n
        say(f"## {alias} · {fname}")
        say(f"   sha256 {sha(f)}")
        say(f"   n {n} (robust {int(y.sum())} / spurious {int((1 - y).sum())})")
        assert n == n_exp, f"{alias}: 행 수 {n} != 기대 {n_exp} — 행 집합이 다르다"

        #  재현 게이트
        pf = {l: z[f"h{l}"][k8] for l in layers}
        plan = make_plan(pf, y, layers, 5, 0)
        s, picks = nested_scores(y, layers, plan)
        a_probe = float(auc_of(y, s))
        ok = abs(a_probe - auc_exp) < 5e-4
        say(f"   재현 게이트: 프로브 AUC {a_probe:.3f} vs 커밋값 {auc_exp:.3f} "
            f"→ {'일치' if ok else '**불일치**'}")
        if not ok:
            raise SystemExit(f"{alias} 재현 실패 — 중단한다")
        probe_aucs.append(a_probe)

        lo, hi = rank_null(int(y.sum()), int((1 - y).sum()), rng)
        bands.append((lo, hi))
        say(f"   순위 AUC 셔플 null 95% [{lo:.3f}, {hi:.3f}]  (n·클래스비율만으로 정해진다)")

        vals = {"len": np.log(np.maximum(1, words)),
                "base_acc": np.asarray(z["base_acc"], float)[k8],
                "n_tok": np.asarray(z["n_tok"], float)[k8],
                "correct": np.asarray(z["correct"], float)[k8]}
        for key, label in feats_names:
            x = vals[key]
            if float(np.std(x)) == 0:
                say(f"   {label:<18} 분산 0 → 판정 불가 (전 행 동일값 {x[0]:.3g})")
                acc[key]["fit"].append(np.nan); acc[key]["rank"].append(np.nan)
                continue
            fa = fitted(x, y)
            ra = float(auc_of(y, x))
            acc[key]["fit"].append(fa if fa is not None else np.nan)
            acc[key]["rank"].append(ra)
            mk = " ▲" if ra > hi else (" ▼" if ra < lo else "")
            say(f"   {label:<18} 적합 {fa if fa is None else f'{fa:.3f}'} · 순위 {ra:.3f}{mk}")
        say("")

    say("=" * 100)
    say(f"## 모델평균 (행 합계 {rows_total})")
    say(f"   프로브 (창 2048, PCA24+로지스틱)   **{np.mean(probe_aucs):.3f}**  "
        f"· null 상단 평균 {np.mean([h for _, h in bands]):.3f}")
    res = {"probe_mean": float(np.mean(probe_aucs)), "n_rows": rows_total}
    for key, label in feats_names:
        fv = [v for v in acc[key]["fit"] if not np.isnan(v)]
        rv = [v for v in acc[key]["rank"] if not np.isnan(v)]
        fm = float(np.mean(fv)) if fv else float("nan")
        rm = float(np.mean(rv)) if rv else float("nan")
        say(f"   {label:<30} 적합 {fm:.3f} · 순위 {rm:.3f}   (유효 모델 {len(fv)}/{len(MODELS)})")
        res[key] = dict(fit_mean=fm, rank_mean=rm,
                        fit=[None if np.isnan(v) else v for v in acc[key]["fit"]],
                        rank=[None if np.isnan(v) else v for v in acc[key]["rank"]])
    say("")
    say("읽는 법: 프로브가 세 기준선 전부보다 높으면 '길이·정답률의 대리' 설명이 약해진다.")
    say("반대로 어느 기준선이 프로브에 가까우면 그 양을 읽고 있을 가능성이 남는다.")
    say("순위 AUC 가 모델마다 부호를 바꾸면(▲/▼ 혼재) 그 양은 셋 전체에서 일관된 신호가 아니다.")

    rep = ROOT / "experiments" / "results" / "cr_baselines93.txt"
    rep.write_text("\n".join(OUT) + "\n", encoding="utf-8")
    (ROOT / "experiments" / "results" / "cr_baselines93.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n저장 " + str(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
