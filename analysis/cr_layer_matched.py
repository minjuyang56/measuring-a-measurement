"""Camera-ready — 표 1 의 **층 선택을 양쪽에 맞춘다** (리뷰어 6ceS).

6ceS 지적: "표 1 캡션은 고정 L/2 층이라고 적었는데 코드는 폴드 안에서 층을 고른다. 코드가 기준이다."

코드 확인 결과 **캡션이 틀렸고, 더 나쁘게는 세 행이 서로 다른 설정이었다**:
  * 1행 (자체 k=8, 0.872): `nested_scores` 가 폴드마다 층 4후보 중 하나를 **내부 CV 로 고른다**
    (실측 고른 층: Skywork [14,21,14,14] · Olmo [8,8,8,8,8] · DeepSeek [18,18,18]).
  * 2행 (주최측 전이):   `sub2048` 가중치 = **층 L/2 고정** (제출물이 층을 고를 수 없다).
  * 3행 (주최측 직접학습): 공식 33 특징 파일에 **L/2 층만 추출돼 있어** 고정이다.
즉 머리글 비교에 '층 선택 자유도' 차이가 섞여 있었다.

그래서 1행을 **층 L/2 하나만 후보로** 다시 계산해 양쪽을 맞춘 값을 낸다. 나머지는 전부 동일
(같은 행·같은 폴드 시드·같은 PCA 24·같은 C 격자·같은 class_weight).

실행: .venv/Scripts/python.exe analysis/cr_layer_matched.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from probe_final_eval import auc_of, bacc_of, make_plan, nested_scores, resid  # noqa: E402

P = ROOT / "experiments" / "results" / "probe"
#  (별칭, 파일, 기대 행수, 커밋된 4후보 AUC, L/2 층 인덱스)
MODELS = [("Skywork", "Skywork-OR1-Math-7B_gen2048.npz", 30, 0.981, 14),
          ("Olmo", "Olmo-3-7B-Think_gen2048.npz", 31, 0.762, 16),
          ("DeepSeek", "DeepSeek-R1-0528-Qwen3-8B_gen2048_supp.npz", 32, 0.874, 18)]
NPERM = 1000
OUT = []


def say(m=""):
    print(m, flush=True)
    OUT.append(m)


def main():
    say("# 표 1 층 일치 — 자체 k=8 프로브를 **층 L/2 고정**으로 다시 계산")
    say("=" * 96)
    say("주최측 두 행(전이·직접학습)은 L/2 고정이다. 1행만 4후보 내부CV 였다 → 맞춘다.")
    say("")
    free, fixed, res = [], [], {}
    for alias, fname, n_exp, auc_exp, mid in MODELS:
        z = np.load(P / fname, allow_pickle=True)
        layers = [int(x) for x in z["layers"]]
        k8 = np.asarray(z["gen_k"], int) == 8
        y = np.asarray(z["y"], int)[k8]
        words = np.asarray(z["words"], float)[k8]
        assert len(y) == n_exp, f"{alias} 행 수 {len(y)} != {n_exp}"
        assert mid in layers, f"{alias}: L/2 층 {mid} 가 후보 {layers} 에 없다"
        lw = np.log(np.maximum(1, words))

        #  (가) 4후보 내부CV — 커밋값 재현 게이트
        pf = {l: z[f"h{l}"][k8] for l in layers}
        s_free, picks = nested_scores(y, layers, make_plan(pf, y, layers, 5, 0))
        a_free = float(auc_of(y, s_free))
        ok = abs(a_free - auc_exp) < 5e-4
        #  (나) L/2 하나만 후보
        pf1 = {mid: z[f"h{mid}"][k8]}
        plan1 = make_plan(pf1, y, [mid], 5, 0)
        s_fix, _ = nested_scores(y, [mid], plan1)
        a_fix = float(auc_of(y, s_fix))

        say(f"## {alias} · n {len(y)} (robust {int(y.sum())} / spurious {int((1 - y).sum())}) · L/2 = 층 {mid}")
        say(f"   (가) 층 4후보 내부CV   AUC **{a_free:.3f}**  (커밋값 {auc_exp:.3f} → "
            f"{'일치' if ok else '**불일치**'}) · 고른 층 {[p[0] for p in picks]}")
        if not ok:
            raise SystemExit(f"{alias} 재현 실패 — 중단")
        say(f"   (나) 층 L/2 고정        AUC **{a_fix:.3f}** · 길이잔차 {auc_of(y, resid(s_fix, lw)):.3f} "
            f"· balanced acc {bacc_of(y, s_fix):.3f}")
        say(f"   차 (나)-(가) = {a_fix - a_free:+.3f}")
        say("")
        free.append(a_free); fixed.append(a_fix)
        res[alias] = dict(n=len(y), free=a_free, fixed=a_fix, layers_picked=[p[0] for p in picks],
                          mid=mid, resid_fixed=float(auc_of(y, resid(s_fix, lw))),
                          bacc_fixed=float(bacc_of(y, s_fix)))

    say("=" * 96)
    say(f"## 모델평균 — 층 4후보 **{np.mean(free):.3f}**  vs  층 L/2 고정 **{np.mean(fixed):.3f}** "
        f"(차 {np.mean(fixed) - np.mean(free):+.3f})")
    say("")
    say("읽는 법: 두 값이 비슷하면 표 1 의 간격은 '층 선택 자유도' 탓이 아니다.")
    say("논문 표 1 에는 **층을 맞춘 값**을 머리글로 쓰고 4후보 값을 같이 적는다.")
    res["mean_free"] = float(np.mean(free))
    res["mean_fixed"] = float(np.mean(fixed))

    rep = ROOT / "experiments" / "results" / "cr_layer_matched.txt"
    rep.write_text("\n".join(OUT) + "\n", encoding="utf-8")
    (ROOT / "experiments" / "results" / "cr_layer_matched.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n저장 " + str(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
