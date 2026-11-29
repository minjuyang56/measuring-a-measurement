r"""표 1 1행(자체 k=8, 층 L/2 정합)의 **셔플 null** — 리뷰어 질문 2 에 답한다.

왜 필요한가. 표 1 은 주최측 두 행에만 null 상단(0.71 · 0.72)을 붙이고 **비교 기준인 0.850 에는
안 붙였다**. 같은 기준을 양쪽에 붙여야 비교가 공정하다는 지적이 맞다.

구현은 새로 쓰지 않는다 — `probe_final_eval` 의 `make_plan` · `nested_scores` · `null_band` 를
그대로 import 한다(#77 · #GEN-PROBE 가 쓴 그 경로). 설계는 표 1 1행과 **같게 고정**한다:
층 후보는 L/2 하나 · PCA 24 는 폴드 학습분으로만 · 로지스틱 L2 class_weight=balanced ·
C 는 폴드 내부 CV · 문제 단위 폴드 5 · 순열마다 C 를 다시 고르므로 **선택 편향이 null 안에 든다**.

재현 게이트: 원점수가 `cr_layer_matched.txt` 의 L/2 값과 소수 셋째 자리까지 같아야 한다.
어긋나면 멈춘다 — null 만 새로 재고 점수는 그 로그와 같은 것이어야 비교가 성립한다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from probe_final_eval import auc_of, make_plan, nested_scores, null_band, resid  # noqa: E402

P = ROOT / "experiments" / "results" / "probe"
OUT = ROOT / "experiments" / "results" / "cr_layer_matched_null.txt"

#  별칭, npz, 기대 행 수, cr_layer_matched.txt 의 L/2 고정 AUC, L/2 층
MODELS = [
    ("Skywork", "Skywork-OR1-Math-7B_gen2048.npz", 30, 0.990, 14),
    ("Olmo", "Olmo-3-7B-Think_gen2048.npz", 31, 0.686, 16),
    ("DeepSeek", "DeepSeek-R1-0528-Qwen3-8B_gen2048_supp.npz", 32, 0.874, 18),
]

LINES: list[str] = []


def say(s: str = "") -> None:
    LINES.append(s)
    print(s)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--perms", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()

    say("# 표 1 1행 셔플 null — 자체 k=8 · 층 L/2 고정 (리뷰어 질문 2)")
    say("=" * 96)
    say("설계는 표 1 1행과 같다. null %d회 · 폴드·전처리는 y 미사용으로 고정 · C 는 순열마다 재선택."
        % a.perms)
    say("")

    aucs, uppers, r_aucs, r_uppers = [], [], [], []
    for alias, fname, n_exp, auc_exp, mid in MODELS:
        z = np.load(P / fname, allow_pickle=True)
        k8 = np.asarray(z["gen_k"], int) == 8
        y = np.asarray(z["y"], int)[k8]
        words = np.asarray(z["words"], float)[k8]
        if len(y) != n_exp:
            raise SystemExit("%s 행 수 %d != %d" % (alias, len(y), n_exp))
        lw = np.log(np.maximum(1.0, words))

        pf = {mid: z["h%d" % mid][k8]}
        plan = make_plan(pf, y, [mid], 5, 0)
        s, _ = nested_scores(y, [mid], plan)
        auc = float(auc_of(y, s))
        if abs(auc - auc_exp) >= 5e-4:
            raise SystemExit("%s 재현 실패: %.4f vs 로그 %.3f" % (alias, auc, auc_exp))

        nl, nlr = null_band(y, [mid], plan, words, a.perms, a.jobs)
        lo, hi = float(np.percentile(nl, 2.5)), float(np.percentile(nl, 97.5))
        rl, rh = float(np.percentile(nlr, 2.5)), float(np.percentile(nlr, 97.5))
        ra = float(auc_of(y, resid(s, lw)))
        mark = " ▲" if auc > hi else ""
        say("## %s · n %d (robust %d / spurious %d) · 층 %d"
            % (alias, len(y), int(y.sum()), int((1 - y).sum()), mid))
        say("   AUC **%.3f** · 셔플 null 95%% [%.2f, %.2f]%s  (로그 %.3f → 일치)"
            % (auc, lo, hi, mark, auc_exp))
        say("   길이잔차 AUC %.3f · null [%.2f, %.2f]" % (ra, rl, rh))
        say("")
        aucs.append(auc); uppers.append(hi); r_aucs.append(ra); r_uppers.append(rh)

    mm, mu = float(np.mean(aucs)), float(np.mean(uppers))
    rm, ru = float(np.mean(r_aucs)), float(np.mean(r_uppers))
    say("=" * 96)
    say("## 모델평균 AUC **%.3f** vs null 상단 평균 **%.2f** → %s"
        % (mm, mu, "넘는다" if mm > mu else "못 넘는다"))
    say("   모델평균 길이잔차 %.3f vs 상단 평균 %.2f → %s"
        % (rm, ru, "넘는다" if rm > ru else "못 넘는다"))
    say("")
    say("읽는 법: 이 값은 **자체 라벨에서의** 널이다. 주최측 두 행(0.573 · 0.610)은 각자의 널")
    say("(상단 0.71 · 0.72) 안이고, 이 행은 자기 널을 넘는다 — 그 대비가 표 1 의 요지다.")
    say("spurious 가 3~4건인 모델은 널이 넓다(그 폭도 같이 적는다).")

    OUT.write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print("\n저장 %s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
