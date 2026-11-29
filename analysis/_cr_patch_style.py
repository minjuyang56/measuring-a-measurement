r"""공식 NeurIPS 양식에서 7쪽 -> 6쪽. **상세를 부록으로 옮기고 결과는 하나도 빼지 않는다.**

양식의 본문 폭이 5.5in(폴백 6.5in)이라 쪽수 계산 구역이 6 -> 7쪽이 됐다. 초과량을
`_cr_measure_overflow.py` 로 **2,105자**로 재고, 그만큼을 §2·§4 의 **부연**에서 덜어 부록
(쪽수 제외 구역)으로 옮긴다. 본문에는 결론 문장과 핵심 수치를 남긴다.

게이트: **파일 전체의 소수 숫자 집합이 변하지 않아야 한다.** 옮기는 것이지 지우는 것이
아니므로 하나라도 사라지면 멈춘다.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"
BS = chr(92)
NUM = re.compile(r"\d\.\d{3,4}")

#  (본문에서 뺄 것, 본문에 남길 것, 부록으로 옮길 것)
MOVES: list[tuple[str, str, str]] = [
    # --- §4(a) 부호 반전 검정의 수치 상세 ---
    ("The stronger test is a second data\n"
     "set where the confound's sign is \\emph{reversed}, and we had one: on the official 33 problems\n"
     "shorter problems are robust (length$\\to$robust AUC $0.669$), on our own 88 longer ones are\n"
     "($0.372$). Memorisation scores followed the flip to within $0.017$--$0.035$ AUC ($0.704$ then\n"
     "$0.389$), identifying them as a length proxy in a way residualisation cannot. That closed five\n"
     "hypotheses at once.",
     "The stronger test is a second data set where the\n"
     "confound's sign is \\emph{reversed}, and we had one; memorisation scores followed the flip to\n"
     "within $0.017$--$0.035$ AUC, identifying them as a length proxy in a way residualisation cannot,\n"
     "and that closed five hypotheses at once (\\emph{Supporting detail}).",
     "\\textbf{The sign-reversal check (\\S\\ref{sec:checkpoints}a).} On the official 33 problems\n"
     "shorter problems are robust (length$\\to$robust AUC $0.669$); on our own 88, longer ones are\n"
     "($0.372$). The memorisation scores followed that flip to within $0.017$--$0.035$ AUC ($0.704$\n"
     "then $0.389$), which is why we read them as a length proxy rather than residualising them.\n"),
    # --- §4(b) 두 가지 주의 ---
    ("\n\nTwo caveats keep these from being over-read. The overlaps are 17 and 19 problems, so a binomial\n"
     "standard error of $6$--$10$ percentage points sits on each rate; and the $k{=}8$ overlap has a\n"
     "ceiling effect, most of its rows having $\\texttt{base\\_acc}=1.0$ and $\\texttt{max\\_drop}=0$, so both\n"
     "runs call them robust easily. The \\emph{direction} --- more samples, more reproducible --- is\n"
     "supported by two independent measurements; the \\emph{size} is not pinned by two rows of 17 and 19.",
     "",
     "\\textbf{Two caveats on the re-run rates (\\S\\ref{sec:checkpoints}b).} The overlaps are 17 and 19\n"
     "problems, so a binomial standard error of $6$--$10$ percentage points sits on each rate; and the\n"
     "$k{=}8$ overlap has a ceiling effect, most of its rows having $\\texttt{base\\_acc}=1.0$ and\n"
     "$\\texttt{max\\_drop}=0$, so both runs call them robust easily. The \\emph{direction} --- more\n"
     "samples, more reproducible --- is supported by two independent measurements; the \\emph{size} is\n"
     "not pinned by two rows of 17 and 19.\n"),
    # --- §4(b) 세 번째 측정(하위표집 곡선) ---
    ("A third measurement puts a curve on it: sub-sampling the $k{=}8$ evidence down to $k'$ and\n"
     "re-deriving labels flips $0.2$--$16.6\\%$ of them depending on model and $k'$, and the downstream AUC\n"
     "moves with a standard deviation of $0.015$--$0.073$ across seeds --- a conditional lower bound,\n"
     "since it re-labels a fixed problem set rather than re-running screening.\n",
     "A sub-sampling curve in the \\emph{Supporting detail} section puts a conditional lower bound on\n"
     "the same effect.\n",
     "\\textbf{The sub-sampling curve (\\S\\ref{sec:checkpoints}b).} Sub-sampling the $k{=}8$ evidence\n"
     "down to $k'$ and re-deriving labels flips $0.2$--$16.6\\%$ of them depending on model and $k'$,\n"
     "and the downstream AUC moves with a standard deviation of $0.015$--$0.073$ across seeds. It is a\n"
     "conditional lower bound, since it re-labels a fixed problem set rather than re-running screening.\n"),
    # --- §4(b) 옛 판의 압축 오류 자기정정 ---
    (" The earlier version of this report compressed all of these\n"
     "into ``about a quarter flip'', which reads the changed-setting number as if it were the re-run\n"
     "number; at $k{=}8$ and identical settings the flip rate is $6\\%$, and the quarter-scale figures\n"
     "belong to $k{=}4$ or to a changed setting.",
     "",
     "\\textbf{What ``about a quarter flip'' got wrong (\\S\\ref{sec:checkpoints}b).} An earlier version\n"
     "of this report compressed all of these into one phrase, which reads the changed-setting number as\n"
     "if it were the re-run number. At $k{=}8$ and identical settings the flip rate is $6\\%$; the\n"
     "quarter-scale figures belong to $k{=}4$ or to a changed setting.\n"),
    # --- §2 특징: 아홉 번째 샘플 비대칭의 부연 ---
    ("That continuation is \\textbf{not one of the eight samples the\n"
     "label aggregates}: those were drawn at $T{=}0.6$ and only their accuracy counts were retained, so\n"
     "the features come from a ninth, separately generated greedy pass under the same prompt. The\n"
     "asymmetry this leaves --- a deterministic feature against a label that averages eight stochastic\n"
     "solutions --- is measured, not waved away: a 4-sample average at the labels' own decoding settings\n"
     "scored \\emph{worse} ($0.757$).",
     "That continuation is \\textbf{not one of the eight samples the\n"
     "label aggregates}, and the asymmetry this leaves is measured rather than waved away: a 4-sample\n"
     "average at the labels' own decoding settings scored \\emph{worse} ($0.757$), as the\n"
     "\\emph{Supporting detail} section sets out.",
     "\\textbf{Why the feature comes from a ninth sample (\\S\\ref{sec:setup}).} The eight samples the\n"
     "label aggregates were drawn at $T{=}0.6$ and only their accuracy counts were retained, so the\n"
     "features come from a ninth, separately generated greedy pass under the same prompt. That leaves a\n"
     "deterministic feature against a label averaging eight stochastic solutions.\n"),
]

APPX_ANCHOR = ("\\paragraph{The first row's own shuffle null, and a test we first got wrong.}")


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    before_nums = set(NUM.findall(t))
    n0 = len(t)

    moved = []
    for i, (old, keep, appx) in enumerate(MOVES, 1):
        if t.count(old) != 1:
            raise SystemExit("항목 %d: 일치 %d 건\n  %r" % (i, t.count(old), old[:90]))
        t = t.replace(old, keep, 1)
        moved.append(appx)

    block = ("\\paragraph{Detail moved out of the body for the official style.} The page budget counts\n"
             "Abstract and \\S1--\\S7 only; these passages were compressed there and are kept here in full.\n\n"
             + "\n".join(moved) + "\n")
    if t.count(APPX_ANCHOR) != 1:
        raise SystemExit("부록 앵커 일치 %d 건" % t.count(APPX_ANCHOR))
    t = t.replace(APPX_ANCHOR, block + "\n" + APPX_ANCHOR, 1)

    after_nums = set(NUM.findall(t))
    lost = before_nums - after_nums
    if lost:
        raise SystemExit("숫자가 사라졌다 — 옮기는 것이지 지우는 게 아니다: %s" % sorted(lost))

    TEX.write_text(t, encoding="utf-8")
    print("OK   %d블록 이동 · 본문 전체 %d -> %d 자" % (len(MOVES), n0, len(t)))
    print("     숫자 집합 보존 확인 (%d개, 손실 0)" % len(before_nums))
    return 0


if __name__ == "__main__":
    sys.exit(main())
