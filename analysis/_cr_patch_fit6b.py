r"""6쪽 복귀 2차 — §5 셋째 읽기의 상세를 부록으로, 초록 −4단어. 숫자는 그대로.

게이트: 파일 전체의 소수 숫자 집합 불변.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"
NUM = re.compile(r"\d\.\d{3,4}")

MOVES: list[tuple[str, str, str]] = [
    # §5 셋째 읽기 — 결론만 본문에 남기고 수치는 부록으로
    ("\\emph{Third, the inner cross-validation keeps saying the same thing}\\linelabel{ln:power}: "
     "it picked the strongest\n"
     "regularisation in the grid in 29 of 33 folds for one model and 22 of 33 for another, and "
     "switching\n"
     "from our labels to the organisers' did not change that, which locates the symptom in the\n"
     "dimension-to-row ratio rather than in label noise. Appendix~\\ref{app:power} makes it concrete: "
     "a $20\\sigma$ signal planted in one feature dimension\n"
     "and pushed through the real evaluation path is recovered at $0.696$ for $d{=}400$ but only\n"
     "$0.53 \\pm 0.09$ at $d{=}3584$--$4096$, the dimensionality our features actually have. "
     "A probe scoring $0.573$ here is inside the range where a\n"
     "planted $20\\sigma$ signal would also have scored.",
     "\\emph{Third, the inner cross-validation keeps saying the same thing}\\linelabel{ln:power}: it "
     "picks the strongest\n"
     "regularisation in the grid in most folds whichever label set is used, which locates the symptom\n"
     "in the dimension-to-row ratio rather than in label noise. A probe scoring $0.573$ here is\n"
     "inside the range where a planted $20\\sigma$ signal would also have scored "
     "(Appendix~\\ref{app:power}, \\emph{Supporting detail}).",
     "\\textbf{What the inner CV picked, and the planted-signal range (\\S\\ref{sec:power}).} The "
     "strongest\n"
     "regularisation in the grid was selected in 29 of 33 folds for one model and 22 of 33 for\n"
     "another, and switching from our labels to the organisers' did not change that. A $20\\sigma$\n"
     "signal planted in one feature dimension and pushed through the real evaluation path is\n"
     "recovered at $0.696$ for $d{=}400$ but only $0.53 \\pm 0.09$ at $d{=}3584$--$4096$, the\n"
     "dimensionality our features actually have.\n"),
    # 초록 −4단어
    ("We tried to predict from internal states whether a correct answer to an olympiad problem\n"
     "survives answer-preserving edits, over twenty pre-registered hypotheses run once each.",
     "We tried to predict from internal states whether a correct answer to an olympiad problem\n"
     "survives answer-preserving edits, over twenty pre-registered hypotheses, one run each.", ""),
    ("A mid-generation probe reaches AUC $0.850$ on 93 labels we generated and\n"
     "$0.573$--$0.610$ on theirs, same features and protocol,",
     "A mid-generation probe reaches AUC $0.850$ on 93 labels we generated and\n"
     "$0.573$--$0.610$ on theirs, same features and path,", ""),
    ("and the one rule\nthat clears is exploratory and needs an unaffordable budget.",
     "and the one rule that clears is\nexploratory and needs an unaffordable budget.", ""),
]

APPX_ANCHOR = "\\paragraph{The first row's own shuffle null, and a test we first got wrong.}"


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    before = set(NUM.findall(t))
    moved = []
    for i, (old, keep, appx) in enumerate(MOVES, 1):
        if t.count(old) != 1:
            raise SystemExit("항목 %d: 일치 %d 건\n  %r" % (i, t.count(old), old[:90]))
        t = t.replace(old, keep, 1)
        if appx:
            moved.append(appx)
    if moved:
        if t.count(APPX_ANCHOR) != 1:
            raise SystemExit("부록 앵커 일치 %d 건" % t.count(APPX_ANCHOR))
        t = t.replace(APPX_ANCHOR, "\n".join(moved) + "\n\n" + APPX_ANCHOR, 1)
    lost = before - set(NUM.findall(t))
    if lost:
        raise SystemExit("숫자가 사라졌다: %s" % sorted(lost))
    TEX.write_text(t, encoding="utf-8")
    print("OK   %d항목(이동 %d) · 숫자 집합 보존 (%d개, 손실 0)" % (len(MOVES), len(moved), len(before)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
