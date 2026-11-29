r"""6쪽 복귀 — 초록 낱말 19개 + §4(c) 재현 수치를 부록으로. 숫자는 하나도 빼지 않는다.

지시 ②(탐색적 창 공개)가 초록 218단어·7쪽을 만들었다. 공개 문구는 **그대로 두고**
낱말과 상세만 덜어 6쪽·200단어로 되돌린다.
게이트: 파일 전체의 소수 숫자 집합 불변.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"
NUM = re.compile(r"\d\.\d{3,4}")

#  (뺄 것, 본문에 남길 것, 부록으로 옮길 것)
MOVES: list[tuple[str, str, str]] = [
    # 초록 — 낱말만 (−19단어)
    ("We tried to predict, from a model's internal states, whether a correct answer to an olympiad\n"
     "problem survives answer-preserving edits, pre-registering over twenty hypotheses, each run once.",
     "We tried to predict from internal states whether a correct answer to an olympiad problem\n"
     "survives answer-preserving edits, over twenty pre-registered hypotheses run once each.", ""),
    ("at a window we picked after seeing\nthree (the pre-registered one gives $0.619$ and clears "
     "nothing). Theirs sit inside their\nshuffle nulls and ours is above its own ($p = 0.001$, "
     "uncorrected for that pick), though only\none of three models clears alone.",
     "at a window picked after seeing three\n(the pre-registered one gives $0.619$ and clears "
     "nothing). Theirs sit inside their shuffle nulls;\nours is above its own ($p = 0.001$, "
     "uncorrected for that pick), and only one of three models\nclears alone.", ""),
    ("On their 33 problems nothing we pre-registered clears its own shuffle null,\n"
     "length included, and the constant ``all robust'' predictor beats most of ours;\n"
     "the one rule that clears is exploratory and needs an unaffordable budget.",
     "On their 33 problems nothing we pre-registered clears its own shuffle null,\n"
     "length included; the constant ``all robust'' predictor beats most of ours, and the one rule\n"
     "that clears is exploratory and needs an unaffordable budget.", ""),
    ("Changing among five classifiers does not close the gap, and our decision thresholds reproduce\n"
     "the organisers' on all 82 public rows. The one difference we can\n"
     "measure is \\textbf{label resolution}: 8 samples per problem against roughly 100; re-runs at "
     "identical settings agree on $16/17$ problems at 8 samples but $14/19$ at 4, and two thirds "
     "when a setting changed.",
     "Changing among five classifiers does not close the gap; our thresholds reproduce the\n"
     "organisers' on all 82 public rows. The one difference we can measure is \\textbf{label\n"
     "resolution}: 8 samples per problem against roughly 100; re-runs agree on $16/17$ problems at\n"
     "8 samples but $14/19$ at 4, and two thirds when a setting changed.", ""),
    ("At this scale a $20\\sigma$ signal planted in one feature dimension and recovered through our "
     "PCA pipeline reaches only $0.53 \\pm 0.09$. Report the\n"
     "resolution and re-run agreement of self-generated labels beside any probe score.",
     "At this scale a $20\\sigma$ signal planted in one feature dimension reaches only\n"
     "$0.53 \\pm 0.09$ through our PCA pipeline. Report resolution and re-run agreement beside any\n"
     "self-generated-label probe score.", ""),
    # §4(c) 재현 수치 → 부록
    ("A pre-registered single-feature replication on four self-labelled arms it had never seen left all\n"
     "four inside their nulls ($0.721$, $0.562$, $0.337$, $0.526$ against $0.740$, $0.686$, $0.756$,\n"
     "$0.618$), the motivating model at $0.337$ --- the \\emph{original} direction. The flip is an\n"
     "artefact of reading a fit as a feature.",
     "A pre-registered single-feature replication on four self-labelled arms it had never seen left\n"
     "all four inside their nulls, the motivating model back in the \\emph{original} direction\n"
     "(\\emph{Supporting detail}). The flip is an artefact of reading a fit as a feature.",
     "\\textbf{The single-feature replication (\\S\\ref{sec:checkpoints}c).} On four self-labelled arms\n"
     "the entropy feature scored $0.721$, $0.562$, $0.337$ and $0.526$ against nulls of $0.740$,\n"
     "$0.686$, $0.756$ and $0.618$ --- all inside --- with the motivating model at $0.337$, i.e.\\ the\n"
     "direction the three-feature fit had appeared to reverse.\n"),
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
