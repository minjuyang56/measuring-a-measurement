r"""최종 수정 2·3·4.

2) 배제 표현 통일 — 세 곳을 초록·결론과 같은 강도로.
3) "by construction" -> 관찰 서술 (§2 · Limitations). Supporting detail 의 "narrower ...
   by construction" 은 수학적으로 맞으니 **건드리지 않는다**(지시대로).
4) 창 2048 의 이력 — 커밋 순서로 확인한 결과 **사전등록 주창은 512** 였고 2048 은 민감도였다.
   512 가 미입증(모델평균 0.619)으로 나온 뒤 2048 이 간판이 됐으므로 '탐색적 선택' 으로 밝힌다.
   현재 문장은 그 순서를 **거꾸로** 적고 있어 사실 오류다.

전부 유일 일치 검사.
"""
from __future__ import annotations

import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"

PAIRS: list[tuple[str, str]] = [
    # ---- 2) 배제 표현 세 곳 ----
    ("\\item \\textbf{The classifier and the label rule are excluded as causes.} Of five ways the label",
     "\\item \\textbf{Changing the classifier does not close the gap, and our decision thresholds "
     "match the organisers'.} Of five ways the label"),
    ("\\paragraph{It is neither the classifier nor the label rule.} Five classifiers on identical rows,",
     "\\paragraph{Changing the classifier does not close the gap, and the thresholds match theirs.}\n"
     "Five classifiers on identical rows,"),
    ("What we do exclude, by direct\nmeasurement, is the classifier and the decision rule.",
     "What direct measurement does\nsupport is narrower: changing the classifier does not close the "
     "gap, and our decision thresholds\nmatch the organisers' on all 82 public rows."),
    # ---- 3) by construction -> 관찰 ----
    ("so a model$\\times$problem interaction\nis absent by construction.",
     "so a model$\\times$problem interaction\nis not observable in the public data."),
    ("The model$\\times$problem component is\nunmeasurable on the public training set by construction, "
     "since all 11 problems appearing for more\nthan one model carry identical labels.",
     "The model$\\times$problem component is\nnot observable in the public training data: all 11 "
     "problems that appear under two or more models\ncarry the same label."),
    # ---- 4) 창 2048 은 탐색적 선택 ----
    ("$W{=}2048$ is reported here; 256 and 512 were pre-registered sensitivities. The\n"
     "window is a leakage control, not a tuned hyper-parameter:",
     "\\textbf{$W{=}512$ was the pre-registered primary window and 256 and 2048 its sensitivities;\n"
     "$W{=}512$ did not clear its null (model mean $0.619$, Table~\\ref{tab:negatives}), so the\n"
     "$W{=}2048$ reported here is an exploratory choice made after seeing all three windows.}\n"
     "The window is still a leakage control rather than a tuned hyper-parameter:"),
]


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    n0 = len(t)
    for i, (old, new) in enumerate(PAIRS, 1):
        c = t.count(old)
        if c != 1:
            raise SystemExit("항목 %d: 일치 %d 건\n  %r" % (i, c, old[:90]))
        t = t.replace(old, new, 1)
    #  지시대로 Supporting detail 의 수학적 'by construction' 은 남아 있어야 한다
    if "narrower} than the per-model bands by construction" not in t and \
       "narrower\\emph" not in t and "by construction, since averaging three" not in t:
        raise SystemExit("Supporting detail 의 'by construction' 이 사라졌다 — 그건 남겨야 한다")
    TEX.write_text(t, encoding="utf-8")
    print("OK   치환 %d/%d · 본문 %d -> %d 자 (%+d)" % (len(PAIRS), len(PAIRS), n0, len(t), len(t) - n0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
