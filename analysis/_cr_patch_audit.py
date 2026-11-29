r"""최종 감사 A·B·C 반영.

A1 모델평균의 올바른 널 — 표 1 캡션 · Supporting detail · 초록 · 7절.
A2 논문 설명을 코드에 맞춤 — "re-runs the whole pipeline" 는 과장이다(폴드와 표준화·PCA 는
   한 번 적합해 재사용하고, 다시 도는 것은 분류기와 층·C 선택이다).
B3 withheld band 를 그림 1 캡션과 일치 · "implies on the order of 100" -> "is consistent with about 100".
C4 "neither the classifier nor the label rule" 강도 하향 (초록 · 3절 · 결론).
C5 20sigma 문장에 범위 한정 (초록 · 5절).
C6 결론 마지막 문장 "upper bound ... until it survives" -> "provisional ... validated".

전부 유일 일치 검사. 하나라도 못 찾으면 SystemExit.
"""
from __future__ import annotations

import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"

PAIRS: list[tuple[str, str]] = [
    # ---------------- A2  논문 설명을 코드에 맞춘다 ----------------
    ("A \\emph{shuffle null} re-runs\nthe whole pipeline on 1000 permuted label vectors; a method "
     "\\emph{clears} it by scoring above the\n95th percentile.",
     "A \\emph{shuffle null} re-fits the\nclassifier, and re-selects its layer and $C$, on 1000 "
     "permuted label vectors; the fold split and the\nlabel-free standardisation and PCA are fitted "
     "once and held fixed. A method \\emph{clears} the null by\nscoring above the 95th percentile."),
    ("null procedure (problem-level label shuffling, 1000 permutations,\nthe full pipeline re-run "
     "inside each)",
     "null procedure (problem-level label shuffling, 1000 permutations, with\nthe classifier and its "
     "layer and $C$ re-selected inside each)"),
    # ---------------- A1  표 1 캡션 ----------------
    ("\\textbf{Significance is weak on both sides at this $n$}: the first row clears its own null by\n"
     "$0.02$ and fails the length-residual companion. Baselines",
     "\\textbf{Row 1 clears its own null; rows 2--3 do not clear theirs.} For row 1 the model mean\n"
     "$0.850$ is above the 95th percentile of the per-draw mean of the three model AUCs ($0.648$,\n"
     "one-sided $p = 0.001$), as is its length residual ($0.785$ against $0.632$); taken one model at\n"
     "a time, only Skywork clears alone. Baselines"),
    # ---------------- A1  Supporting detail 문단 교체 ----------------
    ("\\paragraph{The first row's own shuffle null.} Table~\\ref{tab:resolution} compares a probe that\n"
     "scores $0.850$ on our labels with $0.573$--$0.610$ on the organisers'. Computing the first row's\n"
     "null the same way (1000 permutations, layer fixed at $L/2$, $C$ re-selected under every permuted\n"
     "label vector) gives per-model upper bounds $0.84$ (Skywork), $0.75$ (Olmo) and $0.92$ (DeepSeek).\n"
     "So the model mean $0.850$ exceeds the average of those bounds, $0.83$, by $0.02$; only Skywork\n"
     "clears alone ($0.990$ against $0.84$), while Olmo ($0.686$ against $0.75$) and DeepSeek ($0.874$\n"
     "against $0.92$) do not; and the row's length-residual mean, $0.785$, does \\emph{not} clear its own\n"
     "$0.81$. DeepSeek's band is wide because only 3 of its 32 problems are spurious. The contrast in\n"
     "Table~\\ref{tab:resolution} is therefore in the point estimates, and the significance of \\emph{both}\n"
     "sides is limited by $n$ --- which is the same conclusion \\S\\ref{sec:power} reaches from the other\n"
     "direction.",
     "\\paragraph{The first row's own shuffle null, and a test we first got wrong.}\n"
     "Table~\\ref{tab:resolution} compares a probe scoring $0.850$ on our labels with $0.573$--$0.610$\n"
     "on the organisers'. Computing the first row's null the same way --- 1000 permutations, layer fixed\n"
     "at $L/2$, $C$ re-selected under every permuted label vector, the problem-level fold split and the\n"
     "label-free standardisation and PCA fitted once and reused --- gives per-model 95\\% upper bounds\n"
     "$0.84$ (Skywork), $0.75$ (Olmo) and $0.92$ (DeepSeek). Only Skywork clears alone ($0.990$ against\n"
     "$0.84$); Olmo ($0.686$ against $0.75$) and DeepSeek ($0.874$ against $0.92$) do not, and\n"
     "DeepSeek's band is wide because only 3 of its 32 problems are spurious.\n"
     "\\textbf{An earlier version of this paragraph compared the model mean to the average of those\n"
     "three bounds ($0.83$) and called the margin $0.02$. That is not a test} --- the mean of three\n"
     "upper bounds is not an upper bound on the mean. Averaging the three model AUCs \\emph{within each\n"
     "permutation} instead gives the null of the quantity actually reported: its 95th percentile is\n"
     "$0.648$, so the observed $0.850$ is above it at one-sided $p = 0.001$, and the length-residual\n"
     "mean $0.785$ is above its own $0.632$ at $p = 0.002$ --- where the earlier comparison had made\n"
     "that companion look like a failure. Re-pairing permutations across models at random (10{,}000\n"
     "draws) moves the line to $0.656$, so nothing here depends on how draws are paired.\n"
     "Two properties of the design are worth stating because they cut in opposite directions. The\n"
     "null is \\emph{narrower} than the per-model bands by construction, since averaging three\n"
     "independent draws shrinks the variance. And the folds are stratified on the true labels and\n"
     "then held fixed, so a permuted label vector can leave an inner training split with one class:\n"
     "that happens in $524/1000$ draws for Skywork, $965/1000$ for DeepSeek and $0/1000$ for Olmo,\n"
     "which could deflate the null. We measured it rather than assume it: at the 97.5th percentile the\n"
     "degenerate draws sit at $0.83$ against $0.84$ for the clean ones (Skywork) and $0.92$ against\n"
     "$0.89$ (DeepSeek, on only 35 clean draws), i.e.\\ no deflation at the tail that decides the test.\n"
     "The cleanest reading is the one the table states: the single model whose null is untouched by\n"
     "this (Olmo, 10 spurious) does \\emph{not} clear it, so the row's significance rests on the\n"
     "aggregate, and $n$ still limits both sides --- the same conclusion \\S\\ref{sec:power} reaches\n"
     "from the other direction.\n"
     "\\cmt{HASHHERE}{\\texttt{cr\\_meanauc\\_null.txt}}"),
    # ---------------- A1  초록 ----------------
    ("same features and protocol; the latter are inside their\nshuffle nulls, and the former clears "
     "its own only narrowly.",
     "same features and protocol; the latter sit inside their\nshuffle nulls and the former is above "
     "its own ($p = 0.001$), though only one of three models\nclears alone."),
    # ---------------- A1  7절 ----------------
    ("The same probe looks strong on labels we generated and at chance on the organisers',\n"
     "though at this $n$ neither score is firmly significant (\\S\\ref{sec:power}).",
     "The same probe clears its own shuffle null on labels we generated and sits inside the null on\n"
     "the organisers', though at this $n$ one model of three carries that first result "
     "(\\S\\ref{sec:power})."),
    # ---------------- B3  withheld band ----------------
    ("the\ngap between them is withheld rather than labelled --- the same convention the organisers "
     "use, which\nis why both label sets have an empty band in Figure~\\ref{fig:maxdrop}.",
     "the\ngap between them is withheld rather than labelled --- the same convention the organisers "
     "use. Their\nstatistic still has 11 cases in that gap and only the labels are withheld; ours has "
     "none, because we\ndrop the band when building labels (Figure~\\ref{fig:maxdrop})."),
    ("which implies on the order of 100 samples per\ncondition.",
     "which is consistent with about 100 samples per\ncondition."),
    # ---------------- C4  분류기·라벨규칙 강도 하향 ----------------
    ("The gap is not the classifier (five variants; \\emph{fewer} learned parameters score worse) nor the\n"
     "labelling rule (ours reproduces theirs on all 82 public rows).",
     "Changing among five classifiers does not close the gap, and our decision thresholds reproduce\n"
     "the organisers' on all 82 public rows."),
    ("and it is neither the classifier (span $0.232$\nover five) nor the decision rule (ours reproduces "
     "theirs on all 82 public rows).",
     "and changing among five classifiers does not\nclose it (span $0.232$) while our decision "
     "thresholds reproduce the organisers' on all 82 public\nrows."),
    # ---------------- C6  결론 마지막 문장 ----------------
    ("and treat the score as an upper bound\nuntil it survives a label source you did not generate.",
     "and treat the score as provisional\nuntil it is validated against an independent label source."),
]

# C5 는 두 곳이고 긴 문장이라 따로 둔다
C5: list[tuple[str, str]] = [
    ("At this scale even a planted $20\\sigma$ signal reaches only $0.53 \\pm 0.09$.",
     "At this scale a $20\\sigma$ signal planted in a single feature dimension and recovered through "
     "our PCA pipeline reaches only $0.53 \\pm 0.09$."),
    ("the pipeline recovers $0.696$ from a\n$20\\sigma$ signal at $d{=}400$ and only $0.53 \\pm 0.09$ "
     "at $d{=}3584$--$4096$,",
     "the pipeline recovers $0.696$ from a\n$20\\sigma$ signal planted in a single feature dimension "
     "at $d{=}400$ and only $0.53 \\pm 0.09$ at\n$d{=}3584$--$4096$,"),
]


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    n0 = len(t)
    for i, (old, new) in enumerate(PAIRS + C5, 1):
        c = t.count(old)
        if c != 1:
            raise SystemExit("항목 %d: 일치 %d 건\n  %r" % (i, c, old[:90]))
        t = t.replace(old, new, 1)
    TEX.write_text(t, encoding="utf-8")
    print("OK   치환 %d/%d · 본문 %d -> %d 자 (%+d)"
          % (len(PAIRS) + len(C5), len(PAIRS) + len(C5), n0, len(t), len(t) - n0))
    print("남은 할 일: HASHHERE 를 이 변경의 커밋 해시로 바꾼다")
    return 0


if __name__ == "__main__":
    sys.exit(main())
