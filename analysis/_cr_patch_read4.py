r"""가독성 지시문 — 6쪽으로 되돌린다 (결과를 빼지 않는다).

용어 박스(9줄)와 Claims 목록을 넣자 쪽수 계산 구역이 6 -> 7쪽이 됐다. 지시문은 용어 박스를
**3~4줄**로 요구했으므로 내가 길게 쓴 것이 원인이다. 둘을 압축한다. 숫자·정의는 하나도 빼지 않고
문장만 줄인다.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "reports" / "aimo_interp_report.tex"

TERMS_OLD = r"""\paragraph{Terms used throughout.} A \emph{case} is one (model, problem) pair; a
\emph{problem-level} label is the majority over that problem's cases. \texttt{max\_drop} is the
largest fall in sampled accuracy from the original problem to any answer-preserving variant of it:
$\le 0.10$ is \emph{robust}, $\ge 0.25$ is \emph{spurious}, and cases in between are withheld.
$k$ is the number of samples per problem used to estimate that accuracy. A \emph{shuffle null} is
the range of scores obtained by re-running the whole pipeline 1000 times on randomly permuted
labels; a method \emph{clears} it by scoring above the 95th percentile. The \emph{constant
predictor} answers ``robust'' everywhere."""

TERMS_NEW = r"""\paragraph{Terms.} A \emph{case} is one (model, problem) pair and a \emph{problem-level} label is
the majority over its cases. \texttt{max\_drop} is the largest fall in sampled accuracy from a
problem to any answer-preserving variant of it: $\le 0.10$ is \emph{robust}, $\ge 0.25$
\emph{spurious}, between them withheld. $k$ is samples per problem. A \emph{shuffle null} re-runs
the whole pipeline on 1000 permuted label vectors; a method \emph{clears} it by scoring above the
95th percentile. The \emph{constant predictor} answers ``robust'' everywhere."""

CLAIMS_OLD = r"""\item \textbf{A probe score on self-generated labels need not transfer.} The same features and the
same path score $0.850$ on our labels and $0.573$--$0.610$ on the organisers'
(\S\ref{sec:resolution}).
\item \textbf{The classifier and the label rule are excluded as causes.} Of the five ways the two
label sets differ, resolution is \emph{the one we can measure}: our $k{=}8$ labels resolve
\texttt{max\_drop} to $0.125$, theirs to $0.01$. The other four stay confounded with it, and
Limitations says so (\S\ref{sec:resolution}).
\item \textbf{Three cheap checks reversed conclusions we had already written down}
(\S\ref{sec:checkpoints}).
\item \textbf{At $n{=}33$ nothing we pre-registered clears its own shuffle null}, problem length
included, and the constant predictor is above 14 of our 22 method rows (\S\ref{sec:power}). The one
rule that does clear needs a token budget the evaluation does not grant (\S\ref{sec:acting})."""

CLAIMS_NEW = r"""\item \textbf{A probe score on self-generated labels need not transfer}: $0.850$ on ours,
$0.573$--$0.610$ on the organisers' with the same features and path (\S\ref{sec:resolution}).
\item \textbf{The classifier and the label rule are excluded as causes.} Of five ways the label
sets differ, resolution is \emph{the one we can measure} ($k{=}8$ resolves \texttt{max\_drop} to
$0.125$, theirs to $0.01$); the other four stay confounded, as Limitations says.
\item \textbf{Three cheap checks reversed conclusions we had already written}
(\S\ref{sec:checkpoints}).
\item \textbf{At $n{=}33$ nothing we pre-registered clears its own shuffle null}, length included,
and the constant predictor is above 14 of 22 method rows; the one rule that does clear needs a
token budget the evaluation does not grant (\S\ref{sec:power}, \S\ref{sec:acting})."""


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    hits = 0
    for old, new, tag in ((TERMS_OLD, TERMS_NEW, "용어 박스 9줄 -> 6줄"),
                          (CLAIMS_OLD, CLAIMS_NEW, "Claims 4항 압축")):
        if old in t:
            t = t.replace(old, new, 1)
            print("OK   " + tag)
            hits += 1
        elif new.splitlines()[0] in t:
            print("skip " + tag + " (이미 적용)")
        else:
            raise SystemExit("못 찾은 블록: " + tag)
    if hits:
        TEX.write_text(t, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
