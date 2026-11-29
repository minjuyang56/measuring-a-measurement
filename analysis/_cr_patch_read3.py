r"""가독성 지시문 (3-1)(3-2)(4)(6.2) — 용어 박스 · Claims 목록 · 절 첫 문장 · 표 2 캡션.

측정값은 하나도 바꾸지 않는다. 바꾸는 것은 문장과 배치, 그리고 **과장된 주장 하나**다.

**과장 주장 정정 (지시문 규칙 3 '약하게 하는 건 괜찮다' 범위)**
  §5 제목과 Claim (4) 가 "nothing beats a constant predictor" 인데, §5 본문 자체가
  "22행 중 14행이 상수 아래, 1행 동일, **7행이 위**" 라고 적는다. 즉 그 문장은 틀렸다
  (표 2 의 P5 는 정확도 0.626 > 상수 0.606). 정확한 형태는
  **"사전등록한 것 중 자기 셔플 널을 넘는 게 없다"** + "상수가 22행 중 14행 위" 다.
  초록에서 이미 같은 수정을 했으므로 본문·Claims·제목을 같은 문구로 맞춘다.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "reports" / "aimo_interp_report.tex"
BS = chr(92)

TERMS = r"""
\paragraph{Terms used throughout.} A \emph{case} is one (model, problem) pair; a
\emph{problem-level} label is the majority over that problem's cases. \texttt{max\_drop} is the
largest fall in sampled accuracy from the original problem to any answer-preserving variant of it:
$\le 0.10$ is \emph{robust}, $\ge 0.25$ is \emph{spurious}, and cases in between are withheld.
$k$ is the number of samples per problem used to estimate that accuracy. A \emph{shuffle null} is
the range of scores obtained by re-running the whole pipeline 1000 times on randomly permuted
labels; a method \emph{clears} it by scoring above the 95th percentile. The \emph{constant
predictor} answers ``robust'' everywhere.
"""

CLAIMS_OLD = r"""\paragraph{Claims.} (1) \textbf{A probe score obtained on self-generated labels need not
transfer to the organisers' labels}: the same features and path score $0.850$ on ours and
$0.573$--$0.610$ on theirs (\S\ref{sec:resolution}). (2) \textbf{Resolution is the leading candidate
explanation and two competitors are excluded} --- not the classifier, not the label rule
(\S\ref{sec:resolution}); our $k{=}8$ labels resolve \texttt{max\_drop} to $0.125$, theirs to
$0.01$. We do not claim resolution is the sole cause: four other differences are confounded with it
and we say so in Limitations. (3) \textbf{Three cheap
checkpoints are what kept the programme honest} (\S\ref{sec:checkpoints}). (4) \textbf{At $n{=}33$
nothing beats a constant predictor on accuracy, length included} (\S\ref{sec:power}); the one
exception needs a token budget the evaluation does not grant (\S\ref{sec:acting})."""

CLAIMS_NEW = r"""\paragraph{Claims.}
\begin{enumerate}\itemsep0pt\parskip0pt\topsep2pt
\item \textbf{A probe score on self-generated labels need not transfer.} The same features and the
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
rule that does clear needs a token budget the evaluation does not grant (\S\ref{sec:acting}).
\end{enumerate}"""

#  (4) 절 첫 문장 — 라벨 줄 바로 뒤에 넣는다. 기존 첫 문장은 둘째 문장이 된다.
OPENERS = {
    "sec:setup": "Two label sets are compared throughout: the organisers' 33 public problems, "
                 "labelled at about 100 samples each, and 93 problems we labelled ourselves at "
                 "$k{=}8$.",
    "sec:resolution": "The same probe that scores $0.850$ on our labels scores $0.573$--$0.610$ "
                      "on the organisers', inside chance.",
    "sec:checkpoints": "Three one-script checks, none of them needing a GPU, each overturned "
                       "something we had already concluded.",
    "sec:power": "On the organisers' 33 problems most of what we tried is no better than always "
                 "predicting ``robust'', and nothing we pre-registered clears its own shuffle null.",
    "sec:acting": "Running the judged model on perturbed problems follows the label definition "
                  "directly, but the time limit makes the model wrong before it can be fragile.",
    "sec:conclusion": "Self-generated labels made a probe look far better than it was.",
}

EDITS = [
    #  §5 제목 — 과장 정정
    ("section{At " + BS + "texorpdfstring{$n{=}33$}{n=33}, nothing beats a constant predictor}",
     "section{At " + BS + "texorpdfstring{$n{=}33$}{n=33}, nothing we pre-registered clears its null}"),
    #  (6.2) 표 2 캡션에서 'clears own null' 정의가 두 번 나온다 -> 한 번만
    ("baselines. Accuracy is the decision rule's accuracy with thresholds fixed inside training folds\n"
     "only; ``clears'' is accuracy above that method's own 1000-permutation shuffle-null 95\\% upper bound.\n",
     "baselines. Accuracy is the decision rule's accuracy with thresholds fixed inside training folds\n"
     "only.\n"),
]


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    done, skip = [], []

    #  (3-1) 용어 박스 — Claims 바로 앞
    if "Terms used throughout" in t:
        skip.append("3-1 용어 박스 (이미 있음)")
    else:
        anchor = BS + "paragraph{Claims.}"
        if anchor not in t:
            raise SystemExit("Claims 문단을 못 찾았다")
        t = t.replace(anchor, TERMS.strip() + "\n\n" + anchor, 1)
        done.append("3-1 용어 박스 추가 (case/problem · max_drop · k · shuffle null · constant)")

    #  (3-2) Claims 를 번호 목록으로
    if CLAIMS_OLD in t:
        t = t.replace(CLAIMS_OLD, CLAIMS_NEW, 1)
        done.append("3-2 Claims 4개 번호 목록화 + (2) 강도 하향 + (4) 사실 정정")
    elif "nothing we pre-registered clears its own shuffle null}, problem length" in t:
        skip.append("3-2 (이미 적용)")
    else:
        raise SystemExit("Claims 원문을 못 찾았다 — 본문이 바뀐 것 같다")

    #  (4) 절 첫 문장
    for lab, sent in OPENERS.items():
        key = BS + "label{" + lab + "}"
        if key not in t:
            raise SystemExit("라벨을 못 찾았다: " + lab)
        if sent[:40] in t:
            skip.append("4 " + lab + " (이미 적용)")
            continue
        t = t.replace(key, key + "\n" + sent, 1)
        done.append("4 " + lab + " 첫 문장")

    #  나머지
    for old, new in EDITS:
        if old in t:
            t = t.replace(old, new, 1)
            done.append(old.splitlines()[0][:52])
        elif new.splitlines()[0] in t:
            skip.append(new.splitlines()[0][:52] + " (이미 적용)")
        else:
            raise SystemExit("못 찾은 구문: %r" % old[:70])

    TEX.write_text(t, encoding="utf-8")
    for d in done:
        print("OK   " + d)
    for s in skip:
        print("skip " + s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
