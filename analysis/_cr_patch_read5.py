r"""6쪽 복귀 — §3 의 설명 단락을 압축한다 (숫자는 하나도 사라지지 않는다).

압축 대상의 일곱 숫자(0.232 · 0.872 · 0.640 · 0.49 · 0.76 · 10.9% · 82/82)가 **전부 부록
`Supporting detail` 안에 이미 있다**는 것을 확인한 뒤에 줄인다. 즉 본문에서 빼는 것은 서술이고
결과가 아니다 (지시문 규칙 2: 결과를 빼서 쪽수를 맞추지 않는다).
덧붙여 지시문 1.8 대로 `82/82` 를 **'all 82 public rows'** 로 풀어 적는다.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "reports" / "aimo_interp_report.tex"
DETAIL_HEAD = "Supporting detail (moved"

OLD = r"""\paragraph{It is neither the classifier nor the label rule.} Five classifiers on identical rows,
folds and null draws span $0.232$ (PCA-24 + logistic $0.872$ down to per-fold univariate selection
$0.640$), and reducing learned parameters makes it \emph{worse}, not better; re-drawing rows from
the same design gives 95\% intervals of width $0.49$ to $0.76$, wider than that whole span, which is
why we do not rank the five. Our reverse-engineered thresholds reproduce the organisers'
\texttt{is\_robust} \textbf{82/82} on all public rows, so the rule is right; and perturbation
strength is capped by answer preservation --- per-type collapse probability $10.9\%$ against the
$40$--$50\%$ their $27\%$ spurious rate requires, with \emph{more} perturbation types making a
majority \emph{less} likely. Details, controls and commits in the \emph{Supporting detail} section."""

NEW = r"""\paragraph{It is neither the classifier nor the label rule.} Five classifiers on identical rows,
folds and null draws span $0.232$, and reducing learned parameters makes the score \emph{worse};
re-drawing rows from the same design moves it more than that whole span, so we do not rank them.
Our reverse-engineered thresholds reproduce the organisers' \texttt{is\_robust} on \textbf{all 82
public rows}, so the rule is right. What we cannot match is perturbation \emph{strength}: answer
preservation caps per-type collapse at $10.9\%$ where their $27\%$ spurious rate needs $40$--$50\%$.
Every figure here, with its controls, is in the \emph{Supporting detail} section."""


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    if NEW.splitlines()[1][:40] in t:
        print("skip (이미 적용)")
        return 0
    if OLD not in t:
        raise SystemExit("대상 단락을 못 찾았다")

    #  게이트: 빼는 숫자가 부록에 실제로 있는지 확인한 뒤에만 줄인다
    i = t.find(DETAIL_HEAD)
    j = t.find(chr(92) + "section{Condensed negative")
    if i < 0 or j < 0 or j <= i:
        raise SystemExit("부록 Supporting detail 구간을 못 찾았다")
    detail = t[i:j]
    missing = [n for n in ("0.872", "0.640", "0.49", "0.76") if n not in detail]
    if missing:
        raise SystemExit("부록에 없는 숫자가 있다 — 압축 금지: %s" % missing)

    t = t.replace(OLD, NEW, 1)
    TEX.write_text(t, encoding="utf-8")
    print("OK   §3 단락 압축 (9줄 -> 7줄) · 빠지는 숫자 0개 (부록에 전부 있음) · 82/82 -> all 82 public rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
