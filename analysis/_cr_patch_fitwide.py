r"""공식 양식(본문 폭 5.5in)에서 넘치는 **부록 표 셋**의 폭만 맞춘다.

쪽수 제외 구역이라 쪽수에는 영향이 없지만, 45pt(약 0.6in)짜리 하나는 여백을 눈에 보이게
침범한다. **내용을 줄이지 않고** `\resizebox{\linewidth}{!}{...}` 로 폭만 맞춘다 — 폴백
프리앰블(6.5in)에서는 1 보다 작은 배율이 걸리지 않아 모양이 그대로다.

대상(공식 양식 로그의 Overfull 세 곳): tab:negatives(45.2pt) · 사례 단위 표(1.6pt) ·
재현 표(7.7pt). 각 `tabular` 블록을 유일 일치로 찾아 감싼다.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"
BEG, END = "\\begin{tabular}", "\\end{tabular}"

#  각 표를 여는 줄의 유일한 지문
HEADS = [
    "\\begin{tabular}{llrlc}",      # tab:negatives
    "\\begin{tabular}{lrrrrr}",     # 사례 단위
    "\\begin{tabular}{@{}p{0.19\\textwidth}p{0.28\\textwidth}p{0.33\\textwidth}l@{}}",  # 재현
]


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    n0 = len(t)
    done = 0
    for head in HEADS:
        if t.count(head) != 1:
            raise SystemExit("표 머리 일치 %d 건: %r" % (t.count(head), head))
        i = t.index(head)
        j = t.index(END, i) + len(END)
        block = t[i:j]
        if "resizebox" in t[max(0, i - 40):i]:
            continue
        t = t[:i] + "\\resizebox{\\linewidth}{!}{%\n" + block + "}" + t[j:]
        done += 1
    #  표 개수가 변하지 않았는지 확인한다(감싸기는 tabular 수를 바꾸지 않는다)
    if t.count(BEG) != TEX.read_text(encoding="utf-8").count(BEG):
        raise SystemExit("tabular 개수가 변했다")
    TEX.write_text(t, encoding="utf-8")
    print("OK   %d개 표를 resizebox 로 감쌌다 · %d -> %d 자" % (done, n0, len(t)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
