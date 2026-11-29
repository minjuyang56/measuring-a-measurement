r"""지시 ⑤ — 남은 단정 표현을 전수 검색해 **보고만** 한다 (고치지 않는다).

찾는 말: cause / is right / excluded / rules out (+ 같은 계열 몇 개).
쪽수 계산 구역(초록~§7)과 쪽수 제외 구역(Limitations 이후)을 갈라서 보여 준다 — 본문의 단정이
더 무겁다. 각 적중마다 그 줄과 구역을 찍어 사람이 판단할 수 있게 한다.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"
BS = chr(92)

TERMS = ["cause", "is right", "excluded", "rules out", "ruled out", "proves", "shows that",
         "because of", "is due to", "demonstrates"]


def main() -> int:
    src = TEX.read_text(encoding="utf-8")
    lines = src.split("\n")
    cut = next((i for i, l in enumerate(lines) if l.startswith(BS + "section*{Limitations}")), len(lines))

    hits = []
    for i, line in enumerate(lines):
        if line.lstrip().startswith("%"):
            continue                      # 주석은 조판되지 않는다
        for term in TERMS:
            for m in re.finditer(re.escape(term), line, re.I):
                hits.append((i + 1, "본문" if i < cut else "부록", term,
                             line[max(0, m.start() - 54):m.end() + 54].strip()))

    body = [h for h in hits if h[1] == "본문"]
    print("단정 표현 검색 — 본문(쪽수 계산 구역) %d건 · 부록 %d건\n" % (len(body), len(hits) - len(body)))
    for ln, zone, term, ctx in hits:
        print("  %s %4d  [%s]  ...%s..." % (zone, ln, term, ctx))
    print("\n이 스크립트는 **보고만** 한다 — 판단은 사람이 한다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
