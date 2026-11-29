r"""초록 214 -> 200단어 이내. 낱말만 줄이고 수치·주장은 하나도 빼지 않는다."""
from __future__ import annotations

import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"

PAIRS: list[tuple[str, str]] = [
    ("pre-registering over twenty hypotheses and running\neach once.",
     "pre-registering over twenty hypotheses, each run once."),
    ("the one rule that clears is exploratory and needs a budget the final set cannot buy.",
     "the one rule that clears is exploratory and needs an unaffordable budget."),
    ("The one difference we can\nmeasure is \\textbf{label resolution}: our labels average 8 samples "
     "per problem against roughly\n100 for theirs, and re-runs at identical settings agree on "
     "$16/17$ problems at 8 samples but\n$14/19$ at 4, and on two thirds when a setting changed.",
     "The one difference we can\nmeasure is \\textbf{label resolution}: 8 samples per problem against "
     "roughly 100, and re-runs at\nidentical settings agree on $16/17$ problems at 8 samples but "
     "$14/19$ at 4, and on two thirds\nwhen a setting changed."),
    ("though only one of three models\nclears alone.", "though only one of three models clears alone."),
]


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    for i, (old, new) in enumerate(PAIRS, 1):
        if t.count(old) != 1:
            raise SystemExit("항목 %d: 일치 %d 건\n  %r" % (i, t.count(old), old[:80]))
        t = t.replace(old, new, 1)
    TEX.write_text(t, encoding="utf-8")
    a = t.split("begin{abstract}")[1].split("end{abstract}")[0]
    print("OK   초록 낱말 %d개" % len(a.split()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
