r"""초록 202 -> 200단어. 낱말 둘만 ('all robust' 는 §2 용어 박스에 정의돼 있다)."""
from __future__ import annotations

import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"
OLD = "the constant ``all robust'' predictor beats most of ours,"
NEW = "the constant predictor beats most of ours,"


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    if t.count(OLD) != 1:
        raise SystemExit("일치 %d 건" % t.count(OLD))
    TEX.write_text(t.replace(OLD, NEW, 1), encoding="utf-8")
    print("OK   초록 -2단어")
    return 0


if __name__ == "__main__":
    sys.exit(main())
