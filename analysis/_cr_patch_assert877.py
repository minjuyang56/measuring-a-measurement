r"""부록 표의 마지막 단정 한 칸 (민주 승인). 숫자·쪽수는 건드리지 않는다.

본문의 '원인' 단정은 23e8b22 에서 전부 낮췄는데 부록 표 #CMP4 행의 판정 칸만
"classifier is not the cause" 로 남아 있었다. 그 실험이 보인 것은 '분류기를 네 번
바꿔도 폭이 0.232 뿐' 이고, 그건 '분류기가 원인이 아니다' 의 증거가 아니라
'분류기로는 설명되지 않는다' 까지다. 같은 계열의 마지막 단정이라 같이 낮춘다.
"""
from __future__ import annotations

import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"

PAIRS: list[tuple[str, str]] = [
    ("classifier is not the cause",
     "classifier not the limiting factor"),
]


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    for i, (old, new) in enumerate(PAIRS, 1):
        if t.count(old) != 1:
            raise SystemExit("항목 %d: 일치 %d 건\n  %r" % (i, t.count(old), old[:80]))
        t = t.replace(old, new, 1)
    TEX.write_text(t, encoding="utf-8")
    print("OK   부록 단정 1곳 하향")
    return 0


if __name__ == "__main__":
    sys.exit(main())
