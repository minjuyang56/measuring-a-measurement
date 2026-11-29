r"""남은 단정 표현 세 문장 (민주 지시). 숫자·쪽수는 건드리지 않는다.

1) 서론: "with a measured cause" — 논문 다른 곳은 전부 '원인으로 단정 못 함' 으로 낮췄는데
   서론 첫 문단만 '원인을 쟀다' 로 남아 있었다.
2) §2: "The window is still a leakage control rather than a tuned hyper-parameter" — 바로 앞
   문장이 '결과를 보고 골랐다' 인데 이어서 '튜닝한 값이 아니다' 라고 하면 앞뒤가 부딪힌다.
3) §3: "so the rule is right" — 부록은 '임계값은 맞지만 라벨 생성 절차는 다르다' 로 적는데
   본문만 '규칙이 옳다' 로 단정했다.
"""
from __future__ import annotations

import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"

PAIRS: list[tuple[str, str]] = [
    ("with a measured cause",
     "with an audit of the measurement confounds that could explain it"),
    ("The window is still a leakage control rather than a tuned hyper-parameter:",
     "The window was picked after seeing results, but its range is bounded by a leakage control:"),
    ("public rows}, so the rule is right.",
     "public rows}, so the thresholds match theirs (in-sample; the label-generation procedures\n"
     "still differ)."),
]


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    for i, (old, new) in enumerate(PAIRS, 1):
        if t.count(old) != 1:
            raise SystemExit("항목 %d: 일치 %d 건\n  %r" % (i, t.count(old), old[:80]))
        t = t.replace(old, new, 1)
    TEX.write_text(t, encoding="utf-8")
    print("OK   단정 표현 3곳 하향")
    return 0


if __name__ == "__main__":
    sys.exit(main())
