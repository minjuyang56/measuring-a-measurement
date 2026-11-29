r"""지시 ③ — 부록에 남은 센 인과 주장을 본문과 같은 강도로 낮춘다.

두 번째 쪽지는 "The decision rule is not where the two label sets differ; resolution and
reproducibility are the differences we can measure." 를 제안했는데, **첫 번째 쪽지가 바로 그
문장을 '조금 강하다' 며 고쳐 줬다** — 우리 라벨은 worst-type, 주최측은 majority-of-types 이므로
'결정 규칙이 차이가 아니다' 라고 하면 라벨 생성 절차의 차이를 지워 버린다. 그래서 **정제된
쪽(첫 번째 쪽지)** 을 쓴다:
  "Our thresholds reproduce the organisers' public labels, but the underlying label-generation
   procedures differ. Resolution is one measurable difference, not an isolated explanation for
   the performance gap."
"""
from __future__ import annotations

import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"

PAIRS: list[tuple[str, str]] = [
    ("\\paragraph{It is not the label rule either.} We had reverse-engineered the organisers' "
     "thresholds as",
     "\\paragraph{The thresholds match; the label-generation procedures do not.} We had "
     "reverse-engineered the organisers' thresholds as"),
    ("This is \\emph{in-sample} --- the rule came\nfrom these rows --- so it locates the thresholds, "
     "it does not validate them. The defect in our\nlabels is resolution and reproducibility, not "
     "the decision rule.",
     "This is \\emph{in-sample} --- the rule came\nfrom these rows --- so it locates the thresholds, "
     "it does not validate them. Our thresholds\nreproduce the organisers' public labels, but the "
     "underlying label-generation procedures differ\n(ours is worst-type over three perturbation "
     "types, theirs majority-of-types over six).\nResolution is one measurable difference, not an "
     "isolated explanation for the performance gap."),
]


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    for i, (old, new) in enumerate(PAIRS, 1):
        if t.count(old) != 1:
            raise SystemExit("항목 %d: 일치 %d 건\n  %r" % (i, t.count(old), old[:90]))
        t = t.replace(old, new, 1)
    TEX.write_text(t, encoding="utf-8")
    print("OK   부록 인과 주장 2곳 하향 (쪽수 제외 구역)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
