r"""쪽수·단어수 복구 — 산문만 줄인다. 숫자·주장은 하나도 빼지 않는다.

직전 패치로 (a) 요약 199 -> 209 단어(기준 200 초과) (b) 쪽수 계산 구역 6 -> 7쪽
(실측 초과 418자) 이 됐다. 비우는 곳 셋:
  1. 초록 — 군더더기 낱말만(-10 단어). 수치·구조는 그대로.
  2. 6절 둘째 문장 — 리뷰 지적대로 **삭제**(첫 문장이 같은 말을 한다).
  3. 7절 — 새 첫 문장이 "neither score is firmly significant" 를 이미 말하므로
     뒤의 같은 문장을 지우고 절 참조만 첫 문장으로 옮긴다.
  4. 6절 산문 두 곳 — 숫자 없는 수식어만.

전부 유일 일치 검사.
"""
from __future__ import annotations

import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"

PAIRS: list[tuple[str, str]] = [
    # --- 1. 초록 (-10 단어) ---
    ("pre-registering more than twenty hypotheses", "pre-registering over twenty hypotheses"),
    ("on 93 labels we generated ourselves and", "on 93 labels we generated and"),
    ("clears its own shuffle null,\nproblem length included, and the constant ``all robust'' predictor "
     "is above most of our methods;\nthe one rule that does clear is exploratory",
     "clears its own shuffle null,\nlength included, and the constant ``all robust'' predictor beats "
     "most of our methods;\nthe one rule that clears is exploratory"),
    ("(our thresholds reproduce theirs on all 82 public rows). The one difference we can",
     "(ours reproduces theirs on all 82 public rows). The one difference we can"),
    ("$14/19$ at 4, and on about two thirds when a setting also changed.",
     "$14/19$ at 4, and on two thirds when a setting changed."),
    ("Report the\nresolution and re-run agreement of self-generated labels beside any probe score from them.",
     "Report the\nresolution and re-run agreement of self-generated labels beside any probe score."),
    # --- 2. 6절 둘째 문장 삭제 (리뷰 3번) ---
    ("fragile.\nConcretely: load the judged model, perturb the problem in ways that preserve the answer,\n"
     "and watch the answer. We built\nthat as a submission",
     "fragile.\nWe built that as a submission"),
    # --- 3. 7절 중복 문장 제거 + 절 참조 이동 ---
    ("though at this $n$ neither score is firmly significant.",
     "though at this $n$ neither score is firmly significant (\\S\\ref{sec:power})."),
    (" Neither side is significant at this $n$ (\\S\\ref{sec:power}).", ""),
    # --- 4. 6절 산문 (숫자 없는 수식어만) ---
    ("The exception is the simplest\nbehavioural signal in the set and not ours originally: a public "
     "competitor repository reports a\nnon-probing rule in which a problem is robust if its attempts "
     "terminate naturally inside the token\ncap~\\cite{econlearn}.",
     "The exception is not ours originally: a public\ncompetitor repository reports a non-probing rule "
     "--- a problem is robust if its attempts\nterminate naturally inside the token cap~\\cite{econlearn}."),
    ("Lowering the cap does not help: ``finished naturally'' saturates to\nFalse, which is silence, not signal.",
     "Lowering it does not help: ``finished naturally'' saturates to False\n--- silence, not signal."),
]


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    n0 = len(t)
    for i, (old, new) in enumerate(PAIRS, 1):
        c = t.count(old)
        if c != 1:
            raise SystemExit("항목 %d: 일치 %d 건\n  %r" % (i, c, old[:80]))
        t = t.replace(old, new, 1)
    TEX.write_text(t, encoding="utf-8")
    print("OK   치환 %d/%d · 본문 %d -> %d 자 (%+d)" % (len(PAIRS), len(PAIRS), n0, len(t), len(t) - n0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
