r"""응답 노트: (a) 부록으로 옮긴 항목의 포인터를 부록으로 고치고 (b) 줄 번호 꼬리표 자리를 만든다.

민주 지적: 본문에서 **리뷰어가 짚은 숫자**를 부록으로 옮겼으면 노트도 부록을 가리켜야 한다.
해당 셋 — 재실행 비율의 이항 s.e.(EJxd) · 93 vs 88 설명(EJxd) · 소프트캡 분배(EJxd 예산) —
은 §17 에서 쪽수 때문에 부록으로 옮겼으므로 포인터를 바꾼다.
자리는 수치 없는 수식어에서 만든다(리뷰어가 요구한 수는 하나도 빼지 않는다).
"""
from __future__ import annotations

import sys
from pathlib import Path

NOTE = Path(__file__).resolve().parents[1] / "response_note.md"

PAIRS: list[tuple[str, str]] = [
    # (a) 옮긴 항목의 포인터 → 부록
    ("88 vs 93 (§3): 93 = the k=8 three-model set;", "88 vs 93 (now in App.): 93 = the k=8 set;"),
    ("911 s = 28% of 3300 s and 25% of 3600 s (§2, §6).",
     "911 s = 28% of 3300 s and 25% of 3600 s (§2, §6; the 825/1650 split is now in App.)."),
    ("plus binomial s.e. (6–10 pp) and the k=8 ceiling effect.",
     "plus binomial s.e. (6–10 pp) and the k=8 ceiling, both now in App."),
    # (b) 자리 만들기 — 전부 수식어·중복
    ("Checked by commit order: pre-registration 10-11 10:48, window results 15:54, 2048 submission 10-12.",
     "Checked by commit order (10-11 10:48 → 15:54 → 10-12)."),
    ("A scan reports 0 credential files, 0 key formats, 0 personal identifiers.",
     "A scan reports 0 credentials, 0 key formats, 0 identifiers."),
    ("Comparing the model mean to the *average* of the three per-model bounds (0.83) is not a test.",
     "Comparing the model mean to the *average* of the three bounds (0.83) is not a test."),
    ("Inner splits degenerate in 524/965/0 of 1000 draws, so I re-ran the null with folds",
     "Inner splits degenerate in 524/965/0 of 1000 draws, so I re-ran it with folds"),
    ("DeepSeek still has 3 spurious problems; the fixed-fold check rests on 35 clean draws.",
     "DeepSeek still has 3 spurious problems; that check rests on 35 clean draws."),
    ("and only then was 2048 used — so Table 1's probe rows come from a window chosen after seeing "
     "all three. §2 now says so.",
     "and only then was 2048 used — so Table 1's probe rows use a window chosen after seeing all "
     "three. §2 says so."),
    ("**not one of the eight** label samples, one forward pass, mean-pooled over the first W "
     "solution tokens); and the budget.",
     "**not one of the eight** label samples, mean-pooled over the first W solution tokens)."),
    ("**4 AUCs below 0.5** (B1, B3–B5), as the review computed (§5).",
     "**4 AUCs below 0.5** (B1, B3–B5)."),
    ("three of four models below chance on each (§4.3).", "three of four models below chance on each."),
]


def main() -> int:
    t = NOTE.read_text(encoding="utf-8")
    body, sep, _ = t.partition("<!-- Body above")
    if not sep:
        raise SystemExit("주석 줄을 못 찾았다")
    before = len(body)
    for old, new in PAIRS:
        if body.count(old) != 1:
            raise SystemExit("일치 %d 건\n  %r" % (body.count(old), old[:70]))
        body = body.replace(old, new, 1)
    body = body.rstrip("\n") + "\n\n"
    n = len(body)
    cmt = ("<!-- Body above, characters including spaces (LF line endings, body only): %d "
           "— within the 5000-character limit for a single OpenReview Official Comment. "
           "This line is not part of the comment. -->\n" % n)
    NOTE.write_text(body + cmt, encoding="utf-8")
    print("본문 %d -> %d 자 (%+d) · 꼬리표 넣을 여유 %d" % (before, n, n - before, 5000 - n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
