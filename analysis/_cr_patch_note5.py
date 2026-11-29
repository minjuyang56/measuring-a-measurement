r"""응답 노트 — 이번 톤 정정 한 구절 추가 (5,000자 유지).

리뷰 5번은 둘을 요구했다:
  (a) 0.850 셔플 널 추가 계산 한 줄 — **이미 있다**(Readability 문단의 0.84/0.75/0.92).
  (b) 160초 제한의 확인 여부 — **이미 있다**(Not addressed (iii)).
빠진 것은 '그 널에 맞춰 초록·결론의 세기를 내렸다' 는 사실이다. 그걸 넣고,
같은 분량을 기존 문장의 군더더기에서 뺀다(숫자는 하나도 빼지 않는다).
"""
from __future__ import annotations

import sys
from pathlib import Path

NOTE = Path(__file__).resolve().parents[1] / "response_note.md"

# 줄이는 것 — 전부 수식어·중복이고 수치는 그대로 남는다
TRIM: list[tuple[str, str]] = [
    ("every \"% of budget\" is against 3300 s, so 911 s = 28% of it and 25% of 3600 s",
     "911 s = 28% of 3300 s and 25% of 3600 s"),
    ("The planted dimension was **both**: d is the planted dimension (10/40/400), 24 the PCA step.",
     "The planted dimension was **both**: d is planted (10/40/400), 24 the PCA step."),
    ("Permutation design and preprocessing (§2, Appendix G): folds fixed once;",
     "Permutation design (§2, Appendix G): folds fixed once;"),
    ("and one self-contradiction gone — it said *nothing* clears its null while Table 2 shows three "
     "rows that do, so it and §5 now say **nothing pre-registered** clears.",
     "and the self-contradiction gone — it said *nothing* clears its null while Table 2 shows three "
     "that do, so it and §5 say **nothing pre-registered** clears."),
    ("**T1–T5** replaces the colliding H1–H5, and appendices follow reading order.",
     "**T1–T5** replaces the colliding H1–H5, appendices follow reading order."),
]

# 넣는 것 — 0.850 널 문장 바로 뒤
ANCHOR = "and the length residual 0.785 fails 0.81."
ADD = (" Abstract and §7 now match that: theirs inside their nulls, ours clearing its own narrowly.")


def main() -> int:
    t = NOTE.read_text(encoding="utf-8")
    body, sep, _ = t.partition("<!-- Body above")
    if not sep:
        raise SystemExit("주석 줄을 못 찾았다")
    before = len(body)

    for old, new in TRIM:
        if body.count(old) != 1:
            raise SystemExit("줄이기 일치 %d 건\n  %r" % (body.count(old), old[:70]))
        body = body.replace(old, new, 1)

    if ADD.strip() in body:
        print("이미 들어 있다 (멱등)")
    else:
        if body.count(ANCHOR) != 1:
            raise SystemExit("앵커 일치 %d 건" % body.count(ANCHOR))
        body = body.replace(ANCHOR, ANCHOR + ADD, 1)

    body = body.rstrip("\n") + "\n\n"
    n = len(body)
    cmt = ("<!-- Body above, characters including spaces (LF line endings, body only): %d "
           "— within the 5000-character limit for a single OpenReview Official Comment. "
           "This line is not part of the comment. -->\n" % n)
    NOTE.write_text(body + cmt, encoding="utf-8")
    print("본문 %d -> %d 자 · 한도 5000 · 여유 %d" % (before, n, 5000 - n))
    return 0 if n <= 5000 else 1


if __name__ == "__main__":
    sys.exit(main())
