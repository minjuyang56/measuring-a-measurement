r"""응답 노트 마지막 조정 — 줄 번호 꼬리표 자리 + 머리말에 '이 PDF 는 줄 번호판' 명시.

결정 메일이 조건별 절·줄 번호를 요구하고, 그 줄 번호는 **줄 번호가 찍힌 PDF 기준**이다.
12/20 최종본에서는 줄 번호를 끄므로 그 사실을 머리말에 한 줄로 적어 둔다 — 안 적으면
최종본을 받은 사람이 노트의 L 번호를 찾을 수 없다.
"""
from __future__ import annotations

import sys
from pathlib import Path

NOTE = Path(__file__).resolve().parents[1] / "response_note.md"

PAIRS: list[tuple[str, str]] = [
    ("Locations are section/appendix/table numbers. Trail: `revision_log.md`.",
     "Locations are section and line numbers of this line-numbered PDF. "
     "Trail: `revision_log.md`."),
    ("Public, fresh history: https://github.com/minjuyang56/measuring-a-measurement.",
     "Public: https://github.com/minjuyang56/measuring-a-measurement."),
    ("0.571 the same 30 problems at k=4 (§4.2).", "0.571 the same 30 problems at k=4."),
    ("12/18) with denominators (§4.2; **App. D**),", "12/18) with denominators (**App. D**),"),
    ("Per-model **case-level** table (**App. E**): the constant is 0.732",
     "Per-model **case-level** table: the constant is 0.732"),
    ("the old comparison had shown that as a failure.", "the old comparison showed that as a failure."),
    ("so no layer artefact; both are in the caption.", "so no layer artefact."),
    ("Method codes each get a line in **App. A**; commit hashes moved to Appendix G.",
     "Method codes each get a line in **App. A**; hashes in Appendix G."),
    ("tens of GPU-hours; stated in Limitations.", "tens of GPU-hours; in Limitations."),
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
    print("본문 %d -> %d 자 (%+d) · 여유 %d" % (before, n, n - before, 5000 - n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
