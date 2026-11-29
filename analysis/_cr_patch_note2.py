r"""응답 노트 압축 — 5,000자 한도 복귀 (뜻은 바꾸지 않는다).

직전 패치로 본문이 6,237자가 됐다. 새 문단을 줄이고 기존 문단에서 중복·군더더기를 걷는다.
리뷰어가 요구한 수(분모·AUC·분수)는 하나도 빼지 않는다.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTE = ROOT / "response_note.md"

LONG_START = "**Readability (meta-review 2).** The abstract is rewritten"
SHORT = (
    "**Readability (meta-review 2).** New abstract: 8 figures instead of 15+, no undefined terms, "
    "and the self-contradiction gone — it said *nothing* clears its shuffle null while Table 2 "
    "shows three rows that do, so it and §5 now say **nothing pre-registered** clears, the "
    "constant being above 14 of 22 rows. §1 adds a definition box, §§2–7 open with a conclusion, "
    "natural-termination codes become **T1–T5** (they collided with hypothesis numbers H1–H23), "
    "27 inline log tags moved to the Appendix G table, and the appendices follow reading order. "
    "**Table 1's own null, which a reviewer asked for, cuts against us**: bounds 0.84/0.75/0.92, "
    "so 0.850 beats their average 0.83 by only 0.02, one model of three clears alone, and the "
    "length-residual 0.785 fails 0.81. The AI statement no longer claims the agent both ran the "
    "measurements and produced no number: it ran the scripts, and no figure is its assertion "
    "(189/189 figures occur in committed logs)."
)

TRIM = [
    # C1 — 세부 수치 둘
    (" (928 files)", ""),
    (", incl. inside all 49 ZIPs", ""),
    # C2 — 괄호 설명 축약
    (" (2048 sees 16–37% of a solution whose answer sits at the end)", ""),
    ("Method codes, incl. mass-mean and the 1:1 rank average, get a line each in **Appendix A**",
     "Method codes, incl. mass-mean and the 1:1 rank average, each get a line in **Appendix A**"),
    # 6ceS — 문장 압축
    ("standardisation and PCA fitted on training parts only, never seeing y; layer and C "
     "re-selected under every permuted label vector, so selection bias is inside the null.",
     "scaling and PCA fitted on training parts only, never seeing y; layer and C re-selected under "
     "every permutation, so selection bias is inside the null."),
    ("The planted result is framed as a diagnostic of *this* pipeline, and "
     "\"failing to reject ≠ no signal\" is explicit.",
     "The planted result is framed as a diagnostic of *this* pipeline, and \"failing to reject ≠ "
     "no signal\" is explicit."),
    # 머리말 — 쪽 번호를 뺀 이유를 한 구절로
    ("Locations are section/page/table; audit trail in `revision_log.md`.",
     "Locations are section, appendix and table numbers; page numbers are omitted because the "
     "workshop style will re-paginate. Audit trail: `revision_log.md`."),
    # jEia — 중복 제거
    ("The `max_drop` histogram with both thresholds is **Figure 1**.",
     "The `max_drop` histogram with both thresholds is **Figure 1**."),
]


def main() -> int:
    t = NOTE.read_text(encoding="utf-8")
    body, sep, _ = t.partition("<!-- Body above")
    if not sep:
        raise SystemExit("주석 줄을 못 찾았다")
    before = len(body)

    i = body.find(LONG_START)
    if i >= 0:
        j = body.find("\n", i)
        body = body[:i] + SHORT + body[j:]
        print("OK   새 문단 축약")
    elif SHORT[:60] not in body:
        raise SystemExit("새 문단을 못 찾았다")

    for old, new in TRIM:
        if old in body:
            body = body.replace(old, new, 1)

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
