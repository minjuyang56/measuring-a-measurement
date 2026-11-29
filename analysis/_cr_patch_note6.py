r"""응답 노트 — 감사 A 결과 반영 (5,000자 유지).

리뷰어에게 **이미 알린 숫자가 무효**가 됐으므로 이게 이 노트의 가장 중요한 변경이다.
자리를 만드는 방법: ¶9 의 순열 설계 설명과 ¶11 의 0.850 널 문장은 새 A 문단과 **중복**이라
합치고, 수치 없는 수식어를 걷는다. 리뷰어가 요구한 수는 하나도 빼지 않는다.
"""
from __future__ import annotations

import sys
from pathlib import Path

NOTE = Path(__file__).resolve().parents[1] / "response_note.md"

CUTS: list[tuple[str, str]] = [
    # ¶1 — 머리말에 '내 통계가 무효였다' 를 알린다 (길이는 비슷)
    ("Two real errors (a miscounted table, a mis-stated flip rate) and one mis-described setting, "
     "all fixed by measurement.",
     "Two real errors, one mis-described setting and **one invalid statistic of my own**, "
     "all fixed by measurement."),
    # ¶2 — 군더더기
    ("Commits use a noreply address. a scan reports 0 credential files, 0 key formats, "
     "0 personal identifiers.",
     "A scan reports 0 credential files, 0 key formats, 0 personal identifiers."),
    # ¶3 — 중복 수식어
    (" Notation unified; \"at bound\" defined in the Table 2 caption; R3 → B7.", ""),
    ("Method codes, incl. mass-mean and the 1:1 rank average, each get a line in **App. A**",
     "Method codes each get a line in **App. A**"),
    # ¶4
    ("and Limitations names all five confounded differences (problems, models, screening, "
     "perturbations, resolution); attribution needs a design varying k alone.",
     "Limitations names all five (problems, models, screening, perturbations, resolution) and that "
     "attribution needs a design varying k alone."),
    # ¶7
    ("3600 s is the official total, 3300 s our soft cap, 825/1650 s per-call shares;",
     "3600 s official, 3300 s our soft cap, 825/1650 s per-call;"),
    # ¶9 — 순열 설계는 새 A 문단으로 옮긴다
    (" Permutation design (§2, Appendix G): folds fixed once; scaling and PCA fitted on training "
     "parts only, never seeing y; layer and C re-selected under every permutation, so selection "
     "bias sits inside the null.", ""),
    ("we say \"order 100\".", "we say \"about 100\"."),
    # ¶10
    ("The `max_drop` histogram with both thresholds is **Figure 1**.",
     "The `max_drop` histogram is **Figure 1**."),
    # ¶11 — 0.850 널 문장을 새 문단으로 옮기고 군더더기를 줄인다
    (" **Table 1's own null, asked for by a reviewer, cuts against us**: bounds 0.84/0.75/0.92, so "
     "0.850 beats their mean 0.83 by 0.02, one model of three clears alone, and the length residual "
     "0.785 fails 0.81. Abstract and §7 now match that: theirs inside their nulls, ours clearing "
     "its own narrowly.", ""),
    ("The AI statement's contradiction (ran the measurements, produced no number) is fixed.",
     "The AI statement's contradiction is fixed."),
    ("**T1–T5** replaces the colliding H1–H5, appendices follow reading order.",
     "T1–T5 replaces H1–H5, appendices follow reading order."),
]

NEW = (
    "**Row 1's null — a test I got wrong.** Comparing the model mean to the *average* of "
    "the three per-model bounds (0.83) is not a test. Averaging the three AUCs *within each "
    "permutation* puts the 95th percentile at **0.648**: 0.850 clears at one-sided **p=0.001**, and "
    "the length residual 0.785 clears 0.632 (p=0.002) — the old comparison had shown that as a "
    "failure. Per model only Skywork clears alone. §2 now matches the code: folds stratified on "
    "true labels then fixed, scaling and PCA fitted on training parts only, layer and C re-selected "
    "per permutation. Inner splits degenerate in 524/965/0 of 1000 draws; measured, the deciding "
    "tail is not deflated (0.83 vs 0.84; 0.92 vs 0.89). Abstract, §7 and the caption now say this; "
    "other wording fixes are in `revision_log.md`."
)

ANCHOR = "**Not addressed.**"


def main() -> int:
    t = NOTE.read_text(encoding="utf-8")
    body, sep, _ = t.partition("<!-- Body above")
    if not sep:
        raise SystemExit("주석 줄을 못 찾았다")
    before = len(body)

    for old, new in CUTS:
        if body.count(old) != 1:
            raise SystemExit("줄이기 일치 %d 건\n  %r" % (body.count(old), old[:70]))
        body = body.replace(old, new, 1)

    if NEW[:40] not in body:
        if body.count(ANCHOR) != 1:
            raise SystemExit("앵커 일치 %d 건" % body.count(ANCHOR))
        body = body.replace(ANCHOR, NEW + "\n\n" + ANCHOR, 1)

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
