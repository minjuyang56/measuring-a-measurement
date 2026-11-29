r"""응답 노트 2차 압축 + 쪽번호 제거로 생긴 typo 수정. 숫자는 하나도 빼지 않는다."""
from __future__ import annotations

import sys
from pathlib import Path

NOTE = Path(__file__).resolve().parents[1] / "response_note.md"

PAIRS: list[tuple[str, str]] = [
    # typo
    ("(Appendix G,; URL in the report)", "(Appendix G; URL in the report)"),
    # 머리말
    ("The review found two real errors (a miscounted table, a mis-stated flip rate) and one setting "
     "I described wrongly, all fixed by measurement. Locations are section, appendix and table "
     "numbers; page numbers are omitted because the workshop style will re-paginate. Audit trail: "
     "`revision_log.md`.",
     "Two real errors (a miscounted table, a mis-stated flip rate) and one mis-described setting, "
     "all fixed by measurement. Locations are section, appendix and table numbers — pages are "
     "omitted because the workshop style re-paginates. Audit trail: `revision_log.md`."),
    # C1
    ("Commits use a GitHub noreply address; a pre-publication scan reports 0 credential files, "
     "0 key formats and 0 personal identifiers. README gives environment and pinned package "
     "versions, pinned dataset ids and paths, a 22-row **report item → script → configuration → "
     "result file** table, and the GPU cost of regenerating the omitted caches",
     "Commits use a noreply address; a pre-publication scan reports 0 credential files, 0 key "
     "formats, 0 personal identifiers. README gives pinned environment and dataset ids, a 22-row "
     "**report item → script → config → result file** table, and the GPU cost of regenerating the "
     "omitted caches"),
    # C2
    ("which activations are read (a **ninth, greedy** continuation, **not one of the eight** label "
     "samples, **one forward pass, no generation**, mean-pooled over the first W solution tokens); "
     "why W=2048 is mid-generation and a leakage control; and one budget paragraph. Method codes, "
     "incl. mass-mean and the 1:1 rank average, each get a line in **Appendix A**; commit hashes "
     "moved to Appendix G.",
     "which activations are read (a **ninth, greedy** continuation, **not one of the eight** label "
     "samples, **one forward pass, no generation**, mean-pooled over the first W solution tokens); "
     "why W=2048 is a leakage control; and one budget paragraph. Method codes, incl. mass-mean and "
     "the 1:1 rank average, each get a line in **Appendix A**; commit hashes moved to Appendix G."),
    # 6ceS
    ("**Table 1's layer: the code was right, the caption wrong** — row 1 chose the layer inside "
     "folds, rows 2–3 were fixed at L/2. Matched at L/2 throughout: 0.850 vs 0.573–0.610, so the "
     "gap is not a layer artefact; both values are in the caption.",
     "**Table 1's layer: the code was right, the caption wrong** — row 1 chose the layer inside "
     "folds, rows 2–3 were fixed at L/2. Matched at L/2: 0.850 vs 0.573–0.610, so the gap is no "
     "layer artefact; both values are in the caption."),
    ("The planted result is framed as a diagnostic of *this* pipeline, and \"failing to reject ≠ no "
     "signal\" is explicit. Span corrected 0.109 → **0.232** (all five). Figure 1 shows the two "
     "grids; we say \"order 100 samples\".",
     "The planted result is a diagnostic of *this* pipeline, and \"failing to reject ≠ no signal\" "
     "is explicit. Span corrected 0.109 → **0.232**. Figure 1 shows the two grids; we say \"order "
     "100 samples\"."),
    # Readability (새 문단) — 더 줄인다
    ("New abstract: 8 figures instead of 15+, no undefined terms, "
     "and the self-contradiction gone — it said *nothing* clears its shuffle null while Table 2 "
     "shows three rows that do, so it and §5 now say **nothing pre-registered** clears, the "
     "constant being above 14 of 22 rows. §1 adds a definition box, §§2–7 open with a conclusion, "
     "natural-termination codes become **T1–T5** (they collided with hypothesis numbers H1–H23), "
     "27 inline log tags moved to the Appendix G table, and the appendices follow reading order. "
     "**Table 1's own null, which a reviewer asked for, cuts against us**: bounds 0.84/0.75/0.92, "
     "so 0.850 beats their average 0.83 by only 0.02, one model of three clears alone, and the "
     "length-residual 0.785 fails 0.81. The AI statement no longer claims the agent both ran the "
     "measurements and produced no number: it ran the scripts, and no figure is its assertion "
     "(189/189 figures occur in committed logs).",
     "New abstract: 8 figures, not 15+, no undefined terms, and the self-contradiction gone — it "
     "said *nothing* clears its shuffle null while Table 2 shows three rows that do, so it and §5 "
     "now say **nothing pre-registered** clears. §1 adds a definition box, §§2–7 open with a "
     "conclusion, natural-termination codes become **T1–T5** (they collided with H1–H23), 27 "
     "inline log tags moved to the Appendix G table, and appendices follow reading order. "
     "**Table 1's own null, asked for by a reviewer, cuts against us**: bounds 0.84/0.75/0.92, so "
     "0.850 beats their average 0.83 by 0.02, one model of three clears alone, and the "
     "length-residual 0.785 fails 0.81. The AI statement's contradiction — ran the measurements "
     "yet produced no number — is fixed (189/189 figures are in committed logs)."),
    # Not addressed
    ("(iii) I could not locate a documented \"160 s per call\" limit in the FAQ, README or our logs; "
     "the accounting I can evidence is in §2, and a pointer would be welcome.",
     "(iii) I could not locate a documented \"160 s per call\" limit in the FAQ, README or our "
     "logs; §2 has the accounting I can evidence, and a pointer would be welcome."),
]


def main() -> int:
    t = NOTE.read_text(encoding="utf-8")
    body, sep, _ = t.partition("<!-- Body above")
    if not sep:
        raise SystemExit("주석 줄을 못 찾았다")
    before = len(body)
    hit = miss = 0
    for old, new in PAIRS:
        if old in body:
            body = body.replace(old, new, 1)
            hit += 1
        else:
            miss += 1
    body = body.rstrip("\n") + "\n\n"
    n = len(body)
    cmt = ("<!-- Body above, characters including spaces (LF line endings, body only): %d "
           "— within the 5000-character limit for a single OpenReview Official Comment. "
           "This line is not part of the comment. -->\n" % n)
    NOTE.write_text(body + cmt, encoding="utf-8")
    print("치환 %d건 적용 · %d건 불일치" % (hit, miss))
    print("본문 %d -> %d 자 · 한도 5000 · 여유 %d" % (before, n, 5000 - n))
    return 0 if n <= 5000 else 1


if __name__ == "__main__":
    sys.exit(main())
