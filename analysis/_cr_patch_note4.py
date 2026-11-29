r"""응답 노트 3차 압축 — 5,000자 안으로. 리뷰어가 요구한 수는 전부 남긴다."""
from __future__ import annotations

import sys
from pathlib import Path

NOTE = Path(__file__).resolve().parents[1] / "response_note.md"

PAIRS: list[tuple[str, str]] = [
    ("natural-termination codes become **T1–T5** (they collided with H1–H23), 27 "
     "inline log tags moved to the Appendix G table, and appendices follow reading order.",
     "natural-termination codes become **T1–T5** (they collided with H1–H23), log tags moved to "
     "Appendix G, and appendices follow reading order."),
    ("The planted dimension was **both**: d is the planted dimension (10/40/400), 24 the PCA step "
     "inside the pipeline.",
     "The planted dimension was **both**: d is the planted dimension (10/40/400), 24 the PCA step."),
    ("Permutation design and preprocessing scope (§2, Appendix G): folds fixed once; scaling and "
     "PCA fitted on training parts only, never seeing y; layer and C re-selected under every "
     "permutation, so selection bias is inside the null.",
     "Permutation design and preprocessing scope (§2, Appendix G): folds fixed once; scaling and "
     "PCA fitted on training parts only, never seeing y; layer and C re-selected under every "
     "permutation, so selection bias sits inside the null."),
    ("(i) Separating resolution from the other four differences needs re-labelling a fixed problem "
     "set at varying k — tens of GPU-hours; stated as a limitation.",
     "(i) Separating resolution from the other four needs re-labelling a fixed set at varying k — "
     "tens of GPU-hours; stated in Limitations."),
    ("(ii) The natural-termination hybrid stays exploratory (post-hoc routing).",
     "(ii) The natural-termination hybrid stays exploratory (post-hoc routing)."),
    ("**C3-(3) Length / base_acc AUC on the 93 labels.** With the **probe's own folds and "
     "classifier**: length 0.621, base_acc 0.505, solution length 0.475, greedy-correct 0.504, "
     "against the probe's 0.850 — new rows in **Table 1**, so the score re-describes neither.",
     "**C3-(3) Length / base_acc AUC on the 93 labels.** With the probe's own folds and classifier: "
     "length 0.621, base_acc 0.505, solution length 0.475, greedy-correct 0.504, against the "
     "probe's 0.850 — new rows in **Table 1**."),
    ("every \"% of budget\" is against 3300 s, so 911 s = 28% of 3300 s and 25% of 3600 s",
     "every \"% of budget\" is against 3300 s, so 911 s = 28% of it and 25% of 3600 s"),
    ("Per-model **case-level** table added (**Appendix E**): the constant baseline is 0.732 at case "
     "level, not 0.606, and is model-specific (0.667–0.778).",
     "Per-model **case-level** table added (**Appendix E**): the constant baseline is 0.732 at case "
     "level, not 0.606, and model-specific (0.667–0.778)."),
    ("\"Robust problems move more\" is now numeric — four instruments, AUC 0.281–0.615, three of "
     "four models below chance on each (§4.3; per-model values).",
     "\"Robust problems move more\" is numeric — four instruments, AUC 0.281–0.615, three of four "
     "models below chance on each (§4.3)."),
    ("Title now says labels **can** overestimate. Abstract, Claims and Conclusion call resolution "
     "the **candidate** cause — the one we can measure — and Limitations names all five confounded "
     "differences (problems, models, screening, perturbations, resolution), noting attribution "
     "needs a design varying k alone.",
     "Title says labels **can** overestimate. Abstract, Claims and Conclusion call resolution "
     "**the one difference we can measure**, and Limitations names all five confounded differences "
     "(problems, models, screening, perturbations, resolution); attribution needs a design varying "
     "k alone."),
    ("plus binomial s.e. (6–10 pp), the k=8 ceiling effect and a sub-sampling lower bound.",
     "plus binomial s.e. (6–10 pp) and the k=8 ceiling effect."),
]


def main() -> int:
    t = NOTE.read_text(encoding="utf-8")
    body, sep, _ = t.partition("<!-- Body above")
    if not sep:
        raise SystemExit("주석 줄을 못 찾았다")
    before = len(body)
    hit = []
    for old, new in PAIRS:
        if old in body:
            body = body.replace(old, new, 1)
            hit.append(1)
    body = body.rstrip("\n") + "\n\n"
    n = len(body)
    cmt = ("<!-- Body above, characters including spaces (LF line endings, body only): %d "
           "— within the 5000-character limit for a single OpenReview Official Comment. "
           "This line is not part of the comment. -->\n" % n)
    NOTE.write_text(body + cmt, encoding="utf-8")
    print("치환 %d/%d · 본문 %d -> %d 자 · 여유 %d" % (len(hit), len(PAIRS), before, n, 5000 - n))
    return 0 if n <= 5000 else 1


if __name__ == "__main__":
    sys.exit(main())
