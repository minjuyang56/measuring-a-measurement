r"""응답 노트 — 최종 수정 1~4 반영 (5,000자 유지).

넣을 것 둘이 중요하다:
  (a) 폴드 재생성 민감도 — p 값이 '폴드 고정' 조건에 의존하지 않는다는 확인.
  (b) **창 2048 이 탐색적 선택이었다** — 사전등록 주창은 512 였고 그게 통과하지 못했다.
      리뷰어가 모르던 사실이고, 표 1 1행이 그 창에서 나왔으므로 먼저 알려야 한다.
자리는 (i) A1 문단에서 이제 중복이 된 구절과 (ii) 수치 없는 수식어에서 만든다.
"""
from __future__ import annotations

import sys
from pathlib import Path

NOTE = Path(__file__).resolve().parents[1] / "response_note.md"

CUTS: list[tuple[str, str]] = [
    # A1 문단 — 설계 서술을 한 구절로 줄인다(자세한 것은 Supporting detail 에 있다)
    ("§2 now matches the code: folds stratified on true labels then fixed, scaling and PCA fitted "
     "on training parts only, layer and C re-selected per permutation. Inner splits degenerate in "
     "524/965/0 of 1000 draws; measured, the deciding tail is not deflated (0.83 vs 0.84; 0.92 vs "
     "0.89).",
     "§2 now matches the code (folds stratified on true labels then fixed; scaling and PCA on "
     "training parts only; layer and C re-selected per permutation). Inner splits degenerate in "
     "524/965/0 of 1000 draws, so I re-ran the null with folds **re-stratified on each permuted "
     "vector**: the line moves 0.648→0.674 (residual 0.632→0.657) and both p are unchanged — the "
     "result does not rest on folds being fixed. DeepSeek still has 3 spurious problems and the "
     "fixed-fold check rests on 35 clean draws."),
    # ¶3 — 군더더기 (수치 없음)
    (" why W=2048 is a leakage control; and the budget.", " and the budget."),
    ("which activations are read (a **ninth, greedy** continuation, **not one of the eight** label "
     "samples, **one forward pass, no generation**, mean-pooled over the first W solution tokens);",
     "which activations are read (a **ninth, greedy** continuation, **not one of the eight** label "
     "samples, one forward pass, mean-pooled over the first W solution tokens);"),
    # ¶9 — 수식어
    (" The planted result is a diagnostic of *this* pipeline, and \"failing to reject ≠ no signal\" "
     "is explicit.", " \"Failing to reject ≠ no signal\" is explicit."),
    # ¶4 — 중복
    ("Title says labels **can** overestimate. Abstract, Claims and Conclusion call resolution "
     "**the one difference we can measure**, Limitations names all five",
     "Title says labels **can** overestimate; Abstract, Claims and Conclusion call resolution "
     "**the one difference we can measure**. Limitations names all five"),
    ("Two real errors, one mis-described setting and **one invalid statistic of my own**, "
     "all fixed by measurement. Locations are section/appendix/table numbers; pages are omitted "
     "because the style file re-paginates. Trail: `revision_log.md`.",
     "Two real errors, one mis-described setting, **one invalid statistic of mine** and **one "
     "mis-stated pre-registration** (both below), all fixed by measurement. Locations are "
     "section/appendix/table numbers. Trail: `revision_log.md`."),
    ("README pins the environment and dataset ids, has the 22-row **item → script → config → log** "
     "table, and the GPU cost of regenerating the omitted caches",
     "README pins the environment and dataset ids, the **item → script → config → log** table, and "
     "the GPU cost of the omitted caches"),
    ("88 vs 93 (§3): 93 = the k=8 three-model set (30/31/32); 88 = an older single-model k=4 set "
     "with only **69 distinct problems**, used nowhere in Table 1.",
     "88 vs 93 (§3): 93 = the k=8 three-model set; 88 = an older k=4 set with **69 distinct "
     "problems**, unused in Table 1."),
    ("and changed-setting agreement (13/20, 13/21, 12/18), separately and with denominators",
     "and changed-setting agreement (13/20, 13/21, 12/18) with denominators"),
    ("Re-run at our real dimensionality, 20σ gives", "20σ gives"),
    ("New abstract: 8 figures, not 15+, no undefined terms, and the self-contradiction gone — it "
     "said", "New abstract: 8 figures, not 15+, no undefined terms; it said"),
    ("Rule family stated (worst-type; majority as pre-specified sensitivity, §2). ", ""),
    ("(i) Separating resolution from the other four needs re-labelling a fixed set at varying k",
     "(i) Separating resolution from the other four needs re-labelling at varying k"),
    ("the line moves 0.648→0.674 (residual 0.632→0.657) and both p are unchanged — the "
     "result does not rest on folds being fixed. DeepSeek still has 3 spurious problems and the "
     "fixed-fold check rests on 35 clean draws.",
     "0.648→0.674 (residual 0.632→0.657), both p unchanged — the result does not rest on fixed "
     "folds. DeepSeek still has 3 spurious problems; the fixed-fold check rests on 35 clean draws."),
    ("Abstract, §7 and the caption now say this; other wording fixes are in `revision_log.md`.",
     "Abstract, §7 and the caption say this."),
    ("row 1 chose the layer inside folds, rows 2–3 were fixed at L/2. Matched at L/2: 0.850 vs "
     "0.573–0.610, so the gap is no layer artefact;",
     "row 1 chose the layer in folds, rows 2–3 were fixed at L/2. Matched at L/2: 0.850 vs "
     "0.573–0.610, so no layer artefact;"),
    ("§2 now defines before first use: *case* vs *problem* level; the label statistic, and that "
     "ours is **worst-type** vs their majority-of-types;",
     "§2 defines before first use: *case* vs *problem* level; the label statistic, ours "
     "**worst-type** vs their majority-of-types;"),
    ("**4 AUCs below 0.5** (B1, B3, B4, B5)", "**4 AUCs below 0.5** (B1, B3–B5)"),
    ("Per-model **case-level** table added (**App. E**): the constant baseline is 0.732 at case "
     "level, not 0.606, and model-specific", "Per-model **case-level** table (**App. E**): the "
     "constant is 0.732 at case level, not 0.606, and model-specific"),
    ("Limitations names all five (problems, models, screening, perturbations, resolution) and that "
     "attribution needs a design varying k alone.",
     "Limitations names all five and notes attribution needs a design varying k alone."),
    ("logs; §2 has what I can evidence, and a pointer would help.", "logs; a pointer would help."),
    ("becomes same-setting re-run agreement", "becomes same-setting agreement"),
    ("Figure 1 shows the two grids;", "Figure 1 shows both grids;"),
    ("**one mis-stated pre-registration** (both below), all fixed",
     "**one mis-stated pre-registration**, all fixed"),
    ("solution length 0.475, greedy-correct 0.504, against the probe's 0.850 — new rows in "
     "**Table 1**.", "solution length 0.475, greedy-correct 0.504 against the probe's 0.850 — "
     "new rows in **Table 1**."),
    (" (ii) The natural-termination hybrid stays exploratory (post-hoc routing).",
     " (ii) The natural-termination hybrid stays exploratory."),
    ("§1 adds a definition box, §§2–7 open with conclusions, T1–T5 replaces H1–H5, appendices "
     "follow reading order. The AI statement's contradiction is fixed.",
     "§1 adds a definition box, §§2–7 open with conclusions, T1–T5 replaces H1–H5, appendices "
     "follow reading order; the AI statement's contradiction is fixed."),
]

NEW = (
    "**W=2048 is exploratory — my §2 had it backwards.** The pre-registration fixed "
    "**W=512** as primary with 256 and 2048 as sensitivities; 512 did **not** clear its null "
    "(0.619 vs 0.73), and only then was 2048 used — so Table 1's probe rows come from a "
    "window chosen after seeing all three. §2 now says so. Checked by commit order: "
    "pre-registration 10-11 10:48, window results 15:54, 2048 submission 10-12."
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
