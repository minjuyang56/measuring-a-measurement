Two real errors, one mis-described setting, **one invalid statistic of mine** and **one mis-stated pre-registration**, all fixed by measurement. Locations are section and line numbers of this line-numbered PDF. Trail: `revision_log.md`.

**C1 Code.** Public: https://github.com/minjuyang56/measuring-a-measurement. A scan reports 0 credentials, 0 key formats, 0 identifiers. README pins the environment, dataset ids, the **item → script → config → log** table, and the cost of omitted caches. (App. G L534)

**C2 Readability.** §2 defines before first use: *case* vs *problem*; the label statistic, ours **worst-type** vs their majority-of-types; which activations are read (a **ninth, greedy** continuation, **not one of the eight** label samples, mean-pooled over the first W tokens). Method codes each get a line in **App. A**; hashes in Appendix G. (§2 L61)

**C3-(1) Causal claim.** Title says labels **can** overestimate; Abstract, Claims and Conclusion call resolution **the one difference we can measure**. Limitations names all five and notes attribution needs a design varying k alone. (§1 L40)

**C3-(2) Flip rate.** "≈1/4 flip" becomes same-setting (16/17 = 94% at k=8; 14/19 = 74% at k=4) and changed-setting agreement (13/20, 13/21, 12/18) with denominators (**App. D**), plus binomial s.e. (6–10 pp) and the k=8 ceiling, both now in App. (§4 L142, App. L320)

**C3-(3) Length / base_acc AUC on the 93.** With the probe's own folds and classifier: length 0.621, base_acc 0.505, solution length 0.475, greedy-correct 0.504 against the probe's 0.850 — new rows in **Table 1**. (§3 L110, App. L320) **That 0.850 is at an exploratory window and my §2 had it backwards**: the pre-registration fixed **W=512** (0.619, clears nothing) with 2048 only as a sensitivity, and 2048 was used after seeing all three. So its p is conditional on that pick and uncorrected for it — now stated in the abstract, Claims 1, the Table 1 caption and §7. Verified by commit order, not memory. (§2 L75) 88 vs 93 (now in App.): 93 = the k=8 set; 88 = an older k=4 set with **69 distinct problems**, unused in Table 1.

**C3-(4) Arithmetic.** Recounted: **22 rows, 14 below 0.606** (B2 equal), **4 AUCs below 0.5** (B1, B3–B5). 3600 s official, 3300 s our soft cap, 825/1650 s per-call; 911 s = 28% of 3300 s and 25% of 3600 s (§2, §6; the 825/1650 split is now in App.). (§5 L180, App. L320)

**C3-(5) Figures.** 0.721 is the k=8 labels, 0.571 the same 30 problems at k=4. The planted dimension was **both**: d planted (10/40/400), 24 the PCA step. 20σ gives 0.696 at d=400 but **0.53 ± 0.09 at d=3584–4096** (§5; **Table 4**), σ defined there. Table 1's header: *model mean*, defined in caption; App. H matches. Pre-registration is **self-attested**. (§4 L156)

**6ceS.** **Table 1's layer: the code was right, the caption wrong** — row 1 chose the layer in folds, rows 2–3 were fixed at L/2. Matched at L/2: 0.850 vs 0.573–0.610, so no layer artefact; that window is exploratory (above). "Failing to reject ≠ no signal" is explicit. Span corrected 0.109 → **0.232**. Figure 1 shows both grids; we say "about 100". (§2 L61, App. L373)

**jEia.** Per-model **case-level** table: the constant is 0.732, not 0.606, and model-specific (0.667–0.778). The `max_drop` histogram is **Figure 1**. "Robust problems move more" is numeric — four instruments, AUC 0.281–0.615, three of four models below chance on each. (App. E L508)

**Readability (meta-review 2).** New abstract: 8 figures, not 15+, no undefined terms; it said *nothing* clears its null while Table 2 shows three that do, so it and §5 say **nothing pre-registered** clears. §1 adds a definition box, §§2–7 open with conclusions, T1–T5 replaces H1–H5, appendices follow reading order; the AI statement's contradiction is fixed. (§1 L28)

**Row 1's null — a test I got wrong.** Comparing the model mean to the *average* of the three bounds (0.83) is not a test. Averaging the three AUCs *within each permutation* puts the 95th percentile at **0.648**: 0.850 clears at **p=0.001** and the length residual 0.785 clears 0.632 (p=0.002) — the old comparison showed that as a failure. Per model only Skywork clears alone. §2 now matches the code (folds stratified on true labels then fixed; scaling and PCA on training parts only; layer and C re-picked per permutation). Inner splits degenerate in 524/965/0 of 1000 draws, so I re-ran it with folds **re-stratified on each permuted vector**: 0.648→0.674 (residual 0.632→0.657), both p unchanged — the result does not rest on fixed folds. DeepSeek still has 3 spurious problems; that check rests on 35 clean draws. Abstract, §7 and the caption say this. (App. L373) (§2 L74)

**Not addressed.** (i) Separating resolution from the other four needs re-labelling at varying k — tens of GPU-hours; in Limitations. (ii) The natural-termination hybrid stays exploratory. (iii) **Not confirmed:** no documented "160 s per call" limit in the FAQ, README or our logs, so none was added; a pointer would help.

<!-- Body above, characters including spaces (LF line endings, body only): 4988 — within the 5000-character limit for a single OpenReview Official Comment. This line is not part of the comment. -->
