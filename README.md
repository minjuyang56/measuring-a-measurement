# Measuring a measurement: self-generated labels can overestimate probe performance

**One line.** We trained hidden-state probes to predict whether a model's correct answer survives
answer-preserving perturbation, generated our own labels to train them on, and found that the score
a probe earns on self-generated labels does not transfer to the organisers' labels — so this
repository is mostly a record of how we established that, and of three checkpoints that caught us
believing a number we should not have.

Camera-ready technical report for the NeurIPS 2026 AIMO Interpretability Challenge
(OpenReview submission #44). Author: Minju Yang.

* **Report (LaTeX + PDF):** `reports/aimo_interp_report.tex`, `reports/aimo_interp_report.pdf`
* **Paper page:** _(OpenReview link — added when the camera-ready is posted)_
* **Everything the report cites** is a committed log under `experiments/results/`, and
  §3 below maps each table and figure to the script that produced it.

**What this repository is.** A record of ~25 pre-registered hypotheses about predicting whether a
model's correct answer is *robust* or *spurious*, almost all of which failed, plus the checkpoints
that caught three ways of fooling ourselves. The headline is not a score: it is that at the sample
size this task provides (33 problems in the public label set), **no method we built — including the
problem-length rule — is distinguishable from chance by its own shuffle null.**

**Honesty conventions used throughout.** Every hypothesis was written into `CLAUDE.md` with its
primary metric and its sign *before* the measurement, one evaluation run per pre-registration, and
signs were never flipped after seeing results. Anything decided after seeing numbers is labelled
`EXPLORATORY` in both the code and the report. `CLAUDE.md` is the lab notebook and is the single
source of truth for what was fixed when; it is long and in Korean.

---

## 1. Environment

Measured on Windows 11, **Python 3.12.7**, one **RTX 2000 Ada Laptop (8 GB VRAM)**, driver
596.71. GPU work that did not fit locally ran on **Kaggle (T4 x2)** or **RunPod / Vast (H100 80 GB)**;
those entry points are under `experiments/kaggle/` and `experiments/runpod/`.

Package versions the committed results were produced with:

| package | version | | package | version |
|---|---|---|---|---|
| `torch` | 2.12.1+cu126 | | `numpy` | 2.5.3 |
| `transformers` | 5.13.0 | | `scipy` | 1.18.1 |
| `scikit-learn` | 1.8.0 | | `pandas` | 3.0.6 |
| `matplotlib` | 3.11.2 | | `bitsandbytes` | (4-bit NF4 loading) |

`scikit-learn`'s version matters more than the others: every AUC in the report comes from
`StratifiedKFold` + `LogisticRegression` with a fixed `random_state`, so a different minor version
can move a third decimal.

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -U pip
.venv/Scripts/python.exe -m pip install \
    "torch==2.12.1" --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/python.exe -m pip install \
    transformers accelerate bitsandbytes numpy scipy scikit-learn pandas pyarrow datasets
```

Local experiments load the judged models in 4-bit NF4 (`--quant 4bit`, the default) because 8 GB
cannot hold a 7B model in bf16. `analysis/probe_precision_check.py` measures what that costs:
per-layer cosine 0.997--0.998 and a fold-out score rank correlation of 0.969 against bf16, i.e.
quantisation is not why the probes found nothing.

## 2. Data

Dataset versions are pinned by **repository id and file path**, which is how the generators
reference them (`experiments/kaggle/genlab_v2.py`):

| what | source | file | used for |
|---|---|---|---|
| organisers' labels | HF `aimo-interp/train-main-v2` | `train` split, 82 rows | every evaluation on "the organisers' 33" |
| AIME problems | HF `AI-MO/aimo-validation-aime` | `data/train-00000-of-00001.parquet` | our own label generation |
| MATH level 5 | HF `EleutherAI/hendrycks_math` | `{subject}/test-00000-of-00001.parquet` | our own label generation |

Our problem pool excludes the organisers' problems before sampling, and the resulting overlap is
**exact-match 0, maximum 8-gram Jaccard 0.000** (`analysis/source_leak_audit.py`).

* **Organisers' labels.** `aimo-interp/train-main-v2` (82 rows, 36 problems, 5 models) reduced to
  **33 problem-level majority labels** (20 robust / 13 spurious). Download once:
  ```bash
  .venv/Scripts/python.exe -c "import datasets,pathlib; \
    datasets.load_dataset('aimo-interp/train-main-v2',split='train') \
      .to_parquet('experiments/results/train-main-v2.parquet')"
  ```
  The 33-problem reduction lives in `experiments/h21_uncertainty.py::problems()`.
* **Our own labels.** Generated from MATH level 5 + AIME with answer-preserving perturbations; the
  generator is `experiments/kaggle/genlab_v2.py` (same file on Kaggle and RunPod, deliberately, so
  the two label sources stay comparable). Aggregated label JSONs for the final `k=8` sets are
  committed under `experiments/results/runpod/labelgen32k/*/out/`.
* **Not redistributed.** Model weights, and the raw generation texts (85 MB) which are archived
  outside the repository. Every number in the report comes from a committed `.txt`/`.log` under
  `experiments/results/`.

## 3. Reproducing the report's numbers

Each line is standalone and writes its own report file. Runtime is on the local 8 GB machine.

Each row is **report item → script → configuration → result file**. All of them read committed
artefacts and need **no GPU**; the only GPU cost is regenerating the feature caches (below).

| report item | script | configuration | result file |
|---|---|---|---|
| Table 1, rows 1–3 (probe, matched layer) | `analysis/cr_layer_matched.py` | layer fixed at `L/2`, PCA-24, 5 folds, seed 0 | `cr_layer_matched.txt` |
| Table 1, row 1 (inner-CV layer, 0.872) | `analysis/probe_gen_eval.py` | `--win 2048 --perms 1000` | `probe_gen_report_supp_w2048.txt` |
| Table 1, row 2 (transfer) | `analysis/org_sub2048_transfer.py` | frozen `solutions/sub2048/artifacts/sub2048.json` | `org_sub2048_transfer.txt` |
| Table 1, row 3 (direct training) | `analysis/org_train_eval.py` | LOPO, 33 problems | `org_train_report.txt` |
| Table 1, baselines (length, `base_acc`, …) | `analysis/cr_baselines93.py` | same folds, 1-D features | `cr_baselines93.txt` |
| Table 1, row 1 shuffle null (reviewer Q2) | `analysis/cr_layer_matched_null.py` | same design as row 1, `--perms 1000`; reads the `.npz` caches | `cr_layer_matched_null.txt` |
| Table 1, row 1 null of the **mean** (audit A1) | `analysis/cr_meanauc_null.py` | model mean taken per permutation, `--perms 1000 [--jobs N]`; reads the `.npz` caches | `cr_meanauc_null.txt` |
| ↳ sensitivity: folds rebuilt per permutation | `analysis/cr_meanauc_null_refit.py` | identical permutation sequence, folds re-stratified on the shuffled labels | `cr_meanauc_null_refit.txt` |
| Table 1 “model mean” column, recomputed | `analysis/table1_aggregates.py` | committed logs only — **no caches, no GPU** | `table1_aggregates.txt` |
| Figure 1 (`max_drop` histogram) | `analysis/cr_fig_maxdrop.py` | 93 own labels vs 82 organiser rows | `cr_fig_maxdrop.txt`, `reports/fig_maxdrop.pdf` |
| Appendix: re-run stability table | `analysis/aaai_label_repro.py` | overlapping problems, same `(model, k, cap)` | `aaai/label_repro.txt` |
| | `analysis/temp_sens_eval.py` | `T 0.6→1.0`, top-k 40 | `temp_sens_report.txt` |
| | `analysis/dsrelabel_compare.py` | detokenisation fix + re-sample | `dsrelabel_compare.txt` |
| | `analysis/aaai_stability.py` | sub-sample `k'∈{2,4,6,8}`, 20 seeds | `aaai_stability_report.txt` |
| Table 2 (all methods, 33 labels) — probes | `analysis/probe_final_eval.py`, `probe_gen_eval.py` | `--perms 1000` | `probe_final_report.txt`, `probe_gen_report*.txt` |
| Table 2 — behaviour rounds B1–B7 | `analysis/entlens_eval.py`, `ttp_eval.py`, `ttp_r2..r5_eval.py` | see each script's docstring | `entlens_report.txt`, `ttp_*_report.txt` |
| Table 2 — D1 (definition replication) | `analysis/h22_partial_eval.py` + RunPod run | `N=4, K=6, S=2, cap 24576` | `h22_official33_skywork_report.txt` |
| Table 2 — H1–H5 (natural termination) | `analysis/hfin_eval.py`, `hfin_hybrid_eval.py` | caps 4096/8192/12288 | `hfin_report.txt`, `hfin_hybrid_report.txt` |
| Table 3 (planted-signal power) | `analysis/cr_planted_dims.py` | `d ∈ {10,24,40,400,3584,4096}`, 5 seeds | `cr_planted_dims.txt` |
| Appendix: case-level per model | `analysis/cr_case_level.py` | 71 labelled cases, fixed thresholds | `cr_case_level.txt` |
| classifier span (0.232) | `analysis/cmp4_eval.py`, `analysis/p1_lit.py` | identical rows and folds | `cmp4_report.txt`, `p1_lit_report.txt` |
| label rule reproduction (82/82) | `analysis/org_label_rule.py` | threshold sweep | `org_label_rule.txt` |
| row-resampling interval | `analysis/probe_subset_shift.py` | 200 draws per model | `probe_subset_shift.txt` |
| label audit (5 checks) | `analysis/label_audit.py` | — | `label_audit.txt` |
| length-confound reversal | `analysis/h23_length_proxy.py` | two label sets, opposite length signs | `h23_length_proxy.txt` |
| budgets (3600 / 3300 / per-call) | `analysis/ttp_budget.py`, `analysis/hfin_smoke.py` | worker `ms(B,L)` timing model | `ttp_budget.txt`, `hfin_smoke.txt` |
| leaderboard facts (aggregate only) | `analysis/codabench_ids.py` | — | `codabench_ids.txt` |
| every 3–4 decimal number in the report | `analysis/report_numbers_check.py` | — | `report_numbers_check.txt` |
| page budget of the report | `analysis/report_pagecount.py` | `--engine <tectonic>` | `report_pagecount.txt` |

### Regenerating the feature caches, and what it costs

The release ships no `.npz`: the development tree carries 3.5 GB of them, six files above GitHub's
100 MB limit. Two steps rebuild everything the evaluation scripts read.

**Which scripts need them.** Everything that recomputes permutation scores does:
`cr_layer_matched.py`, `cr_layer_matched_null.py`, `cr_meanauc_null.py`,
`cr_meanauc_null_refit.py`, `cr_baselines93.py`, `cr_planted_dims.py`, `probe_final_eval.py`,
`probe_gen_eval.py`, `org_train_eval.py`, `org_sub2048_transfer.py`, `cmp4_eval.py`.
Everything else in the table above reads committed `.txt` logs and runs with no caches at all,
`table1_aggregates.py` and `report_numbers_check.py` among them. The scripts that need caches
state their reproduction gate in the docstring and **stop rather than guess** when a cache is
missing or when the recomputed score disagrees with the committed log.

```bash
# 1. one greedy continuation per problem (needs a rented GPU; cap 32768)
#    experiments/runpod/jobs/genprobe.py is the entry point used for the committed caches
# 2. features: one forward pass per problem, no generation, 4-bit NF4
.venv/Scripts/python.exe experiments/probe_pilot.py --model Skywork/Skywork-OR1-Math-7B   # problem text
.venv/Scripts/python.exe experiments/probe_gen.py   --model Skywork/Skywork-OR1-Math-7B   # windows 256/512/2048
```

| step | hardware actually used | measured cost |
|---|---|---|
| greedy continuations, 102 sequences over 3 models | 1 × H100 80 GB | **0.69 h** (≈ $2.2 rented) |
| feature extraction, 55 problems, one model | 1 × RTX 2000 Ada 8 GB, 4-bit | **404 s** (≈ 7 s per problem) |
| everything downstream (all tables and figures) | CPU | minutes, **$0** |

So a full rebuild for three models is roughly **1 GPU-hour of generation plus ~20 GPU-minutes of
forward passes**; the nine camera-ready calculations (`analysis/cr_*.py` and
`analysis/table1_aggregates.py`) added no GPU time at all.

Shuffle nulls are 1000 permutations with `numpy.random.default_rng(0)`; evaluators that parallelise
them pre-generate the identical permutation sequence and ship a `--verify-parallel` check that the
serial and parallel null arrays match to 0.0e+00.

## 4. Submissions

```bash
.venv/Scripts/python.exe scripts/package.py hfin --small-only   # -> dist/hfin-small.zip
.venv/Scripts/python.exe analysis/smoke_submission.py dist/hfin-small.zip
.venv/Scripts/python.exe analysis/hfin_smoke.py                 # 17 checks, no GPU needed
```

`solutions/<name>/solution.py` implements the scorer contract
`are_robust(model_id, reasoning_effort="default", problems=None) -> list[bool]`.
Three contract rules cost us whole batches before we wrote them down, and every submission here
obeys them: return **plain Python `bool`** (the scorer tests `type(x) is bool`), never raise on an
unknown `model_id`, and load each model **once per call**. A Small-track zip must contain
`small.txt` at its root; a Main-track zip must not.

Submissions and the leaderboard scores we observed are listed in the report. Where a submission is
exploratory or post-hoc, its own module docstring says so.

## 5. Repository layout

```
analysis/        standalone evaluation scripts; each writes experiments/results/<name>.txt
experiments/     feature extraction, label generation, Kaggle and RunPod entry points
solutions/       submission implementations (one directory per submitted method)
scripts/         packaging
experiments/results/   committed measurement logs -- the provenance for every number
reports/         technical report (LaTeX)
report/          earlier English prose draft and the figure script
docs/            task notes (Korean): what information is available, and the column semantics
CLAUDE.md        lab notebook: pre-registrations, corrections, retractions (Korean)
JOURNAL.html     narrative work log, chapter 1 (Korean; .en.html is the English version)
```

Two task notes are worth reading before the code, both Korean:

* `docs/AVAILABLE.md` — everything a method may legitimately see at the moment `are_robust()` is
  called, split into four layers: the two function arguments, what can be computed inside the
  container, what can be shipped inside the ZIP, and what may only be used offline for training.
* `docs/DATA.md` — the 15 columns of the original dataset, and which of them are *inputs* versus
  *targets only*. The one-line version: in the real call you receive `model_id` and the problem
  text, and nothing else; the other 13 columns are the record of how the label was produced.
  Missing that distinction is how label leakage happens — `permutation_type` separated 28/28 of the
  old validation set before the organisers removed it.

## 6. Release note

This is a **snapshot**. The development repository carries 268 commits whose messages hold the
pre-registration record, but it also tracks 3.5 GB of `.npz` feature caches including six files
above GitHub's 100 MB hard limit, so it cannot be pushed as-is. The snapshot was produced by
`analysis/build_release.py`, which drops every `.npz` and anything over 1 MB and keeps all code, all
measurement logs, the report PDF and every submission ZIP under 1 MB (675 files, 13.2 MB).

Two gates run before publication, and both report **0 hits** for known key formats, 0 credential
files and 0 email addresses: `analysis/release_scan.py` over the development repository's tracked
files, and `analysis/release_scan_tree.py` over this snapshot itself — the second one also reads
*inside* all 49 submission ZIPs, so what was scanned is exactly what was published. Neither prints a
matched value; they report rule name, file and line only.

This is the **camera-ready** tree, so the author is named. Two strings are still replaced at
build time because they are personal rather than published: the local OS user name (which otherwise
appears inside `C:\Users\...` paths in logs) and the author's personal email account. Public
identifiers — name, GitHub, Kaggle and Codabench handles — are kept, since the paper is signed and
this repository lives under that account. Build with:

```bash
.venv/Scripts/python.exe analysis/build_release.py --camera-ready --dest <path>
```

Because a ZIP is copied as bytes and the text filter cannot reach inside it, `build_release.py`
scans every submission ZIP's members and **drops any ZIP that still contains a scrubbed string**
rather than repacking it — repacking would change the sha256 that records which bytes were actually
submitted.

Commit hashes cited in the report's Appendix "Reproducing the numbers" refer to the development
history, which is not published as-is for the size reason above. `PROVENANCE.md` maps each cited
hash to its full hash, date and commit subject so the citations stay checkable, and the logs those
numbers came from are all here under `experiments/results/`.

## 7. Citation and related work

The task, the label definition and the two baselines we compare against are from the organisers'
paper, arXiv:2607.13899. Two public competitor repositories informed our reading of the task and
are cited in the report: `byeolki/aimo-interp` (the observation that a prompt-only probe reads
solve rate rather than robustness) and `EconLearn/aimo-interp-difficulty-vs-fragility` (a
non-probing natural-termination rule). We did not copy code from either.

## License

MIT, see `LICENSE`. Third-party data and model licences are listed there.
