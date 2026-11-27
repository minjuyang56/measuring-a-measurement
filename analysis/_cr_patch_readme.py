r"""Camera-ready README 패치 — 메타리뷰 C1 이 요구한 항목을 채운다.

요구: 한 줄 요약 · 논문 링크 자리 · 환경 · **표/그림 -> 스크립트 -> 설정 -> 결과파일 대응표** ·
피처 캐시 재생성 명령과 **필요한 GPU 시간** · 데이터셋 **버전 고정** · 주최측 데이터 미포함 안내.
"""
from pathlib import Path

RD = Path(__file__).resolve().parents[1] / "README.md"
E = []


def sub(old, new, tag, n=1):
    E.append((old, new, tag, n))


# ---------------------------------------------------------------- 머리말: 논문 링크 자리
sub("""# AIMO Interpretability Challenge — negative results and evaluation methodology

Code and measurement logs for our NeurIPS 2026 AIMO Interpretability Challenge entry.
The technical report is `reports/aimo_interp_report.tex`.""",
    """# Measuring a measurement: self-generated labels can overestimate probe performance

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
  §3 below maps each table and figure to the script that produced it.""",
    "머리말 + 논문 링크 자리")

# ---------------------------------------------------------------- 환경: 버전 고정
sub("""Measured on Windows 11, Python 3.12, one RTX 2000 Ada Laptop (8 GB VRAM).
GPU work that did not fit locally ran on Kaggle (T4 x2) or RunPod (H100 80 GB); those entry points
are under `experiments/kaggle/` and `experiments/runpod/`.""",
    """Measured on Windows 11, **Python 3.12.7**, one **RTX 2000 Ada Laptop (8 GB VRAM)**, driver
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
can move a third decimal.""",
    "환경 버전 고정")

# ---------------------------------------------------------------- 데이터 버전 고정
sub("""* **Organisers' labels.** `aimo-interp/train-main-v2` (82 rows, 36 problems, 5 models) reduced to
  **33 problem-level majority labels** (20 robust / 13 spurious). Download once:""",
    """Dataset versions are pinned by **repository id and file path**, which is how the generators
reference them (`experiments/kaggle/genlab_v2.py`):

| what | source | file | used for |
|---|---|---|---|
| organisers' labels | HF `aimo-interp/train-main-v2` | `train` split, 82 rows | every evaluation on "the organisers' 33" |
| AIME problems | HF `AI-MO/aimo-validation-aime` | `data/train-00000-of-00001.parquet` | our own label generation |
| MATH level 5 | HF `EleutherAI/hendrycks_math` | `{subject}/test-00000-of-00001.parquet` | our own label generation |

Our problem pool excludes the organisers' problems before sampling, and the resulting overlap is
**exact-match 0, maximum 8-gram Jaccard 0.000** (`analysis/source_leak_audit.py`).

* **Organisers' labels.** `aimo-interp/train-main-v2` (82 rows, 36 problems, 5 models) reduced to
  **33 problem-level majority labels** (20 robust / 13 spurious). Download once:""",
    "데이터셋 버전 고정 표")

# ---------------------------------------------------------------- 대응표 교체
sub("""| Report item | Command | Output | Cost |
|---|---|---|---|
| Table 1 — same features, two label sources | `analysis/probe_gen_eval.py --win 2048` | `probe_gen_report*.txt` | $0, minutes |
| | `analysis/org_sub2048_transfer.py` | `org_sub2048_transfer.txt` | $0 |
| | `analysis/org_train_eval.py` | `org_train_report.txt` | $0, ~20 min |
| Table 2 — four classifiers | `analysis/cmp4_eval.py` | `cmp4_report.txt` | $0, ~20 min |
| Lesson (a) length control | `analysis/length_confound.py`, `analysis/h23_length_proxy.py` | `h23_length_proxy.txt` | $0 |
| Lesson (b) label instability | `analysis/temp_sens_eval.py`, `analysis/label_cross_model.py` | `temp_sens_report.txt` | $0 |
| Lesson (c) multivariate misread | `analysis/entlens_eval.py --perms 1000`, `analysis/flipent_eval.py` | `entlens_report.txt`, `flipent_report.txt` | $0 |
| Power / resolution ceiling | `analysis/power_33.py`, `analysis/probe_subset_shift.py`, `analysis/label_audit.py` | `probe_subset_shift.txt`, `label_audit.txt` | $0 |
| H-FIN natural termination | `analysis/hfin_eval.py` then `analysis/hfin_hybrid_eval.py` | `hfin_report.txt`, `hfin_hybrid_report.txt` | $0 |
| Leaderboard facts (aggregate only) | `analysis/codabench_ids.py` | `codabench_ids.txt` | $0 |""",
    """Each row is **report item → script → configuration → result file**. All of them read committed
artefacts and need **no GPU**; the only GPU cost is regenerating the feature caches (below).

| report item | script | configuration | result file |
|---|---|---|---|
| Table 1, rows 1–3 (probe, matched layer) | `analysis/cr_layer_matched.py` | layer fixed at `L/2`, PCA-24, 5 folds, seed 0 | `cr_layer_matched.txt` |
| Table 1, row 1 (inner-CV layer, 0.872) | `analysis/probe_gen_eval.py` | `--win 2048 --perms 1000` | `probe_gen_report_supp_w2048.txt` |
| Table 1, row 2 (transfer) | `analysis/org_sub2048_transfer.py` | frozen `solutions/sub2048/artifacts/sub2048.json` | `org_sub2048_transfer.txt` |
| Table 1, row 3 (direct training) | `analysis/org_train_eval.py` | LOPO, 33 problems | `org_train_report.txt` |
| Table 1, baselines (length, `base_acc`, …) | `analysis/cr_baselines93.py` | same folds, 1-D features | `cr_baselines93.txt` |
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
| page budget of the report | `analysis/report_pagecount.py` | `--engine <tectonic>` | `report_pagecount.txt` |""",
    "대응표 교체")

# ---------------------------------------------------------------- GPU 시간
sub("""All of the above read committed artefacts and need **no GPU**, except the feature extractions they
depend on. To regenerate features from scratch:

```bash
# problem-text features (Table "before solving")
.venv/Scripts/python.exe experiments/probe_pilot.py  --model Skywork/Skywork-OR1-Math-7B
# mid-generation features, window 256/512/2048 in one pass
.venv/Scripts/python.exe experiments/probe_gen.py    --model Skywork/Skywork-OR1-Math-7B
```""",
    """### Regenerating the feature caches, and what it costs

The release ships no `.npz`: the development tree carries 3.5 GB of them, six files above GitHub's
100 MB limit. Two steps rebuild everything the evaluation scripts read.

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
forward passes**; the five camera-ready calculations added no GPU time at all.""",
    "GPU 시간")

# ---------------------------------------------------------------- 릴리스 노트: 익명 -> 공개
sub("""This tree is **anonymized for review**: author name, GitHub/Kaggle/Codabench handles and the local
OS user name are replaced by `[author-*]` / `[user]` tokens at build time (226 substitutions; the
development repository keeps the originals as its own record). Because a ZIP is copied as bytes and
the filter cannot reach inside it, `build_release.py` scans every submission ZIP's members and
**drops any ZIP that still contains an identity string** rather than repacking it — repacking would
change the sha256 that records which bytes were actually submitted. One ZIP
(`dist/flipent-small.zip`) is excluded for that reason; its source is present and anonymized under
`solutions/flipent/`.""",
    """This is the **camera-ready** tree, so the author is named. Two strings are still replaced at
build time because they are personal rather than published: the local OS user name (which otherwise
appears inside `C:\\Users\\...` paths in logs) and the author's personal email account. Public
identifiers — name, GitHub, Kaggle and Codabench handles — are kept, since the paper is signed and
this repository lives under that account. Build with:

```bash
.venv/Scripts/python.exe analysis/build_release.py --camera-ready --dest <path>
```

Because a ZIP is copied as bytes and the text filter cannot reach inside it, `build_release.py`
scans every submission ZIP's members and **drops any ZIP that still contains a scrubbed string**
rather than repacking it — repacking would change the sha256 that records which bytes were actually
submitted.""",
    "릴리스 노트 camera-ready")

sub("""Commit hashes cited in the report refer to the private development history and do not resolve here.
`PROVENANCE.md` maps each cited hash to its full hash, date and commit subject so the citations stay
checkable; the logs those numbers came from are all in `experiments/results/`.""",
    """Commit hashes cited in the report's Appendix "Reproducing the numbers" refer to the development
history, which is not published as-is for the size reason above. `PROVENANCE.md` maps each cited
hash to its full hash, date and commit subject so the citations stay checkable, and the logs those
numbers came from are all here under `experiments/results/`.""",
    "커밋 해시 안내")


def main():
    t = RD.read_text(encoding="utf-8")
    for old, new, tag, n in E:
        c = t.count(old)
        if c != n:
            raise SystemExit(f"[FAIL] '{tag}' 가 {c}회 매칭 ({n}회여야 한다)")
        t = t.replace(old, new)
        print(f"  OK  {tag}")
    RD.write_text(t, encoding="utf-8")
    print(f"\n{len(E)}개 치환 완료 -> {RD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
