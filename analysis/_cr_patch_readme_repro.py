r"""README 재현 표에 camera-ready 신규 4개를 넣는다 (지휘 항목 3).

빠져 있던 것: 리포트가 이름을 대는 네 스크립트·로그가 재현 표에 없어서, README 만 읽으면
그 수를 어떻게 다시 내는지 알 수 없었다. 네 개 중 셋은 **특징 캐시(.npz)를 읽는다** —
캐시 재생성 절에 그 의존성을 명시한다(없으면 '재현 가능' 이 거짓이 된다).
`table1_aggregates.py` 만 커밋된 로그만 읽어서 캐시가 필요 없다.
'camera-ready 계산 5개' 라는 수도 실제 개수(9)로 고친다.
"""
from __future__ import annotations

import sys
from pathlib import Path

RM = Path(__file__).resolve().parents[1] / "README.md"

ANCHOR_ROW = (
    "| Table 1, baselines (length, `base_acc`, …) | `analysis/cr_baselines93.py` "
    "| same folds, 1-D features | `cr_baselines93.txt` |\n"
)

NEW_ROWS = (
    "| Table 1, row 1 shuffle null (reviewer Q2) | `analysis/cr_layer_matched_null.py` "
    "| same design as row 1, `--perms 1000`; reads the `.npz` caches | `cr_layer_matched_null.txt` |\n"
    "| Table 1, row 1 null of the **mean** (audit A1) | `analysis/cr_meanauc_null.py` "
    "| model mean taken per permutation, `--perms 1000 [--jobs N]`; reads the `.npz` caches "
    "| `cr_meanauc_null.txt` |\n"
    "| ↳ sensitivity: folds rebuilt per permutation | `analysis/cr_meanauc_null_refit.py` "
    "| identical permutation sequence, folds re-stratified on the shuffled labels "
    "| `cr_meanauc_null_refit.txt` |\n"
    "| Table 1 “model mean” column, recomputed | `analysis/table1_aggregates.py` "
    "| committed logs only — **no caches, no GPU** | `table1_aggregates.txt` |\n"
)

CACHE_NOTE_OLD = (
    "The release ships no `.npz`: the development tree carries 3.5 GB of them, six files above "
    "GitHub's\n100 MB limit. Two steps rebuild everything the evaluation scripts read.\n"
)
CACHE_NOTE_NEW = (
    "The release ships no `.npz`: the development tree carries 3.5 GB of them, six files above "
    "GitHub's\n100 MB limit. Two steps rebuild everything the evaluation scripts read.\n"
    "\n"
    "**Which scripts need them.** Everything that recomputes permutation scores does:\n"
    "`cr_layer_matched.py`, `cr_layer_matched_null.py`, `cr_meanauc_null.py`,\n"
    "`cr_meanauc_null_refit.py`, `cr_baselines93.py`, `cr_planted_dims.py`, `probe_final_eval.py`,\n"
    "`probe_gen_eval.py`, `org_train_eval.py`, `org_sub2048_transfer.py`, `cmp4_eval.py`.\n"
    "Everything else in the table above reads committed `.txt` logs and runs with no caches at all,\n"
    "`table1_aggregates.py` and `report_numbers_check.py` among them. The scripts that need caches\n"
    "state their reproduction gate in the docstring and **stop rather than guess** when a cache is\n"
    "missing or when the recomputed score disagrees with the committed log.\n"
)

FIVE_OLD = "the five camera-ready calculations added no GPU time at all."
FIVE_NEW = ("the nine camera-ready calculations (`analysis/cr_*.py` and\n"
            "`analysis/table1_aggregates.py`) added no GPU time at all.")

PAIRS = [
    (ANCHOR_ROW, ANCHOR_ROW + NEW_ROWS),
    (CACHE_NOTE_OLD, CACHE_NOTE_NEW),
    (FIVE_OLD, FIVE_NEW),
]


def main() -> int:
    #  README 는 CRLF 로 저장돼 있다. 줄끝을 바꾸면 무관한 diff 가 243줄 생기므로
    #  LF 로 읽어 비교·치환하고 **원래 줄끝으로 되돌려** 쓴다.
    raw = RM.read_bytes().decode("utf-8")
    crlf = "\r\n" in raw
    t = raw.replace("\r\n", "\n")
    for i, (old, new) in enumerate(PAIRS, 1):
        if t.count(old) != 1:
            raise SystemExit("항목 %d: 일치 %d 건\n  %r" % (i, t.count(old), old[:90]))
        t = t.replace(old, new, 1)
    RM.write_bytes((t.replace("\n", "\r\n") if crlf else t).encode("utf-8"))
    print("OK   README 재현 표 +4행 · 캐시 의존성 명시 · 개수 5→9")
    return 0


if __name__ == "__main__":
    sys.exit(main())
