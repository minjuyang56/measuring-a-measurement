r"""공개 저장소 재현성 점검 — 논문이 이름 댄 파일 vs **실제 공개된 파일**.

`report_repro_check.py` 는 로컬 릴리스 트리를 본다. 그건 아직 push 되지 않았을 수 있으므로
'공개되어 있다' 를 증명하지 못한다. 이 스크립트는 **GitHub 에 실제로 있는 트리**와 대조한다.

쓰는 법:
  gh api repos/<owner>/<repo>/git/trees/<branch>?recursive=1 --jq '.tree[].path' > pub.txt
  python analysis/release_gap_report.py --published pub.txt [--tree <로컬 릴리스 트리>]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "reports" / "aimo_interp_report.tex"
BS = chr(92)
RX = re.compile(r"\\texttt\{([^{}]*?\.(?:py|txt|json|csv|sh|md|zip|pdf|parquet|npz))\}")
EXTERNAL = {"train-00000-of-00001.parquet", "test-00000-of-00001.parquet"}


def names() -> list[str]:
    raw = TEX.read_text(encoding="utf-8").replace("}" + BS + "allowbreak" + BS + "texttt{", "")
    out = {m.replace(BS + "_", "_").replace(BS + "%", "%") for m in RX.findall(raw)}
    return sorted(n for n in out
                  if not Path(n).name.startswith(".") and Path(n).name not in EXTERNAL)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--published", required=True, help="공개 트리 경로 목록(한 줄에 하나)")
    ap.add_argument("--tree", default="C:/side/aimo-cr-release")
    a = ap.parse_args()

    pub = [l.strip() for l in Path(a.published).read_text(encoding="utf-8").splitlines() if l.strip()]
    pub_base = {Path(p).name for p in pub}
    tree = Path(a.tree)

    want = names()
    print("논문이 이름 댄 파일 %d개 · 공개 트리 파일 %d개\n" % (len(want), len(pub)))

    miss_pub, miss_local = [], []
    for n in want:
        b = Path(n).name
        if b not in pub_base:
            miss_pub.append(n)
        if not list(tree.rglob(b)):
            miss_local.append(n)

    print("## 1) 공개 저장소에 **없는** 것: %d개" % len(miss_pub))
    for n in miss_pub:
        here = "로컬 릴리스 트리에 있음" if n not in miss_local else "**로컬에도 없음**"
        print("   - %-44s %s" % (n, here))
    print("\n## 2) 로컬 릴리스 트리에도 없는 것: %d개" % len(miss_local))
    for n in miss_local:
        print("   - %s" % n)
    print("\n판정: %s" % ("공개본만으로 재현 가능" if not miss_pub else
                         "**공개본에 %d개가 빠져 있다**" % len(miss_pub)))
    return 0 if not miss_pub else 1


if __name__ == "__main__":
    sys.exit(main())
