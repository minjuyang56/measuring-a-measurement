r"""감사 D7 — 리포트가 이름 댄 스크립트·로그가 **공개 트리에 실제로 있는지** 전수 확인한다.

리포트의 재현성 부록(과 본문의 \cmt 태그)은 파일 이름을 적는다. 그 이름이 저장소에 없으면
'주최측이 리포트만으로 점수를 재현할 수 있어야 한다'는 요구가 깨진다. 이름을 눈으로 훑는
대신 세어서 확인한다.

보는 곳 둘: 개발 저장소(ROOT)와 **공개 릴리스 트리**(--release). 공개 트리는 큰 .npz 와
1MB 초과 파일을 제외하므로, 거기 없는 파일은 '리포트가 가리키는데 공개본엔 없는 것' 이다.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

BS = chr(92)
ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "reports" / "aimo_interp_report.tex"

#  \texttt{...} 안에서 파일로 보이는 것만 (확장자가 있는 것)
RX = re.compile(r"\\texttt\{([^{}]*?\.(?:py|txt|json|csv|sh|md|zip|pdf|parquet|npz))\}")

SEARCH_DIRS = ["analysis", "experiments", "experiments/results", "experiments/kaggle",
               "experiments/runpod", "experiments/runpod/jobs", "solutions", "scripts",
               "reports", "paper", "dist", "docs", "patches", "."]


def unescape(s: str) -> str:
    return s.replace("\\_", "_").replace("\\%", "%").replace("\\&", "&").replace("\\#", "#")


def find(tree: Path, name: str) -> Path | None:
    base = Path(name).name
    for d in SEARCH_DIRS:
        p = tree / d / base
        if p.exists():
            return p
    hits = list(tree.rglob(base))
    return hits[0] if hits else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="C:/side/aimo-cr-release")
    a = ap.parse_args()
    rel = Path(a.release)

    #  거짓 양성 둘을 뺀다. (a) 범주로 쓴 확장자("the .npz feature caches")는 파일명이 아니다.
    #  (b) 외부 HF 데이터셋 **안의** 경로는 우리 저장소에 있을 수 없다(본문이 그 데이터셋을 명시한다).
    EXTERNAL = {"train-00000-of-00001.parquet", "test-00000-of-00001.parquet"}
    #  긴 경로는 넘침을 막으려고 `\texttt{a/}\allowbreak\texttt{b.py}` 로 쪼개 적는다.
    #  먼저 이어 붙이지 않으면 조각("matched_null.py")을 파일명으로 오인한다.
    raw = TEX.read_text(encoding="utf-8").replace("}" + BS + "allowbreak" + BS + "texttt{", "")
    #  외부 데이터셋 경로는 접두사가 붙어 올 수 있으니 **기본 이름**으로 비교한다.
    names = sorted({unescape(m) for m in RX.findall(raw)
                    if Path(unescape(m)).name not in EXTERNAL})
    #  Path(".npz").stem 은 ".npz" 를 돌려주므로(앞점 이름은 확장자로 안 본다) 그 검사로는
    #  안 걸러진다 — 이름이 점으로 시작하면 맨 확장자다.
    names = [x for x in names if not Path(x).name.startswith(".")]
    print("리포트가 이름 댄 파일 %d개 (중복 제거)" % len(names))

    miss_dev, miss_rel = [], []
    for n in names:
        if find(ROOT, n) is None:
            miss_dev.append(n)
        if rel.exists() and find(rel, n) is None:
            miss_rel.append(n)

    print("  개발 저장소에 없음 : %d개 %s" % (len(miss_dev), miss_dev if miss_dev else ""))
    if rel.exists():
        print("  공개 릴리스에 없음 : %d개 %s" % (len(miss_rel), miss_rel if miss_rel else ""))
    else:
        print("  공개 릴리스 트리 없음: %s (건너뜀)" % rel)

    ok = not miss_dev and not miss_rel
    print("\n판정: %s" % ("전부 있다" if ok else "**빠진 파일이 있다**"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
