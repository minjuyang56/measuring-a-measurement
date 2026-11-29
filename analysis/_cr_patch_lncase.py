r"""사례 단위 부록(App. E)에 줄 라벨 하나 추가 — 조건별로 빠짐없이 줄 번호를 대려면 필요하다."""
from __future__ import annotations

import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"
OLD = "Table~\\ref{tab:honest} is problem-level. The grader scores \\emph{cases}, so we give the same"
NEW = ("Table~\\ref{tab:honest} is problem-level.\\linelabel{ln:case} The grader scores \\emph{cases}, "
       "so we give the same")


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    if "ln:case" in t:
        print("이미 있다 (멱등)")
        return 0
    if t.count(OLD) != 1:
        raise SystemExit("앵커 일치 %d 건" % t.count(OLD))
    TEX.write_text(t.replace(OLD, NEW, 1), encoding="utf-8")
    print("OK   ln:case 추가")
    return 0


if __name__ == "__main__":
    sys.exit(main())
