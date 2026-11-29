r"""표 2(22행)의 **행 높이만** 줄인다 — 내용은 한 글자도 바뀌지 않는다.

초과량이 281자인데, 산문을 더 깎는 대신 레이아웃으로 비우는 게 낫다. `arraystretch` 를 0.88 로
두면 22행 × 0.12행 ≈ 2.6행이 줄어 쪽 경계가 넘어간다. 숫자·문장·열 구성은 그대로다.
"""
from __future__ import annotations

import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"
BS = chr(92)

HEAD = BS + "begin{tabular}{llrrc}"
OPEN = ("{" + BS + "renewcommand{" + BS + "arraystretch}{0.88}%  22행 표의 행 높이만 줄인다 "
        "— 내용 불변\n")
END = BS + "end{tabular}"


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    if "arraystretch}{0.88}" in t:
        print("이미 적용돼 있다 (멱등)")
        return 0
    if t.count(HEAD) != 1:
        raise SystemExit("표 2 머리 일치 %d 건" % t.count(HEAD))
    i = t.index(HEAD)
    j = t.index(END, i) + len(END)
    t = t[:i] + OPEN + t[i:j] + "}" + t[j:]
    TEX.write_text(t, encoding="utf-8")
    print("OK   표 2 행 높이 0.88 (내용 불변)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
