r"""최종 수정 1번 — 폴드 재생성 민감도를 Supporting detail 에 한 문장으로 넣는다.

측정 결과가 **비슷하다**(모델평균 널 95% 선 0.648 -> 0.674, 길이잔차 0.632 -> 0.657, 판정 동일)
→ 지시대로 조건부 문구를 붙이는 쪽이 아니라 **한 문장 추가** 쪽을 택한다.
DeepSeek 정상 섞기 35회차 한계는 그 문단에 이미 적혀 있고, 이 문장이 그것을 대체하지 않는다는
점을 함께 적는다(지시: 어느 쪽이든 그 한계를 그대로 적어라).
"""
from __future__ import annotations

import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"
BS = chr(92)

ANCHOR = ("The cleanest reading is the one the table states: the single model whose null is "
          "untouched by\nthis (Olmo, 10 spurious) does " + BS + "emph{not} clear it,")

ADD = (
    "Re-running the whole null with the\n"
    "problem-level folds \\emph{re-stratified on each permuted label vector} --- which removes the\n"
    "degeneracy by construction, since stratification then puts both classes in every fold ---\n"
    "widens the band a little and changes nothing else: the mean's 95th percentile moves from\n"
    "$0.648$ to $\\mathbf{0.674}$ and the length-residual line from $0.632$ to $\\mathbf{0.657}$, with\n"
    "both one-sided $p$ unchanged at $0.001$ and $0.002$ (per model $[0.18, 0.88]$, $[0.23, 0.78]$,\n"
    "$[0.14, 0.94]$). That is a sensitivity check, not a replacement for the count above: DeepSeek\n"
    "still contributes only 3 spurious problems, and the fixed-fold comparison it supports rests on\n"
    "35 clean draws.\n"
    "\\cmt{REFITHASH}{\\texttt{cr\\_meanauc\\_null\\_refit.txt}}\n"
)


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    if "cr\\_meanauc\\_null\\_refit.txt" in t:
        print("이미 있다 (멱등)")
        return 0
    if t.count(ANCHOR) != 1:
        raise SystemExit("앵커 일치 %d 건" % t.count(ANCHOR))
    #  '35 clean draws' 가 이미 그 문단에 있는지 확인한다(지시: 그 한계를 그대로 적어라)
    if "35 clean draws" not in t:
        raise SystemExit("기존 '35 clean draws' 한계 문장이 없다 — 지우지 말아야 할 것이 사라졌다")
    n0 = len(t)
    t = t.replace(ANCHOR, ADD + ANCHOR, 1)
    TEX.write_text(t, encoding="utf-8")
    print("OK   한 문장 추가 · %d -> %d 자 (%+d)" % (n0, len(t), len(t) - n0))
    print("남은 할 일: REFITHASH 를 커밋 해시로 바꾼다")
    return 0


if __name__ == "__main__":
    sys.exit(main())
