r"""공식 양식 3차 — 남은 505자. 상세만 부록으로, 결과는 그대로.

같은 게이트: 파일 전체의 소수 숫자 집합 불변.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"
NUM = re.compile(r"\d\.\d{3,4}")

MOVES: list[tuple[str, str, str]] = [
    # §3 의 '93 vs 88' 설명 — 리뷰어 질문의 답이라 지우지 않고 부록으로 옮긴다
    ("\\paragraph{Two label counts appear below and they are different sets.} The \\textbf{93} are the\n"
     "$k{=}8$ three-model set behind every probe number here (Skywork 30, Olmo 31, DeepSeek 32); the\n"
     "\\textbf{88} in \\S\\ref{sec:checkpoints} are an older single-model $k{=}4$ set with only\n"
     "\\textbf{69 distinct problems}. Table~\\ref{tab:resolution} never uses the 88.\n\n",
     "",
     "\\textbf{Two label counts, and they are different sets (\\S\\ref{sec:resolution}).} The "
     "\\textbf{93} are\nthe $k{=}8$ three-model set behind every probe number in this report "
     "(Skywork 30, Olmo 31,\nDeepSeek 32); the \\textbf{88} in \\S\\ref{sec:checkpoints} are an older "
     "single-model $k{=}4$ set\nwith only \\textbf{69 distinct problems}. "
     "Table~\\ref{tab:resolution} never uses the 88.\n"),
    # §4(c) 기제 설명 압축 (수치는 그대로)
    ("The $0.123$ is what\n"
     "a three-parameter fit does to 33 rows when it latches onto the wrong direction, and the strongest\n"
     "regularisation in the grid was selected in 27 of 33 folds without preventing it.",
     "The $0.123$ is what a three-parameter fit does to 33 rows when it\n"
     "latches onto the wrong direction; the strongest regularisation in the grid was selected in 27 of\n"
     "33 folds without preventing it.", ""),
]

APPX_ANCHOR = "\\paragraph{The first row's own shuffle null, and a test we first got wrong.}"


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    before = set(NUM.findall(t))
    moved = []
    for i, (old, keep, appx) in enumerate(MOVES, 1):
        if t.count(old) != 1:
            raise SystemExit("항목 %d: 일치 %d 건\n  %r" % (i, t.count(old), old[:90]))
        t = t.replace(old, keep, 1)
        if appx:
            moved.append(appx)
    if moved:
        if t.count(APPX_ANCHOR) != 1:
            raise SystemExit("부록 앵커 일치 %d 건" % t.count(APPX_ANCHOR))
        t = t.replace(APPX_ANCHOR, "\n".join(moved) + "\n\n" + APPX_ANCHOR, 1)
    lost = before - set(NUM.findall(t))
    if lost:
        raise SystemExit("숫자가 사라졌다: %s" % sorted(lost))
    TEX.write_text(t, encoding="utf-8")
    print("OK   %d항목(이동 %d) · 숫자 집합 보존 (%d개, 손실 0)" % (len(MOVES), len(moved), len(before)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
