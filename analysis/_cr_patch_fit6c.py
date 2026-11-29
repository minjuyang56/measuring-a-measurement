r"""6쪽 복귀 4차 — 순으로 594자를 비운다.

앞선 세 번은 **더한 양과 뺀 양이 비슷해 순 변화가 0** 이었다(그래서 초과량이 594자로 세 번
똑같이 나왔다). 이번에는 더하지 않고 **빼기만** 한다: §6 의 '충실 재현' 수치와 §6 첫 문단의
부연을 부록으로 옮기고, 초록에서 4단어를 줄인다.
게이트: 파일 전체의 소수 숫자 집합 불변.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"
NUM = re.compile(r"\d\.\d{3,4}")

MOVES: list[tuple[str, str, str]] = [
    # §6 — 충실 재현 수치를 부록으로 (결론 한 줄만 남긴다)
    ("Implementing the definition faithfully ($N{=}4$, $K{=}6$\n"
     "answer-preserving perturbations, majority rule, cap 24576) reaches AUC $0.673$ inside its null, and a\n"
     "reduced $K{=}2$ rename-only version of itself reaches $0.675$ --- perturbation diversity moved the\n"
     "AUC by $0.002$, so faithfulness was not the missing piece (\\emph{Supporting detail} section).",
     "Implementing the definition faithfully does not help either, and perturbation diversity is not\n"
     "the missing piece (\\emph{Supporting detail}).",
     "\\textbf{Faithful replication of the label definition (\\S\\ref{sec:acting}).} With $N{=}4$, $K{=}6$\n"
     "answer-preserving perturbations, the majority rule and cap 24576 it reaches AUC $0.673$, inside\n"
     "its null; a reduced $K{=}2$ rename-only version of itself reaches $0.675$. Perturbation\n"
     "diversity moved the AUC by $0.002$, so faithfulness was not the missing piece.\n"),
    # §6 첫 문단의 부연
    ("Lacking gold answers, every\n"
     "earlier test-time replication --- ours included --- scored ``did the answer change'' instead of ``did\n"
     "the model get it wrong''. On those same 19 problems the substitute reports $0.842$ where gold reports\n"
     "$0.175$: a $\\mathbf{4.8\\times}$ overestimate, because a consistently wrong model has a stable\n"
     "majority answer.",
     "Lacking gold answers, every earlier test-time\n"
     "replication --- ours included --- scored ``did the answer change'' instead of ``did the model get\n"
     "it wrong''. On those same 19 problems the substitute reports $0.842$ where gold reports $0.175$:\n"
     "a $\\mathbf{4.8\\times}$ overestimate.", ""),
    # 초록 −4단어
    ("A mid-generation probe reaches AUC $0.850$ on 93 labels we generated and\n"
     "$0.573$--$0.610$ on theirs, same features and path, at a window picked after seeing three\n"
     "(the pre-registered one gives $0.619$ and clears nothing).",
     "A mid-generation probe reaches AUC $0.850$ on 93 labels we generated and $0.573$--$0.610$ on\n"
     "theirs, same path, at a window picked after seeing three (the pre-registered one gives $0.619$\n"
     "and clears nothing).", ""),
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
    print("OK   %d항목(이동 %d) · 숫자 보존 %d개" % (len(MOVES), len(moved), len(before)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
