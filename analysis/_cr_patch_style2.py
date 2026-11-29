r"""공식 양식 2차 — 남은 1,137자. 상세만 부록으로, 결과는 그대로.

같은 게이트: **파일 전체의 소수 숫자 집합 불변**. 덤으로 내 C5 패치가 같은 구절
("planted in one feature dimension")을 한 문장에 두 번 넣은 것을 고친다.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"
NUM = re.compile(r"\d\.\d{3,4}")

#  (뺄 것, 본문에 남길 것, 부록으로 옮길 것 — 빈 문자열이면 이동 없이 압축)
MOVES: list[tuple[str, str, str]] = [
    # C5 중복 제거 + 문장 압축
    ("Appendix~\\ref{app:power} makes it concrete: with a signal of known size planted in one feature\n"
     "dimension and pushed through the real evaluation path, the pipeline recovers $0.696$ from a\n"
     "$20\\sigma$ signal planted in a single feature dimension at $d{=}400$ and only $0.53 \\pm 0.09$ at\n"
     "$d{=}3584$--$4096$, which is the\n"
     "dimensionality our features actually have.",
     "Appendix~\\ref{app:power} makes it concrete: a $20\\sigma$ signal planted in one feature dimension\n"
     "and pushed through the real evaluation path is recovered at $0.696$ for $d{=}400$ but only\n"
     "$0.53 \\pm 0.09$ at $d{=}3584$--$4096$, the dimensionality our features actually have.", ""),
    # §5 길이 규칙의 교정 설명
    ("Our submitted length rule therefore rests on\n"
     "calibration, not ranking: it scores $-\\log(\\text{words})$ and fixes the threshold so the predicted\n"
     "True rate equals the label prior $20/33$. It loads no model and generates no tokens, so the failure\n"
     "modes that voided our generation-based submissions cannot occur (Appendix~\\ref{app:subs}).",
     "Our submitted length rule therefore rests on\n"
     "calibration rather than ranking (Appendix~\\ref{app:subs}).",
     "\\textbf{How the submitted length rule is calibrated (\\S\\ref{sec:power}).} It scores\n"
     "$-\\log(\\text{words})$ and fixes the threshold so the predicted True rate equals the label prior\n"
     "$20/33$. It loads no model and generates no tokens, so the failure modes that voided our\n"
     "generation-based submissions cannot occur.\n"),
    # §4(c) 라벨 감사 항목 목록
    ("A five-check label audit (dtype, both sign conventions, text alignment,\n"
     "$\\rho(\\texttt{is\\_robust}, \\texttt{max\\_drop})$, end-to-end planted label) passed, so the reversals\n"
     "are not bookkeeping (\\emph{Supporting detail}).",
     "A five-check label audit passed, so the reversals are not\n"
     "bookkeeping (\\emph{Supporting detail}).",
     "\\textbf{The five label checks (\\S\\ref{sec:checkpoints}c).} Dtype, both sign conventions, text\n"
     "alignment, $\\rho(\\texttt{is\\_robust}, \\texttt{max\\_drop})$ and an end-to-end planted label.\n"),
    # §2 예산 분배 상세
    ("Our submissions self-impose a soft cap of \\textbf{3300\\,s} so that a timing\n"
     "mis-estimate degrades to a fallback instead of voiding the run, and divide it by the number of calls\n"
     "that generate: $3300/4 = 825$\\,s per call on the small track, $\\approx 1650$\\,s when only two models\n"
     "generate.",
     "Our submissions self-impose a soft cap of \\textbf{3300\\,s} and divide it\n"
     "by the number of generating calls (\\emph{Supporting detail}).",
     "\\textbf{How the soft cap is divided (\\S\\ref{sec:setup}).} The 3300\\,s cap exists so that a timing\n"
     "mis-estimate degrades to a fallback instead of voiding the run; it is divided by the number of\n"
     "calls that generate, giving $3300/4 = 825$\\,s per call on the small track and $\\approx 1650$\\,s\n"
     "when only two models generate.\n"),
    # §3 길이의 방향 상세
    ("Length is weak here but\n"
     "not uninformative: as a raw ranking against $\\log(\\text{words})$ it scores $0.332$, $0.431$ and\n"
     "$0.207$, i.e.\\ \\emph{shorter is robust} in all three (robust problems average 43--51 words\n"
     "against 64--83), the same direction as on the organisers' 33. The probe clears it regardless.",
     "The probe clears it regardless, and the\n"
     "\\emph{Supporting detail} section gives length's own direction on these labels.",
     "\\textbf{Length's direction on our 93 (\\S\\ref{sec:resolution}).} As a raw ranking against\n"
     "$\\log(\\text{words})$ it scores $0.332$, $0.431$ and $0.207$, i.e.\\ \\emph{shorter is robust} in\n"
     "all three (robust problems average 43--51 words against 64--83), the same direction as on the\n"
     "organisers' 33.\n"),
    # §3 왜 그 검사가 중요한지 — 압축
    ("the check matters because a length confound is exactly what\n"
     "destroyed our first probe (\\S\\ref{sec:checkpoints}a) and because \\texttt{base\\_acc} is the left-hand\n"
     "term of the label statistic and therefore the most direct leak available.",
     "the check matters because a length confound destroyed our\n"
     "first probe (\\S\\ref{sec:checkpoints}a) and \\texttt{base\\_acc} is the label statistic's left-hand\n"
     "term, the most direct leak available.", ""),
    # §4(b) 포인터 압축
    ("We separate the two cases and give both denominators\n"
     "(Appendix~\\ref{app:stability} collects them in one table).",
     "Both denominators are in Appendix~\\ref{app:stability}.", ""),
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
        block = "\n".join(moved) + "\n"
        if t.count(APPX_ANCHOR) != 1:
            raise SystemExit("부록 앵커 일치 %d 건" % t.count(APPX_ANCHOR))
        t = t.replace(APPX_ANCHOR, block + "\n" + APPX_ANCHOR, 1)
    lost = before - set(NUM.findall(t))
    if lost:
        raise SystemExit("숫자가 사라졌다: %s" % sorted(lost))
    TEX.write_text(t, encoding="utf-8")
    print("OK   %d항목(이동 %d) · 숫자 집합 보존 (%d개, 손실 0)" % (len(MOVES), len(moved), len(before)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
