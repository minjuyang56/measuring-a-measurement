r"""6쪽 복귀 마지막 — §5 의 긴 괄호를 부록 H 로 옮긴다 (실측 초과 414자).

지시문 1.4('괄호 안이 한 줄 넘으면 빼라')에 걸리는 바로 그 문장이다. 임계값 $-4.197174$ 과
$9.15$\,ms 는 **결과이므로 지우지 않고** 부록 H(제출 기록 · 쪽수 계산 구역 밖)로 옮긴다.
옮긴 뒤 그 두 수가 부록에 있는지 게이트로 확인한다.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "reports" / "aimo_interp_report.tex"
BS = chr(92)

BODY_OLD = """Our submitted length rule therefore rests on
calibration rather than ranking --- score $-\\log(\\text{words})$, threshold fixed so the predicted
True rate equals the label prior ($20/33 = 0.6061$; threshold $-4.197174$, achieved rate exactly
$0.6061$) --- and it loads no model and generates no tokens, $9.15$\\,ms for an 8-model, 40-problem
run, so the failure modes that voided our generation-based submissions cannot occur."""

BODY_NEW = """Our submitted length rule therefore rests on
calibration, not ranking: it scores $-\\log(\\text{words})$ and fixes the threshold so the predicted
True rate equals the label prior $20/33$. It loads no model and generates no tokens, so the failure
modes that voided our generation-based submissions cannot occur (Appendix~\\ref{app:subs})."""

APP_ANCHOR = """\\texttt{1026614} & Small ($N{=}14$) & $0.57$ & natural-termination hybrid, exploratory (\\S\\ref{sec:acting}) \\\\
\\bottomrule
\\end{tabular}
\\end{center}
"""

APP_ADD = """
\\paragraph{The length rule's calibration, exactly.} The rule of \\S\\ref{sec:power} scores
$-\\log(\\text{words})$ and fixes one threshold so that the predicted True rate equals the label
prior $20/33 = 0.6061$: the threshold is $-4.197174$ and the achieved rate is exactly $0.6061$.
It loads no model and generates no tokens --- $9.15$\\,ms for an 8-model, 40-problem run --- so
timing guards, token-cap saturation and detokenisation faults cannot occur in it at all.
"""


def main() -> int:
    t = TEX.read_text(encoding="utf-8")

    if BODY_OLD in t:
        t = t.replace(BODY_OLD, BODY_NEW, 1)
        if APP_ANCHOR not in t:
            raise SystemExit("부록 H 표 끝을 못 찾았다")
        t = t.replace(APP_ANCHOR, APP_ANCHOR + APP_ADD, 1)
        print("OK   §5 괄호 -> 부록 H 로 이동")
    elif "The length rule's calibration, exactly." in t:
        print("skip (이미 적용)")
    else:
        raise SystemExit("대상 문장을 못 찾았다")

    #  게이트: 옮긴 두 수가 부록 구간에 있어야 한다
    ap = t.find(BS + "appendix")
    if "-4.197174" not in t[ap:] or "9.15" not in t[ap:]:
        raise SystemExit("옮긴 수가 부록에 없다 — 중단")
    TEX.write_text(t, encoding="utf-8")
    print("     게이트: -4.197174 · 9.15 ms 부록에 존재 확인")
    return 0


if __name__ == "__main__":
    sys.exit(main())
