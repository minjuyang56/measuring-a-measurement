r"""6쪽 복귀 (실측 초과 817자) — 결과는 하나도 빼지 않는다.

(1) 표 1 캡션의 널 설명을 **부록 `Supporting detail` 로 옮기고** 캡션엔 한 구절만 남긴다.
    쪽수 계산 구역 밖으로 보내는 것이고 숫자는 그대로 간다.
(2) 결론(§7)을 압축한다. 빼는 두 문장의 숫자($0.868$ / $0.175$ / $0.53 \pm 0.09$)는
    **§6 과 §5 에 그대로 있다** — 게이트로 확인한 뒤에만 지운다.
(3) §3 의 추가 첫 문장을 뺀다 — Claim (1) 과 그 절 첫 문단 제목이 같은 말을 이미 한다.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "reports" / "aimo_interp_report.tex"
BS = chr(92)

CAP_OLD = """``Model mean'' is the mean of the three per-model AUCs.
\\textbf{Significance is weak on both sides at this $n$}: the first row's own null, computed the
same way, has per-model upper bounds $0.84$, $0.75$ and $0.92$, so $0.850$ clears their average
($0.83$) by $0.02$, one model of three clears alone, and the row's length-residual mean ($0.785$)
does \\emph{not} clear ($0.81$). Baselines, aggregate definitions and these nulls in full are in the
\\emph{Supporting detail} section.}"""

CAP_NEW = """``Model mean'' is the mean of the three per-model AUCs.
\\textbf{Significance is weak on both sides at this $n$}: the first row clears its own null by
$0.02$ and fails the length-residual companion. Baselines, aggregate definitions and every null are
in the \\emph{Supporting detail} section.}"""

DETAIL_ADD = """
\\paragraph{The first row's own shuffle null.} Table~\\ref{tab:resolution} compares a probe that
scores $0.850$ on our labels with $0.573$--$0.610$ on the organisers'. Computing the first row's
null the same way (1000 permutations, layer fixed at $L/2$, $C$ re-selected under every permuted
label vector) gives per-model upper bounds $0.84$ (Skywork), $0.75$ (Olmo) and $0.92$ (DeepSeek).
So the model mean $0.850$ exceeds the average of those bounds, $0.83$, by $0.02$; only Skywork
clears alone ($0.990$ against $0.84$), while Olmo ($0.686$ against $0.75$) and DeepSeek ($0.874$
against $0.92$) do not; and the row's length-residual mean, $0.785$, does \\emph{not} clear its own
$0.81$. DeepSeek's band is wide because only 3 of its 32 problems are spurious. The contrast in
Table~\\ref{tab:resolution} is therefore in the point estimates, and the significance of \\emph{both}
sides is limited by $n$ --- which is the same conclusion \\S\\ref{sec:power} reaches from the other
direction.
"""

CONC_OLD = """Three numbers carry this report. A probe scoring $0.850$ on labels we generated scored $0.610$ when
those weights were applied to the organisers' labels and $0.573$ when refitted on them, and it is
not the classifier (span $0.232$ over five of them, fewer parameters scoring worse) and not the
decision rule (ours reproduces theirs 82/82). What distinguishes the two label sets, among the five
things that differ at once, is the one we can put a number on: ours resolve accuracy to $1/8$ and
theirs to $1/100$, and an independent re-run at $k{=}4$ disagrees on a quarter of ours against $6\\%$
at $k{=}8$. The definition can be reproduced inside a submission but not usefully, because the
accuracy it needs is $0.868$ at the budget the labels were made with and $0.175$ at the budget a
submission can buy. And at $n{=}33$ our own pipeline recovers only $0.53 \\pm 0.09$ from a $20\\sigma$
planted signal at our real feature dimensionality, which bounds how strongly any null here may be
read, ours included."""

CONC_NEW = """A probe scoring $0.850$ on labels we generated scored $0.610$ with those weights frozen on the
organisers' labels and $0.573$ refitted on them, and it is neither the classifier (span $0.232$
over five) nor the decision rule (ours reproduces theirs on all 82 public rows). Of the five things
that differ at once, the one we can put a number on is resolution: ours resolve accuracy to $1/8$
and theirs to $1/100$, and an independent re-run at $k{=}4$ disagrees on a quarter of ours against
$6\\%$ at $k{=}8$. Neither side is significant at this $n$ (\\S\\ref{sec:power})."""

OPENER_3 = ("The same probe that scores $0.850$ on our labels scores $0.573$--$0.610$ "
            "on the organisers', inside chance.\n")


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    done = []

    #  (1) 캡션 -> 부록
    if CAP_OLD in t:
        t = t.replace(CAP_OLD, CAP_NEW, 1)
        anchor = "Verbatim measurement detail for the compressed claims"
        i = t.find(anchor)
        if i < 0:
            raise SystemExit("Supporting detail 머리말을 못 찾았다")
        j = t.find("\n", t.find("\n", i) + 1)
        t = t[:j] + "\n" + DETAIL_ADD.rstrip() + "\n" + t[j:]
        done.append("표 1 캡션 널 설명 -> 부록 Supporting detail (숫자 전부 이동)")
    else:
        done.append("skip 캡션 (이미 적용)")

    #  (2) 결론 압축 — 빼는 숫자가 본문에 남아 있는지 게이트
    if CONC_OLD in t:
        rest = t.replace(CONC_OLD, "", 1)
        body_end = rest.find(BS + "appendix")
        body = rest[:body_end]
        for need in ("0.868", "0.175", "0.53 \\pm 0.09"):
            if need not in body:
                raise SystemExit("결론에서 빼려는 %s 가 본문 어디에도 없다 — 압축 금지" % need)
        t = t.replace(CONC_OLD, CONC_NEW, 1)
        done.append("결론 압축 (0.868 · 0.175 · 0.53±0.09 는 §5·§6 에 그대로 있음을 확인)")
    else:
        done.append("skip 결론 (이미 적용)")

    #  (3) §3 추가 첫 문장 제거 (Claim 1 과 중복)
    if OPENER_3 in t:
        t = t.replace(OPENER_3, "", 1)
        done.append("§3 추가 첫 문장 제거 (Claim 1 과 중복)")
    else:
        done.append("skip §3 opener (없음)")

    TEX.write_text(t, encoding="utf-8")
    for d in done:
        print(d if d.startswith("skip") else "OK   " + d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
