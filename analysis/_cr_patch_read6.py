r"""표 1 캡션 손상 복구 + 널 수치 반영 + 6쪽 복귀용 압축 (결과는 하나도 빼지 않는다).

(1) **손상 복구**: 캡션의 `Table~\ref{tab:honest}` 가 heredoc 을 거치며 `\r`(CR) + "ef{...}" 로
    깨져 본문에 글자 그대로 조판되고 있었다. LaTeX 오류도, 미정의 참조도 아니라 조용히 통과했다.
    `analysis/tex_corruption_scan.py` 가 그 종류를 잡는다.
(2) **리뷰어 질문 2**: 표 1 1행(0.850)의 셔플 널을 같은 방식으로 재서 캡션에 넣는다.
    `cr_layer_matched_null.txt`: 모델별 상단 0.84 / 0.75 / 0.92 · 모델평균 0.850 vs 0.83 (넘는다) ·
    길이잔차 0.785 vs 0.81 (**못 넘는다**) · 개별 통과는 3모델 중 1. 주장이 약해지는 방향이고,
    지시문 규칙 3 이 허용한다.
(3) **압축 네 곳** — 전부 설명이고, 숫자는 본문이나 부록에 남는다. 초과량 실측 704자(≈7.4줄).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "reports" / "aimo_interp_report.tex"
NULLLOG = ROOT / "experiments" / "results" / "cr_layer_matched_null.txt"
BS = chr(92)

CAP_OLD_TAIL = """Baselines are single features pushed through
the identical folds and classifier; ``model mean'' is the mean of the three per-model AUCs; in the direct-training row that mean
($0.5727$) and the pooled AUC over all 99 (model, problem) rows coincide at $0.573$, and
Table~
ef{tab:honest} reports the pooled pair.}"""

CAP_NEW_TAIL = """``Model mean'' is the mean of the three per-model AUCs.
\\textbf{Significance is weak on both sides at this $n$}: the first row's own null, computed the
same way, has per-model upper bounds $0.84$, $0.75$ and $0.92$, so $0.850$ clears their average
($0.83$) by $0.02$, one model of three clears alone, and the row's length-residual mean ($0.785$)
does \\emph{not} clear ($0.81$). Baselines, aggregate definitions and these nulls in full are in the
\\emph{Supporting detail} section.}"""

EDITS = [
    #  §4(c) 첫 단락
    ("""We had
observed, five times under four different instruments, that \\emph{robust} problems move \\emph{more}
under answer-preserving edits than the pre-registered direction expected --- four instruments,
AUCs from $0.281$ to $0.615$ with three of four models below chance on each, listed with their
per-model values in the \\emph{Supporting detail} section.""",
     """We had observed, five
times under four instruments, that \\emph{robust} problems move \\emph{more} under answer-preserving
edits than the registered direction expected (AUCs $0.281$--$0.615$, three of four models below
chance on each; per-model values in \\emph{Supporting detail})."""),
    #  §4(c) 반복 검정 단락
    ("""We then pre-registered and ran the flip as a \\emph{single}-feature test on four self-labelled arms it
had never been evaluated on. All four stayed inside their shuffle nulls ($0.721$, $0.562$, $0.337$,
$0.526$ against upper bounds $0.740$, $0.686$, $0.756$, $0.618$), and the model that had motivated
the flip came out at $0.337$ --- the \\emph{original} direction, not the flipped one. The flip is not
supported, and the apparent evidence for it was an artefact of reading a fit as a feature.""",
     """A pre-registered single-feature replication on four self-labelled arms it had never seen left all
four inside their nulls ($0.721$, $0.562$, $0.337$, $0.526$ against $0.740$, $0.686$, $0.756$,
$0.618$), the motivating model at $0.337$ --- the \\emph{original} direction. The flip is an
artefact of reading a fit as a feature."""),
    #  §4 라벨 감사 단락
    ("""Before accepting any of these reversals we audited the labels themselves: five checks --- label
dtype, both sign conventions, text alignment, $\\rho(\\texttt{is\\_robust}, \\texttt{max\\_drop})$ and an
end-to-end planted label --- all passed, so the reversals are not bookkeeping
(\\emph{Supporting detail} section).""",
     """A five-check label audit (dtype, both sign conventions, text alignment,
$\\rho(\\texttt{is\\_robust}, \\texttt{max\\_drop})$, end-to-end planted label) passed, so the reversals
are not bookkeeping (\\emph{Supporting detail})."""),
    #  §3 88 vs 93
    ("""\\paragraph{Two label counts appear below and they are different sets.} The \\textbf{93} are the
$k{=}8$ three-model set behind every probe number here (Skywork 30, Olmo 31, DeepSeek 32). The
\\textbf{88} in \\S\\ref{sec:checkpoints} are an older single-model Skywork set at $k{=}4$ --- 88 rows
but only \\textbf{69 distinct problems}, two slices of the problem pool having overlapped. Nothing in
Table~\\ref{tab:resolution} uses the 88; they appear only where a $k{=}4$ set is the point.""",
     """\\paragraph{Two label counts appear below and they are different sets.} The \\textbf{93} are the
$k{=}8$ three-model set behind every probe number here (Skywork 30, Olmo 31, DeepSeek 32); the
\\textbf{88} in \\S\\ref{sec:checkpoints} are an older single-model $k{=}4$ set with only
\\textbf{69 distinct problems}. Table~\\ref{tab:resolution} never uses the 88."""),
]


def main() -> int:
    if not NULLLOG.exists():
        raise SystemExit("널 로그가 없다 — cr_layer_matched_null.py 를 먼저 돌려라")
    nl = NULLLOG.read_text(encoding="utf-8")
    for need in ("0.84", "0.75", "0.92", "0.83", "0.785", "0.81"):
        if need not in nl:
            raise SystemExit("널 로그에 %s 가 없다 — 캡션 숫자를 지어내지 않는다" % need)

    t = TEX.read_text(encoding="utf-8")
    done, skip = [], []

    if CAP_OLD_TAIL in t:
        t = t.replace(CAP_OLD_TAIL, CAP_NEW_TAIL, 1)
        done.append("표 1 캡션: \\ref 손상 복구 + 1행 셔플 널 반영")
    elif "Significance is weak on both sides" in t:
        skip.append("표 1 캡션 (이미 적용)")
    else:
        raise SystemExit("표 1 캡션 꼬리를 못 찾았다")

    for old, new in EDITS:
        if old in t:
            t = t.replace(old, new, 1)
            done.append("압축: " + old.strip().splitlines()[0][:50])
        elif new.strip().splitlines()[0][:40] in t:
            skip.append("압축 (이미 적용): " + new.strip().splitlines()[0][:40])
        else:
            raise SystemExit("못 찾은 블록: %r" % old[:70])

    TEX.write_text(t, encoding="utf-8")
    for d in done:
        print("OK   " + d)
    for s in skip:
        print("skip " + s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
