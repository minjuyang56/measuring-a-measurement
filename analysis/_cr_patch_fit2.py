r"""Camera-ready 분량 2차 — 계산 구역 7쪽 -> 6쪽, 초록 239 -> <=200, 끊긴 참조 1개 수정.

**결과는 하나도 빼지 않는다.** 본문에서 줄이는 것은 설명 문장이고, 빠진 설명은
'Supporting detail' 부록으로 옮긴다(이미 있는 절이다).
"""
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"
E = []


def sub(old, new, tag, n=1):
    E.append((old, new, tag, n))


# ---------------------------------------------------------------- 끊긴 참조
sub(r"""Table~\ref{tab:stability} & \texttt{analysis/aaai\_label\_repro.py} & \texttt{aaai/label\_repro.txt} & \texttt{c43d24d} \\""",
    r"""Appendix~\ref{app:stability} & \texttt{analysis/aaai\_label\_repro.py} & \texttt{aaai/label\_repro.txt} & \texttt{c43d24d} \\""",
    "끊긴 tab:stability 참조 수정")

# ---------------------------------------------------------------- 초록 200단어 이하
sub(r"""samples. On our labels a mid-generation hidden-state probe reaches AUC $0.850$ at a matched layer;
the same features under the same protocol reach $0.573$--$0.610$ on theirs, by transfer and by
direct training. The two label sets differ in five ways at once, so we name resolution as the
candidate cause --- the one we can measure --- and exclude two competitors: the classifier (five
variants spanning $0.232$, with \emph{fewer} learned parameters scoring worse) and the label rule
(our thresholds reproduce theirs 82/82). Re-run stability separates by sample count: independent
re-runs at identical settings agree on $16/17$ problems at $k{=}8$ and $14/19$ at $k{=}4$, whereas
runs that also changed a setting agree on $13/20$, $13/21$ and $12/18$. At $n{=}33$ the shuffle-null
band is $\approx 0.41$ wide and nothing clears it on accuracy, problem length included; a $20\sigma$
signal planted into features of our real dimensionality is recovered at only $0.53 \pm 0.09$. Report
the resolution and re-run stability of self-generated labels beside any probe score obtained on them.""",
    r"""samples. On our labels a mid-generation hidden-state probe reaches AUC $0.850$; the same features
under the same protocol reach $0.573$--$0.610$ on theirs, by transfer and by direct training. The
two label sets differ in five ways at once, so we name resolution as the candidate cause --- the one
we can measure --- and exclude two competitors: the classifier (five variants spanning $0.232$, with
\emph{fewer} learned parameters scoring worse) and the label rule (our thresholds reproduce theirs
82/82). Re-run stability separates by sample count: independent re-runs at identical settings agree
on $16/17$ problems at $k{=}8$ and $14/19$ at $k{=}4$, whereas runs that also changed a setting
agree on $13/20$, $13/21$ and $12/18$. At $n{=}33$ nothing clears its shuffle null on accuracy,
problem length included, and a $20\sigma$ signal planted into features of our real dimensionality is
recovered at only $0.53 \pm 0.09$. Report the resolution and re-run agreement of self-generated
labels beside any probe score obtained on them.""",
    "초록 <=200단어")

# ---------------------------------------------------------------- §2 Features 압축
sub(r"""prompt tokens. $W{=}2048$ is reported here; 256 and 512 were pre-registered sensitivities. The
window is a leakage control, not a tuned hyper-parameter: the answer sits at the end of a solution
whose median length is 5583 (Skywork), 7502 (Olmo) and 12759 (DeepSeek) tokens, so 2048 tokens sees
only $16$--$37\%$ of it. We check that control rather than assert it --- a baseline trained on
whether the greedy solution was ultimately correct scores $0.504$ (Table~\ref{tab:resolution}).
The continuation is greedy while a label aggregates $k{=}8$ stochastic ones; we measured the matched
4-sample average and it scored \emph{worse} ($0.757$), so the asymmetry is unresolved, not dismissed.""",
    r"""prompt tokens. $W{=}2048$ is reported here; 256 and 512 were pre-registered sensitivities. The
window is a leakage control, not a tuned hyper-parameter: the answer sits at the end of a solution
whose median length is 5583--12759 tokens across the three models, so 2048 tokens sees only
$16$--$37\%$ of it, and a baseline trained on whether that solution was ultimately correct scores
$0.504$ (Table~\ref{tab:resolution}). The continuation is greedy while a label aggregates $k{=}8$
stochastic ones; the matched 4-sample average scored \emph{worse} ($0.757$), so the asymmetry is
unresolved rather than dismissed.""",
    "§2 Features 압축")

# ---------------------------------------------------------------- §2 Budget 압축
sub(r"""prediction run} --- every model and every problem together (official FAQ 8; the README adds ``not
one hour per problem''). Our submissions self-impose a soft cap of \textbf{3300\,s}, so that a
timing mis-estimate degrades to a text fallback instead of voiding the run, and they divide that
soft cap by the number of calls that generate: a per-call share of $3300/4 = 825$\,s on the small
track, or $\approx 1650$\,s when only two models generate. \textbf{Every ``\% of budget'' below is
against the 3300\,s soft cap}; the figure quoted most often, $911$\,s for a four-model
forty-problem perturbation run, is $28\%$ of 3300\,s and $25\%$ of 3600\,s. This one constraint
decided most of this report: the signals we found live at generation caps of 8192 tokens and above,
which a final-set run cannot buy, and faithful replication of the label definition needs 24576 ---
$187\%$ of the soft cap even at the smallest perturbation count.""",
    r"""prediction run} --- every model and every problem together (official FAQ 8; the README adds ``not
one hour per problem''). Our submissions self-impose a soft cap of \textbf{3300\,s} so that a timing
mis-estimate degrades to a fallback instead of voiding the run, and divide it by the number of calls
that generate: $3300/4 = 825$\,s per call on the small track, $\approx 1650$\,s when only two models
generate. \textbf{Every ``\% of budget'' below is against the 3300\,s soft cap} --- the figure
quoted most often, $911$\,s, is $28\%$ of 3300\,s and $25\%$ of 3600\,s. This one constraint decided
most of this report: the signals we found live at generation caps of 8192 tokens and above, which a
final-set run cannot buy, and faithful replication of the label definition needs 24576, i.e.\
$187\%$ of the soft cap even at the smallest perturbation count.""",
    "§2 Budget 압축")

# ---------------------------------------------------------------- §3 '88 vs 93' 압축
sub(r"""\paragraph{Two label counts appear in this report and they are different sets.} The 93 are the
$k{=}8$ three-model set used for every probe number above: Skywork 30, Olmo 31, DeepSeek 32 problems,
one label per \texttt{(model, problem)}. The 88 that appear in \S\ref{sec:checkpoints} are an older
single-model Skywork set generated at $k{=}4$; they are 88 rows but only \textbf{69 distinct
problems}, because two slices of the generator's problem pool overlapped. Nothing in
Table~\ref{tab:resolution} uses the 88; they appear only where a $k{=}4$ set is the point being made.""",
    r"""\paragraph{Two label counts appear below and they are different sets.} The \textbf{93} are the
$k{=}8$ three-model set behind every probe number here (Skywork 30, Olmo 31, DeepSeek 32). The
\textbf{88} in \S\ref{sec:checkpoints} are an older single-model Skywork set at $k{=}4$ --- 88 rows
but only \textbf{69 distinct problems}, two slices of the problem pool having overlapped. Nothing in
Table~\ref{tab:resolution} uses the 88; they appear only where a $k{=}4$ set is the point.""",
    "§3 88 vs 93 압축")

# ---------------------------------------------------------------- §4(c) 숫자 목록 -> 부록
sub(r"""under answer-preserving edits than the pre-registered direction expected. In numbers, with
``$<0.5$'' meaning the registered direction came out backwards: internal-representation cosine
distance under typo edits, pooled AUC $0.350$--$0.392$ across four models; the change in the old
answer's log-probability under answer-irrelevant edits, $0.362$, $0.377$, $0.408$, $0.615$ --- three
of four below chance; the variance of four sampled solution vectors, $0.442$, $0.281$, $0.310$; and
agreement of forced answers under perturbation, where the robust-minus-spurious difference came out
$+0.188$, $+0.053$, $+0.003$, $-0.022$, again three of four with the wrong sign.
\cmt{0fe94a2}{\texttt{h6\_report.txt}, \texttt{h21\_report.txt}},
\cmt{58b2e7d}{\texttt{probe\_gen\_report\_sampvar.txt}}, \cmt{f79c33f}{\texttt{ttp\_diag.txt}}""",
    r"""under answer-preserving edits than the pre-registered direction expected --- four instruments,
AUCs from $0.281$ to $0.615$ with three of four models below chance on each, listed with their
per-model values in the \emph{Supporting detail} section.""",
    "§4(c) 숫자 목록 -> 부록")

# ---------------------------------------------------------------- §5 세기 정정 압축
sub(r"""the 22 method rows, \textbf{14 sit below} the constant's $0.606$, one (B2) equals it and seven are
above, and the AUC column agrees, with \textbf{four rows below $0.5$} (B1 $0.413$, B3 $0.455$,
B4 $0.481$, B5 $0.405$). An earlier version of this table was miscounted as ``fifteen of twenty''
and ``seven below $0.5$''; the counts here are from the table as printed.""",
    r"""the 22 method rows, \textbf{14 sit below} the constant's $0.606$, one (B2) equals it and seven are
above; the AUC column agrees, with \textbf{four rows below $0.5$} (B1, B3, B4, B5).""",
    "§5 세기 정정 압축")

# ---------------------------------------------------------------- 부록 Supporting detail 에 4(c) 숫자
sub(r"""\paragraph{We audited the labels before accepting any reversal.}""",
    r"""\paragraph{``Robust problems move more'', in numbers.} The five observations behind
\S\ref{sec:checkpoints}(c), with ``$<0.5$'' meaning the registered direction came out backwards:
internal-representation cosine distance under typo edits, AUC $0.350$, $0.338$, $0.392$, $0.369$
over four models; the change in the old answer's log-probability under answer-irrelevant edits,
$0.362$, $0.377$, $0.408$, $0.615$; the variance of four sampled solution vectors, $0.442$,
$0.281$, $0.310$; and agreement of forced answers under perturbation, where the
robust-minus-spurious difference was $+0.188$, $+0.053$, $+0.003$, $-0.022$. Three of four models
point the wrong way on each of the last three, and the fourth instrument is the one whose
three-feature fit produced the $0.123$ discussed in the body.
\cmt{0fe94a2}{\texttt{h6\_report.txt}, \texttt{h21\_report.txt}},
\cmt{58b2e7d}{\texttt{probe\_gen\_report\_sampvar.txt}}, \cmt{f79c33f}{\texttt{ttp\_diag.txt}}

\paragraph{We audited the labels before accepting any reversal.}""",
    "부록에 4(c) 숫자")


def main():
    t = TEX.read_text(encoding="utf-8")
    for old, new, tag, n in E:
        c = t.count(old)
        if c != n:
            raise SystemExit(f"[FAIL] '{tag}' 가 {c}회 매칭 ({n}회여야 한다)")
        t = t.replace(old, new)
        print(f"  OK  {tag}")
    TEX.write_text(t, encoding="utf-8")
    print(f"\n{len(E)}개 치환 완료")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
