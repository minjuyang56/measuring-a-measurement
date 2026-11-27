r"""Camera-ready 분량 맞추기 — 계산 구역 7쪽 -> 6쪽, 초록 250 -> 약 200단어.

규칙(지시 5절): **결과를 빼서 맞추지 않는다.** 옮기는 것은 jEia 가 '부록 가능' 이라고
명시한 둘(그림 1 · 재현성 표)이고, 본문에는 같은 숫자를 산문으로 남긴다.
"""
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"
E = []


def sub(old, new, tag, n=1):
    E.append((old, new, tag, n))


# ---------------------------------------------------------------- 초록 줄이기 (250 -> ~200)
sub(r"""samples per condition. On our labels a mid-generation hidden-state probe reaches AUC $0.850$ at a
matched layer; the same features under the same protocol reach $0.573$--$0.610$ on theirs, by
transfer and by direct training. The two label sets differ in five ways at once --- problems,
models, screening, perturbation suite and resolution --- so we name resolution as the candidate
cause, the one we can measure, and exclude two competitors: the classifier (five variants spanning
$0.232$, with \emph{fewer} learned parameters scoring worse) and the label rule (our thresholds
reproduce theirs 82/82). Re-run stability separates by sample count: two independent runs at
identical settings agree on $16/17$ problems at $k{=}8$ and $14/19$ at $k{=}4$, whereas runs that
also changed a setting agree on $13/20$, $13/21$ and $12/18$. At $n{=}33$ the shuffle-null band is
$\approx 0.41$ wide and nothing clears it on accuracy, problem length included; a $20\sigma$ signal
planted into features of our real dimensionality is recovered at AUC $0.53 \pm 0.09$. Report the
resolution and re-run stability of self-generated labels next to any probe score obtained on them.""",
    r"""samples. On our labels a mid-generation hidden-state probe reaches AUC $0.850$ at a matched layer;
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
    "초록 축약")

# ---------------------------------------------------------------- 그림 1 -> 부록
sub(r"""\begin{figure}[t]
\centering
\includegraphics[width=0.78\linewidth]{fig_maxdrop.pdf}
\caption{Why ``resolution'' is a statement about the $x$-axis. Both panels show the same statistic
under the same two thresholds, with the withheld band shaded. The organisers' 82 cases take
\textbf{35 distinct values} on a $0.01$ grid, 11 of them inside the band; our 93 labels take
\textbf{8 distinct values} on a $0.125$ grid and none inside it, since the band is excluded when we
build labels. One perturbation type failing twice out of eight is the smallest event that can cross
the spurious threshold for us, against roughly 25 of 100 for them.
\cmt{c7a50b6}{\texttt{cr\_fig\_maxdrop.txt}}}
\label{fig:maxdrop}
\end{figure}""",
    r"""Figure~\ref{fig:maxdrop} shows what ``resolution'' means on the $x$-axis: the organisers'
statistic takes \textbf{35 distinct values} with 11 cases inside the withheld band, ours takes
\textbf{8} with none inside it. \cmt{c7a50b6}{\texttt{cr\_fig\_maxdrop.txt}}""",
    "그림 1 -> 부록 (본문엔 숫자만)")

# ---------------------------------------------------------------- 안정성 표 -> 부록
sub(r"""\begin{table}[t]
\centering\small
\caption{Label agreement on re-run, split by whether a setting was also changed. ``Problems'' is
the number of problems labelled in both runs, which is the denominator of the rate.}
\label{tab:stability}
\begin{tabular}{llrc}
\toprule
 & what differed between the two runs & problems & agreement \\
\midrule
\emph{same setting} & nothing (independent re-run), $k{=}8$ & 17 & $16/17 = 94\%$ \\
                    & nothing (independent re-run), $k{=}4$ & 19 & $14/19 = 74\%$ \\
\midrule
\emph{changed}      & decoding $T\,0.6 \to 1.0$, top-$k$ 40, $k{=}8$ & 20 & $13/20 = 65\%$ \\
                    & detokenisation fix + re-sample, slice A & 21 & $13/21 = 62\%$ \\
                    & detokenisation fix + re-sample, slice B & 18 & $12/18 = 67\%$ \\
\bottomrule
\end{tabular}
\end{table}""", "", "안정성 표 -> 부록 (본문 산문은 유지)")

# 본문의 표 참조를 부록 참조로
sub(r"""changed. We separate the two cases and give both denominators (Table~\ref{tab:stability}).""",
    r"""changed. We separate the two cases and give both denominators
(Appendix~\ref{app:stability} collects them in one table).""",
    "안정성 표 참조 경로")

# ---------------------------------------------------------------- 부록에 둘을 넣는다
sub(r"""\section{Method codes used in Table~\ref{tab:honest}}""",
    r"""\section{Label resolution and re-run stability}
\label{app:stability}
\begin{figure}[h]
\centering
\includegraphics[width=0.74\linewidth]{fig_maxdrop.pdf}
\caption{Both panels show the same statistic under the same two thresholds, with the withheld band
shaded. The organisers' 82 cases take 35 distinct values on a $0.01$ grid, 11 of them inside the
band; our 93 labels take 8 distinct values on a $0.125$ grid and none inside it, because the band is
excluded when we build labels. One perturbation type failing twice out of eight is the smallest
event that can cross our spurious threshold, against roughly 25 of 100 for them.
\cmt{c7a50b6}{\texttt{cr\_fig\_maxdrop.txt}}}
\label{fig:maxdrop}
\end{figure}

\begin{center}\small
\begin{tabular}{llrc}
\toprule
 & what differed between the two runs & problems & agreement \\
\midrule
\emph{same setting} & nothing (independent re-run), $k{=}8$ & 17 & $16/17 = 94\%$ \\
                    & nothing (independent re-run), $k{=}4$ & 19 & $14/19 = 74\%$ \\
\midrule
\emph{changed}      & decoding $T\,0.6 \to 1.0$, top-$k$ 40, $k{=}8$ & 20 & $13/20 = 65\%$ \\
                    & detokenisation fix + re-sample, slice A & 21 & $13/21 = 62\%$ \\
                    & detokenisation fix + re-sample, slice B & 18 & $12/18 = 67\%$ \\
\bottomrule
\end{tabular}
\end{center}
\noindent Label agreement on re-run, split by whether a setting was also changed. ``Problems'' is
the number of problems labelled in both runs, which is the denominator of each rate. The overlaps
arise because the problem-pool sampler sorts its draw, so a later slice of a larger pool shares
problems with an earlier slice of a smaller one --- an accident of the design rather than a planned
replication, which is why only two such pairs exist.

\section{Method codes used in Table~\ref{tab:honest}}""",
    "부록에 그림 1 + 안정성 표")


def main():
    t = TEX.read_text(encoding="utf-8")
    for old, new, tag, n in E:
        c = t.count(old)
        if c != n:
            raise SystemExit(f"[FAIL] '{tag}' 가 {c}회 매칭 ({n}회여야 한다)")
        t = t.replace(old, new)
        print(f"  OK  {tag}")
    #  빈 줄 정리 (표를 지운 자리)
    while "\n\n\n\n" in t:
        t = t.replace("\n\n\n\n", "\n\n")
    TEX.write_text(t, encoding="utf-8")
    print(f"\n{len(E)}개 치환 완료")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
