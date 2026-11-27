"""Camera-ready 본문 패치 — #44 메타리뷰 조건 C3(숫자) + C2(가독성).

각 치환은 원문에 **정확히 1회**만 나와야 한다(아니면 멈춘다). 숫자는 전부
`experiments/results/` 의 커밋된 로그에서 왔고 근거는 revision_log.md 에 적는다.
"""
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"
E = []


def sub(old, new, tag):
    E.append((old, new, tag))


# ---------------------------------------------------------------- C1/C3(1) 제목·저자
sub(r"""\title{Measuring a measurement: self-generated labels overestimate\\
probe performance on reasoning robustness}
\author{Anonymous Author(s)\\\texttt{Submission under anonymous review}}""",
    r"""\title{Measuring a measurement: self-generated labels can overestimate\\
probe performance on reasoning robustness}
\author{Minju Yang}""",
    "C3-(1) 제목에 'can' + 익명 해제")

# ---------------------------------------------------------------- C3(1)(2) 초록
sub(r"""We pre-registered and ran more than twenty hypotheses for predicting whether a model's correct
answer to an olympiad problem is \emph{robust} (survives answer-preserving perturbation) or
\emph{spurious}. Almost none cleared its null, and the one rule that did is unaffordable at test
time. The useful result is why the evaluation is uninformative. We generated 93 labels at $k{=}8$
samples; the organisers' labels resolve \texttt{max\_drop} to $0.01$, implying $\approx 100$. On our
labels a mid-generation hidden-state probe reaches AUC $0.872$; the same features under the same
protocol reach $0.573$--$0.610$ on theirs, by transfer and by direct training. We rule out the
classifier (five variants, learned parameters $24 \to 0$) and the label rule (our thresholds
reproduce theirs 82/82). At $n{=}33$ the shuffle-null band is $\approx 0.41$ wide and nothing clears
it on accuracy, problem length included. We add three cheap checkpoints that each caught a
self-deception: a length control that unmasked our first probe, a stability test showing
$\approx 1/4$ of our labels flip on re-run, and a three-parameter fit whose below-chance score was
nearly read as one feature's direction. Report the resolution and re-run stability of
self-generated labels next to any probe score obtained on them.""",
    r"""We pre-registered and ran more than twenty hypotheses for predicting whether a model's correct
answer to an olympiad problem is \emph{robust} (survives answer-preserving perturbation) or
\emph{spurious}. Almost none cleared its null, and the one rule that did is unaffordable at test
time. The useful result is why the evaluation is uninformative. We generated 93 labels at $k{=}8$
samples; the organisers' labels resolve \texttt{max\_drop} to $0.01$, implying on the order of 100
samples per condition. On our labels a mid-generation hidden-state probe reaches AUC $0.850$ at a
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
    "C3-(1)(2) 초록: 인과 좁힘 + 흔들림 분모 분리 + 새 수")

# ---------------------------------------------------------------- C3(1) Claims
sub(r"""\paragraph{Claims.} (1) \textbf{Self-label resolution bounds what a probe score means}: our
$k{=}8$ labels resolve \texttt{max\_drop} to $0.125$, the organisers' to $0.01$; the same probe
scores $0.872$ on ours and $0.573$--$0.610$ on theirs (\S\ref{sec:resolution}). (2) \textbf{The gap
is neither the classifier nor the label rule} (\S\ref{sec:resolution}).""",
    r"""\paragraph{Claims.} (1) \textbf{A probe score obtained on self-generated labels need not
transfer to the organisers' labels}: the same features and path score $0.850$ on ours and
$0.573$--$0.610$ on theirs (\S\ref{sec:resolution}). (2) \textbf{Resolution is the leading candidate
explanation and two competitors are excluded} --- not the classifier, not the label rule
(\S\ref{sec:resolution}); our $k{=}8$ labels resolve \texttt{max\_drop} to $0.125$, theirs to
$0.01$. We do not claim resolution is the sole cause: four other differences are confounded with it
and we say so in Limitations.""",
    "C3-(1) Claims 인과 좁힘")

# ---------------------------------------------------------------- C2 Setup 전면 교체
sub(r"""\paragraph{Labels.} Public training set \texttt{aimo-interp/train-main-v2}: 82 rows, 36 problems,
5 models; 71 rows carry a label (robust 52 / spurious 19) and 11 are withheld. Aggregated to problem
level by majority this gives \textbf{33 labels (robust 20 / spurious 13)}, so a constant ``robust''
predictor scores $0.606$. Labels are problem-determined: all 11 problems appearing under two or more
models carry the same label across models, so a model$\times$problem interaction is absent by
construction. We also generated 93 labels of our own (3 models, $\approx 30$ problems each) from
MATH level 5 and AIME with answer-preserving perturbations.

\paragraph{Budget.} One RTX PRO 6000 (96\,GB), \textbf{3600\,s for the entire prediction run}
(official FAQ 8; the README adds ``not one hour per problem''). This single constraint decided most
of this report: the signals we found live at generation caps of 8192 tokens and above, which a
final-set run cannot buy, and faithful replication of the label definition needs 24576 --- $187\%$
of the budget even at the smallest perturbation count.
\cmt{0fe94a2}{\texttt{ttp\_budget.txt}, \texttt{h22\_leaderboard\_budget.txt}}""",
    r"""\paragraph{Labels, and the two units they come in.} Public training set
\texttt{aimo-interp/train-main-v2}: 82 rows, 36 problems, 5 models. One row is a \emph{case}, i.e.\ a
\texttt{(model\_id, problem)} pair, which is also the unit the grader scores. 71 cases carry a label
(robust 52 / spurious 19) and 11 are withheld, so a constant ``robust'' predictor scores $0.732$ at
case level. Aggregating to \emph{problem} level by majority gives \textbf{33 labels (robust 20 /
spurious 13)} and a constant scores $0.606$. \textbf{Every table in this report is problem-level
unless it says otherwise}, because the labels are problem-determined: all 11 problems appearing
under two or more models carry the same label across models, so a model$\times$problem interaction
is absent by construction. The two units differ only in row weights --- one model supplies 37 of the
71 cases --- and Appendix~\ref{app:case} gives the per-model case-level table.
\cmt{cr}{\texttt{cr\_case\_level.txt}} We also generated 93 labels of our own (Skywork 30, Olmo 31,
DeepSeek 32 problems) from MATH level 5 and AIME with answer-preserving perturbations.

\paragraph{The label rule, and which family it belongs to.} For one problem, \texttt{base\_acc} is
the fraction of $k$ original samples answered correctly and $\texttt{var\_acc}_t$ the same under
perturbation type $t$. The statistic is
$\texttt{max\_drop} = \texttt{base\_acc} - \min_t \texttt{var\_acc}_t$, so ours is a
\textbf{worst-type} rule: one type collapsing is enough. The organisers' definition is a
\textbf{majority-of-types} rule, and we report that variant as a pre-specified sensitivity
throughout. Thresholds are $\le 0.10 \Rightarrow$ robust, $\ge 0.25 \Rightarrow$ spurious, and the
gap between them is withheld rather than labelled --- the same convention the organisers use, which
is why both label sets have an empty band in Figure~\ref{fig:maxdrop}. Our perturbation suite is
three types (rename, typos, distractor); theirs is six.

\paragraph{Features: which activations, and why mid-generation.} ``Mid-generation'' means the hidden
state while the model writes \emph{its own} solution, not while it reads the problem. For each
problem we take \textbf{one greedy continuation} from the judged model under the same prompt that
generated the labels, append it to that prompt, run \textbf{a single forward pass with no further
generation}, and mean-pool the hidden state over the \textbf{first $W$ solution tokens}, excluding
prompt tokens. $W{=}2048$ is reported here; 256 and 512 were pre-registered sensitivities. The
window is a leakage control, not a tuned hyper-parameter: the answer sits at the end of a solution
whose median length is 5583 (Skywork), 7502 (Olmo) and 12759 (DeepSeek) tokens, so 2048 tokens sees
only $16$--$37\%$ of it. We check that control rather than assert it --- a baseline trained on
whether the greedy solution was ultimately correct scores $0.504$ (Table~\ref{tab:resolution}).
The continuation is greedy while a label aggregates $k{=}8$ stochastic ones; we measured the matched
4-sample average and it scored \emph{worse} ($0.757$), so the asymmetry is unresolved, not dismissed.

\paragraph{Budget, stated once.} One RTX PRO 6000 (96\,GB) and \textbf{3600\,s for the entire
prediction run} --- every model and every problem together (official FAQ 8; the README adds ``not
one hour per problem''). Our submissions self-impose a soft cap of \textbf{3300\,s}, so that a
timing mis-estimate degrades to a text fallback instead of voiding the run, and they divide that
soft cap by the number of calls that generate: a per-call share of $3300/4 = 825$\,s on the small
track, or $\approx 1650$\,s when only two models generate. \textbf{Every ``\% of budget'' below is
against the 3300\,s soft cap}; the figure quoted most often, $911$\,s for a four-model
forty-problem perturbation run, is $28\%$ of 3300\,s and $25\%$ of 3600\,s. This one constraint
decided most of this report: the signals we found live at generation caps of 8192 tokens and above,
which a final-set run cannot buy, and faithful replication of the label definition needs 24576 ---
$187\%$ of the soft cap even at the smallest perturbation count.
\cmt{0fe94a2}{\texttt{ttp\_budget.txt}, \texttt{h22\_leaderboard\_budget.txt}}""",
    "C2 Setup: 사례/문제 단위 · 라벨 규칙 계열 · 특징 정의 · 예산 회계")

# ---------------------------------------------------------------- 표 1 전면 교체
sub(r"""\caption{The same features and protocol, two label sources. Window-2048 mid-generation mean-pooled
hidden state at layer $L/2$, PCA-24, $\ell_2$ logistic, class-balanced, inner-CV $C$, problem-level
folds, 1000-permutation null.}
\label{tab:resolution}
\begin{tabular}{llcccc}
\toprule
Label source & \texttt{max\_drop} grid & Skywork & Olmo & DeepSeek & pooled / mean \\
\midrule
Ours, $k{=}8$ (93 rows)      & $0.125$ & $0.981$ & $0.762$ & $0.874$ & $\mathbf{0.872}$ \\
Organisers, transfer         & $0.01$  & $0.642$ & $0.627$ & $0.562$ & $\mathbf{0.610}$ \\
Organisers, direct training  & $0.01$  & $0.565$ & $0.638$ & $0.515$ & $\mathbf{0.573}$ \\
\bottomrule
\end{tabular}
\end{table}""",
    r"""\caption{The same features and the same evaluation path, two label sources, and the
one-dimensional baselines that path produces on our own labels. Features as in \S\ref{sec:setup};
PCA-24 fitted inside training folds only, $\ell_2$ logistic, class-balanced, $C$ by inner CV,
problem-level folds, 1000-permutation shuffle null. \textbf{Layer is matched at $L/2$ in all three
probe rows}, because the organisers' side has only that layer extracted; with the layer instead
chosen by inner CV from four candidates the first row reads $0.981/0.762/0.874$, model mean
$0.872$, so the gap is not a layer-selection artefact. Baselines are single features pushed through
the identical folds and classifier; ``model mean'' is the mean of the three per-model AUCs.}
\label{tab:resolution}
\begin{tabular}{llcccc}
\toprule
label source & \texttt{max\_drop} grid & Skywork & Olmo & DeepSeek & model mean \\
\midrule
ours, $k{=}8$ (93 problems)       & $0.125$ & $0.990$ & $0.686$ & $0.874$ & $\mathbf{0.850}$ \\
organisers, transfer (33)         & $0.01$  & $0.642$ & $0.627$ & $0.562$ & $\mathbf{0.610}$ \\
organisers, direct training (33)  & $0.01$  & $0.565$ & $0.638$ & $0.515$ & $\mathbf{0.573}$ \\
\midrule
\multicolumn{6}{l}{\emph{baselines on our 93, same folds and classifier, one feature each}} \\
\;problem length $\log(\text{words})$ & & $0.639$ & $0.590$ & $0.632$ & $0.621$ \\
\;original accuracy \texttt{base\_acc} & & $0.716$ & $0.493$ & $0.305$ & $0.505$ \\
\;solution length in tokens        & & $0.659$ & $0.319$ & $0.448$ & $0.475$ \\
\;greedy solution was correct      & & $0.490$ & $0.517$ & n/a     & $0.504$ \\
\bottomrule
\end{tabular}
\end{table}""",
    "C3-(3)+6ceS: 표 1 층 일치 + 길이·base_acc 기준선")

# ---------------------------------------------------------------- 표 1 뒤 문단 (88 vs 93, 다섯 차이)
sub(r"""\paragraph{The probe score does not survive the label change.} Transfer freezes the weights trained
on our labels and applies them to the organisers' 33 problems; direct training re-fits on their
labels under leave-one-problem-out. Both land at $0.573$--$0.610$, inside their shuffle nulls (upper
bounds $0.71$ and $0.72$), against $0.872$ on our own. The problem sets do not overlap: exact-match 0
and maximum 8-gram Jaccard $0.000$, because our pool generator excludes the official problems.
\cmt{612707b}{\texttt{org\_sub2048\_transfer.txt}}, \cmt{a1e7498}{\texttt{org\_train\_report.txt}}""",
    r"""\paragraph{The probe score does not survive the label change.} Transfer freezes the weights trained
on our labels and applies them to the organisers' 33 problems; direct training re-fits on their
labels under leave-one-problem-out. Both land at $0.573$--$0.610$, inside their shuffle nulls (upper
bounds $0.71$ and $0.72$), against $0.850$ on our own. The problem sets do not overlap: exact-match 0
and maximum 8-gram Jaccard $0.000$, because our pool generator excludes the official problems.
\cmt{612707b}{\texttt{org\_sub2048\_transfer.txt}}, \cmt{a1e7498}{\texttt{org\_train\_report.txt}}

\paragraph{And it is not reading length or solve rate.} The lower half of
Table~\ref{tab:resolution} runs four single features through the identical folds and classifier.
Problem length reaches $0.621$ and original accuracy $0.505$ against the probe's $0.850$, so the
probe is not a re-description of either; the check matters because a length confound is exactly what
destroyed our first probe (\S\ref{sec:checkpoints}a) and because \texttt{base\_acc} is the left-hand
term of the label statistic and therefore the most direct leak available. As raw rankings rather
than fitted scores these features also disagree across models --- length ranks $0.332$, $0.431$,
$0.207$, i.e.\ \emph{longer is robust} here, the opposite of its direction on the organisers' 33
--- which is the sign reversal \S\ref{sec:checkpoints}(a) uses as a confound test.
\cmt{cr}{\texttt{cr\_baselines93.txt}}

\paragraph{Two label counts appear in this report and they are different sets.} The 93 are the
$k{=}8$ three-model set used for every probe number above: Skywork 30, Olmo 31, DeepSeek 32 problems,
one label per \texttt{(model, problem)}. The 88 that appear in \S\ref{sec:checkpoints} are an older
single-model Skywork set generated at $k{=}4$; they are 88 rows but only \textbf{69 distinct
problems}, because two slices of the generator's problem pool overlapped. Nothing in
Table~\ref{tab:resolution} uses the 88; they appear only where a $k{=}4$ set is the point being made.""",
    "C3-(3) 기준선 해석 + 88 vs 93")

# ---------------------------------------------------------------- 0.109 -> 0.232 (본문)
sub(r"""\paragraph{It is neither the classifier nor the label rule.} Five classifiers on identical rows,
folds and null draws span only $0.109$ (PCA-24 + logistic $0.872$ down to per-fold univariate
selection $0.640$), and reducing learned parameters makes it \emph{worse}, not better; re-drawing
rows from the same design gives a 95\% interval of width $0.49$--$0.76$, wider than any design
difference. Our reverse-engineered thresholds reproduce the organisers' \texttt{is\_robust}
\textbf{82/82} on all public rows, so the rule is right; and perturbation strength is capped by
answer preservation --- per-type collapse probability $10.9\%$ against the $40$--$50\%$ their
$27\%$ spurious rate requires, with \emph{more} perturbation types making a majority \emph{less}
likely. Details, controls and commits in the \emph{Supporting detail} section.""",
    r"""\paragraph{It is neither the classifier nor the label rule.} Five classifiers on identical rows,
folds and null draws span $0.232$ (PCA-24 + logistic $0.872$ down to per-fold univariate selection
$0.640$), and reducing learned parameters makes it \emph{worse}, not better; re-drawing rows from
the same design gives a 95\% interval of width $0.49$--$0.76$, wider than that whole span, which is
why we do not rank the five. Our reverse-engineered thresholds reproduce the organisers'
\texttt{is\_robust} \textbf{82/82} on all public rows, so the rule is right; and perturbation
strength is capped by answer preservation --- per-type collapse probability $10.9\%$ against the
$40$--$50\%$ their $27\%$ spurious rate requires, with \emph{more} perturbation types making a
majority \emph{less} likely. Details, controls and commits in the \emph{Supporting detail} section.

\begin{figure}[t]
\centering
\includegraphics[width=0.78\linewidth]{fig_maxdrop.pdf}
\caption{Why ``resolution'' is a statement about the $x$-axis. Both panels show the same statistic
under the same two thresholds, with the withheld band shaded. The organisers' 82 cases take
\textbf{35 distinct values} on a $0.01$ grid, 11 of them inside the band; our 93 labels take
\textbf{8 distinct values} on a $0.125$ grid and none inside it, since the band is excluded when we
build labels. One perturbation type failing twice out of eight is the smallest event that can cross
the spurious threshold for us, against roughly 25 of 100 for them.
\cmt{cr}{\texttt{cr\_fig\_maxdrop.txt}}}
\label{fig:maxdrop}
\end{figure}""",
    "C3-(5)/6ceS: span 0.232 + 그림 1 삽입")

# ---------------------------------------------------------------- C3(2) 흔들림 문단
sub(r"""\paragraph{(b) A label-stability test, because about a quarter of our labels flip on re-run.} Scores
on small label sets move because the labels move. Re-labelling 20 problems with only the decoding
temperature changed, $0.6 \to 1.0$ with top-$k$ 40, flipped \textbf{7 of 20 labels} and pushed one
into the excluded band: agreement $65\%$. Independently, removing a detokenisation defect and
re-sampling the same two DeepSeek slices gave $62\%$ and $67\%$ agreement. Two different
interventions produced the same magnitude of change, which is what resampling variance looks like
rather than an effect of either intervention. A third measurement isolates it: two of our runs
happened to overlap on the same problems at the same settings, and on those the pure re-sample
agreement was $94\%$ at $k{=}8$ versus $74\%$ at $k{=}4$.
\cmt{261131c}{\texttt{temp\_sens\_report.txt}}, \cmt{0b72579}{\texttt{dsrelabel\_compare.txt}},
\cmt{4fcd838}{\texttt{flipent\_report.txt}}

The consequence is quantitative. A method evaluated on 30 labels of which a quarter are unstable
cannot be compared to another method at a resolution finer than that instability; our own
$k{=}4$-versus-$k{=}8$ comparison on the \emph{same} 30 problems moved one score from $0.721$ to
$0.571$ with nothing changed but the label rule's sample count. Reporting re-run agreement next to a
self-label score costs one extra run and tells the reader how much of the score is addressable.""",
    r"""\paragraph{(b) A label-stability test, because labels move when you re-run them.} Scores on small
label sets move because the labels move, and \emph{how much} depends on whether anything else
changed. We separate the two cases and give both denominators (Table~\ref{tab:stability}).
\emph{Same settings, independent re-run}: two of our runs happened to overlap on the same problems
at identical model, $k$ and token cap, and there the agreement was $16/17 = 94\%$ at $k{=}8$ and
$14/19 = 74\%$ at $k{=}4$. \emph{One setting changed}: re-labelling 20 problems with only the
decoding temperature moved, $0.6 \to 1.0$ with top-$k$ 40, flipped 7 labels and pushed one into the
withheld band ($13/20 = 65\%$); removing a detokenisation defect and re-sampling two DeepSeek slices
gave $13/21 = 62\%$ and $12/18 = 67\%$. The earlier version of this report compressed all of these
into ``about a quarter flip'', which reads the changed-setting number as if it were the re-run
number; at $k{=}8$ and identical settings the flip rate is $6\%$, and the quarter-scale figures
belong to $k{=}4$ or to a changed setting.
\cmt{c43d24d}{\texttt{aaai/label\_repro.txt}}, \cmt{261131c}{\texttt{temp\_sens\_report.txt}},
\cmt{0b72579}{\texttt{dsrelabel\_compare.txt}}

Two caveats keep these from being over-read. The overlaps are 17 and 19 problems, so a binomial
standard error of $6$--$10$ percentage points sits on each rate; and the $k{=}8$ overlap has a
ceiling effect, most of its rows having $\texttt{base\_acc}=1.0$ and $\texttt{max\_drop}=0$, so both
runs call them robust easily. The \emph{direction} --- more samples, more reproducible --- is
supported by two independent measurements; the \emph{size} is not pinned by two rows of 17 and 19.

The consequence is quantitative all the same. Our own $k{=}4$-versus-$k{=}8$ comparison on the
\emph{same} 30 problems moved one method's AUC from $0.721$ (labels built at $k{=}8$) to $0.571$
(the same problems relabelled at $k{=}4$), with nothing changed but the label rule's sample count.
A third measurement puts a curve on it: sub-sampling the $k{=}8$ evidence down to $k'$ and
re-deriving labels flips $0.2$--$16.6\%$ of them depending on model and $k'$, and the downstream AUC
moves with a standard deviation of $0.015$--$0.073$ across seeds --- a conditional lower bound,
since it re-labels a fixed problem set rather than re-running screening.
\cmt{bdb4d53}{\texttt{aaai\_stability\_report.txt}} Reporting re-run agreement next to a self-label
score costs one extra run and tells the reader how much of the score is addressable.

\begin{table}[t]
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
\end{table}""",
    "C3-(2) 흔들림: 같은 설정 vs 바뀐 설정 분리 + n·분모 + 표")

# ---------------------------------------------------------------- C2 jEia 4(c) 숫자
sub(r"""\paragraph{(c) Do not read a multivariate fit's score as a single feature's direction.} We had
observed, five times under four different instruments, that \emph{robust} problems move \emph{more}
under answer-preserving edits than the pre-registered direction expected.""",
    r"""\paragraph{(c) Do not read a multivariate fit's score as a single feature's direction.} We had
observed, five times under four different instruments, that \emph{robust} problems move \emph{more}
under answer-preserving edits than the pre-registered direction expected. In numbers, with
``$<0.5$'' meaning the registered direction came out backwards: internal-representation cosine
distance under typo edits, pooled AUC $0.350$--$0.392$ across four models; the change in the old
answer's log-probability under answer-irrelevant edits, $0.362$, $0.377$, $0.408$, $0.615$ --- three
of four below chance; the variance of four sampled solution vectors, $0.442$, $0.281$, $0.310$; and
agreement of forced answers under perturbation, where the robust-minus-spurious difference came out
$+0.188$, $+0.053$, $+0.003$, $-0.022$, again three of four with the wrong sign.
\cmt{0fe94a2}{\texttt{h6\_report.txt}, \texttt{h21\_report.txt}},
\cmt{58b2e7d}{\texttt{probe\_gen\_report\_sampvar.txt}}, \cmt{f79c33f}{\texttt{ttp\_diag.txt}}""",
    "C2 jEia: 4(c) 를 숫자로")

# ---------------------------------------------------------------- C3(4) 표 세기
sub(r"""Table~\ref{tab:honest} is the whole programme on one axis, and three things read off it.
\emph{First, the constant predictor is hard to beat and most of our work does not beat it} ---
fifteen of twenty rows sit below $0.606$, and the AUC column agrees, with seven rows below $0.5$.""",
    r"""Table~\ref{tab:honest} is the whole programme on one axis, and three things read off it.
\emph{First, the constant predictor is hard to beat and most of our work does not beat it} --- of
the 22 method rows, \textbf{14 sit below} the constant's $0.606$, one (B2) equals it and seven are
above, and the AUC column agrees, with \textbf{four rows below $0.5$} (B1 $0.413$, B3 $0.455$,
B4 $0.481$, B5 $0.405$). An earlier version of this table was miscounted as ``fifteen of twenty''
and ``seven below $0.5$''; the counts here are from the table as printed.""",
    "C3-(4) 표 세기 정정 (22행 · 14 미만 · 0.5 아래 4행)")

# ---------------------------------------------------------------- C3(5) 심은 신호 차원
sub(r"""Appendix~\ref{app:power} makes it concrete: with
a one-dimensional signal planted at known strength into the real evaluation path, our pipeline
recovers only $0.696$ from a $20\sigma$ signal at the dimensionality we use. A probe scoring $0.573$
here is inside the range where a planted signal would also have scored.
\cmt{e0feda3}{\texttt{label\_audit.txt}}""",
    r"""Appendix~\ref{app:power} makes it concrete: with a signal of known size planted in one feature
dimension and pushed through the real evaluation path, the pipeline recovers $0.696$ from a
$20\sigma$ signal at $d{=}400$ and only $0.53 \pm 0.09$ at $d{=}3584$--$4096$, which is the
dimensionality our features actually have. ($\sigma$ is one standard deviation of a single feature:
we draw $X \sim \mathcal{N}(0,1)^{n \times d}$ and add $\sigma$ to column 0 of the robust rows. The
PCA-24 step is inside the pipeline, not the planted dimension --- the two numbers describe different
stages, which an earlier draft conflated.) A probe scoring $0.573$ here is inside the range where a
planted $20\sigma$ signal would also have scored.
\cmt{e0feda3}{\texttt{label\_audit.txt}}, \cmt{cr}{\texttt{cr\_planted\_dims.txt}}""",
    "C3-(5) 심은 신호: 차원 24 vs 400 정리 + 실제 차원 측정 + σ 정의")

# ---------------------------------------------------------------- C3(4) 911s 설명
sub(r"""models) for $911$\,s, $28\%$ of the budget. What the budget cannot buy is \emph{being right first}.""",
    r"""models) for $911$\,s, $28\%$ of the 3300\,s soft cap defined in \S\ref{sec:setup}. What the budget
cannot buy is \emph{being right first}.""",
    "C3-(4) 911s 분모 명시")

# ---------------------------------------------------------------- 결론 인과 좁힘
sub(r"""Three numbers carry this report. A probe scoring $0.872$ on labels we generated scored $0.610$ when
those weights were applied to the organisers' labels and $0.573$ when refitted on them, and the
difference is traceable to resolution: our labels resolve accuracy to $1/8$, theirs to $1/100$, and
about a quarter of ours flip on re-run. The definition can be reproduced inside a submission but not
usefully, because the accuracy it needs is $0.868$ at the budget the labels were made with and
$0.175$ at the budget a submission can buy. And at $n{=}33$ our own pipeline recovers only $0.696$
from a $20\sigma$ planted signal, which bounds how strongly any null here may be read, ours included.""",
    r"""Three numbers carry this report. A probe scoring $0.850$ on labels we generated scored $0.610$ when
those weights were applied to the organisers' labels and $0.573$ when refitted on them, and it is
not the classifier (span $0.232$ over five of them, fewer parameters scoring worse) and not the
decision rule (ours reproduces theirs 82/82). What distinguishes the two label sets, among the five
things that differ at once, is the one we can put a number on: ours resolve accuracy to $1/8$ and
theirs to $1/100$, and an independent re-run at $k{=}4$ disagrees on a quarter of ours against $6\%$
at $k{=}8$. The definition can be reproduced inside a submission but not usefully, because the
accuracy it needs is $0.868$ at the budget the labels were made with and $0.175$ at the budget a
submission can buy. And at $n{=}33$ our own pipeline recovers only $0.53 \pm 0.09$ from a $20\sigma$
planted signal at our real feature dimensionality, which bounds how strongly any null here may be
read, ours included.""",
    "C3-(1) 결론 인과 좁힘 + 수 갱신")

# ---------------------------------------------------------------- Limitations: 다섯 차이 + self-attested
sub(r"""\section*{Limitations}
\label{sec:limits}
We cannot separate ``the feature does not carry this label'' from ``$n{=}33$ cannot detect it'';
that separation needs more labels, which is exactly what the resolution argument says is expensive.""",
    r"""\section*{Limitations}
\label{sec:limits}
\textbf{Five differences, one measured.} Our labels and the organisers' differ in problem source
(MATH level 5 and AIME against their olympiad set), in which models were labelled (3 of the 5
judged models), in screening (we kept only $\texttt{base\_acc} \ge 0.5$), in perturbation suite
(our three types against their six), and in resolution ($k{=}8$ against $\approx 100$ samples).
Table~\ref{tab:resolution} is a comparison across all five at once. We single out resolution because
it is the one we can quantify on both sides and the one whose effect we can re-measure by
sub-sampling, not because the others are excluded; a design that varied $k$ alone on a fixed problem
set would be needed to attribute the gap, and we did not buy it. What we do exclude, by direct
measurement, is the classifier and the decision rule.

\textbf{Pre-registration is self-attested.} Each hypothesis was fixed in a versioned notebook before
its measurement and the commit timestamps are in the public repository, but the registry is our own
repository rather than a third-party registry, and the repository was private while the work ran.
A reader can verify that a pre-registration commit precedes the result commit it governs; a reader
cannot verify that no unrecorded look happened in between. Where we knew we had seen a number first,
we say so in the text and label the analysis exploratory.

We cannot separate ``the feature does not carry this label'' from ``$n{=}33$ cannot detect it'';
that separation needs more labels, which is exactly what the resolution argument says is expensive.""",
    "C3-(1) 한계: 다섯 차이 미분리 + 사전등록 self-attested")

# ---------------------------------------------------------------- 저장소 URL (익명 -> 실명)
sub(r"""\subsubsection*{Reproducibility}
Every number cites the commit that produced it; logs live in \texttt{experiments/results/} and the
pre-registration for each hypothesis, including the ones that failed, is in the versioned notebook
file in the repository. Code, all measurement logs and every pre-registration are served
anonymously at
\begin{center}
\texttt{https://\allowbreak anonymous.4open.science/\allowbreak r/\allowbreak aimo-interp-log-6A8E}
\end{center}""",
    r"""\subsubsection*{Reproducibility}
Every number cites the commit that produced it; logs live in \texttt{experiments/results/} and the
pre-registration for each hypothesis, including the ones that failed, is in the versioned notebook
file in the repository. Code, all measurement logs, every pre-registration and a table mapping each
table and figure of this report to the script and log that produced it are public at
\begin{center}
\TODO{public repository URL}
\end{center}
Appendix~\ref{app:repro} gives that mapping, the dataset versions and the GPU cost of regenerating
the feature caches, which the release does not ship.""",
    "C1 재현성: 공개 저장소 URL 자리 + 대응표 안내")


def main():
    t = TEX.read_text(encoding="utf-8")
    for old, new, tag in E:
        c = t.count(old)
        if c != 1:
            raise SystemExit(f"[FAIL] '{tag}' 가 {c}회 매칭 (1회여야 한다)")
        t = t.replace(old, new)
        print(f"  OK  {tag}")
    #  그림을 쓰므로 graphicx 가 필요하다
    if "graphicx" not in t:
        t = t.replace(r"\usepackage{booktabs}", "\\usepackage{graphicx}\n\\usepackage{booktabs}")
        print("  OK  graphicx 추가")
    TEX.write_text(t, encoding="utf-8")
    print(f"\n{len(E)}개 치환 완료 -> {TEX}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
