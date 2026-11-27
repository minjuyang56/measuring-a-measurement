r"""Camera-ready 부록 패치 — jEia(가독성) · 6ceS(재현성 대응표) · EJxd(5).

하는 일 넷:
 1. 본문의 커밋 해시를 **부록 표로** 옮긴다 (`\cmt` 재정의: 해시를 찍지 않는다).
 2. 부록 신설 — 약어 풀이 · 사례 단위 표 · 재현 대응표(스크립트·로그·커밋·데이터셋·GPU 시간).
 3. 심은 신호 표를 **실제 차원까지** 확장.
 4. 표기 정리 — 구간은 [a, b] · 'at bound' 정의 · R3 -> B7.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "reports" / "aimo_interp_report.tex"
CR = "c7a50b6"          # 새 계산 다섯을 넣은 커밋
E = []


def sub(old, new, tag, n=1):
    E.append((old, new, tag, n))


# ---------------------------------------------------------------- 1. 자리표시 해시 확정
sub(r"\cmt{cr}", r"\cmt{" + CR + "}", "자리표시 해시 -> 실제 커밋 (4곳)", 4)

# ---------------------------------------------------------------- 2. \cmt 재정의: 해시를 본문에서 뺀다
sub(r"""% commit citation: \cmt{hash}{what it produced}
\newcommand{\cmt}[2]{{\footnotesize\textsf{[}\texttt{#1}\textsf{:} #2\textsf{]}}}""",
    r"""% commit citation. jEia asked for the hashes to leave the body: \cmt now prints only the log
% file(s); Appendix~\ref{app:repro} maps every log to the commit that produced it.
\newcommand{\cmt}[2]{{\footnotesize\textsf{[}#2\textsf{]}}}""",
    "본문에서 커밋 해시 제거 (부록 표로 이동)", 1)

# ---------------------------------------------------------------- 3. 표기 정리
sub(r"""the same design gives a 95\% interval of width $0.49$--$0.76$, wider than that whole span, which is""",
    r"""the same design gives 95\% intervals of width $0.49$ to $0.76$, wider than that whole span, which is""",
    "구간 표기 (본문)", 1)
sub(r"""H-FIN rows are exploratory (\S\ref{sec:acting}); R3 uses a different 19-problem label set and is not
directly comparable.""",
    r"""H-FIN rows are exploratory (\S\ref{sec:acting}); B7 uses a different 19-problem label set and is not
directly comparable. ``Clears own null'' is \X\ when accuracy exceeds that method's own
1000-permutation shuffle-null 95\% upper bound, ``at bound'' when it equals it to three decimals,
and ``no'' otherwise. Method codes are expanded in Appendix~\ref{app:glossary}.""",
    "R3 -> B7 + 'at bound' 정의 + 약어 포인터", 1)

# ---------------------------------------------------------------- 4. 부록 detail 의 0.109
sub(r"""selection $0.640$. Two controls: ridge on PCA-24 and ridge on the raw $3584/4096$-dimensional
features give \emph{identical} scores (max abs.\ difference $6.0\times10^{-8}$), because at 30 rows
the feature matrix has rank $\le 29$; and the continuous \texttt{max\_drop} target instead of the
binary label lowers the score by $0.088$. The span of those five cells is $0.109$, whereas re-drawing
rows from the same design, labels and evaluation path gives a 95\% interval of width $0.49$--$0.76$
(200 draws per model) --- so we do not even claim the ordering.""",
    r"""selection $0.640$. Two controls: ridge on PCA-24 and ridge on the raw $3584/4096$-dimensional
features give \emph{identical} scores (max abs.\ difference $6.0\times10^{-8}$), because at 30 rows
the feature matrix has rank $\le 29$; and the continuous \texttt{max\_drop} target instead of the
binary label lowers the score by $0.088$. The span of those five cells is $\mathbf{0.232}$ (the
first four span $0.109$, which an earlier draft quoted as if it were all five), whereas re-drawing
rows from the same design, labels and evaluation path gives 95\% intervals of width $0.49$ to
$0.76$ (200 draws per model) --- so we do not even claim the ordering.""",
    "부록 span 0.109 -> 0.232", 1)

sub(r"""\#CMP4 & four classifiers & span $0.109$ & --- & classifier is not the cause \\""",
    r"""\#CMP4 & five classifiers & span $0.232$ & --- & classifier is not the cause \\""",
    "negatives 표 span", 1)

sub(r"""$0.49$--$0.76$ (200 draws per model) --- wider than any design difference we measured. That is why""",
    r"""$0.49$ to $0.76$ (200 draws per model) --- wider than any design difference we measured. That is why""",
    "구간 표기 (app:power)", 1)

# ---------------------------------------------------------------- 5. 심은 신호 표 확장
sub(r"""\caption{AUC recovered by the real probe pipeline when a signal of known size is planted in one
feature dimension, $n{=}33$ problems, PCA to 24 components, layer and $C$ chosen inside folds.}
\label{tab:power}
\begin{tabular}{rrrrr}
\toprule
feature dimension & $1\sigma$ & $3\sigma$ & $8\sigma$ & $20\sigma$ \\
\midrule
$10$ & $0.669$ & $0.996$ & $1.000$ & $1.000$ \\
$40$ & $0.715$ & $0.873$ & $0.927$ & $0.946$ \\
$400$ & $0.515$ & $0.585$ & $0.685$ & $\mathbf{0.696}$ \\
\bottomrule
\end{tabular}
\end{table}""",
    r"""\caption{AUC recovered by the real probe pipeline when a signal of known size is planted in one
feature dimension. $n{=}33$ problems with the actual label vector (robust 20 / spurious 13); the
pipeline standardises, reduces to 24 principal components inside each training fold, and selects
$C$ inside folds, exactly as for a real probe. $\sigma$ is one standard deviation of a single
feature: $X \sim \mathcal{N}(0,1)^{n \times d}$ with $\sigma$ added to column 0 of the robust rows.
\textbf{$d$ is the planted feature dimension, not the PCA component count} --- those are different
stages of the same pipeline. Cells are mean $\pm$ s.d.\ over 5 seeds; the $d \le 400$ single-seed
row reproduces the earlier three-row version of this table exactly (12 of 12 cells).}
\label{tab:power}
\begin{tabular}{rllll}
\toprule
feature dim.\ $d$ & $1\sigma$ & $3\sigma$ & $8\sigma$ & $20\sigma$ \\
\midrule
$10$             & $0.618 \pm 0.122$ & $0.935 \pm 0.016$ & $0.996 \pm 0.005$ & $0.999 \pm 0.002$ \\
$24$             & $0.560 \pm 0.068$ & $0.785 \pm 0.100$ & $0.953 \pm 0.031$ & $0.975 \pm 0.024$ \\
$40$             & $0.588 \pm 0.038$ & $0.772 \pm 0.018$ & $0.871 \pm 0.031$ & $0.876 \pm 0.052$ \\
$400$            & $0.516 \pm 0.121$ & $0.565 \pm 0.124$ & $0.572 \pm 0.137$ & $0.582 \pm 0.109$ \\
$3584$ (Skywork) & $0.527 \pm 0.076$ & $0.545 \pm 0.082$ & $0.518 \pm 0.096$ & $\mathbf{0.534 \pm 0.088}$ \\
$4096$ (others)  & $0.480 \pm 0.101$ & $0.485 \pm 0.096$ & $0.509 \pm 0.102$ & $\mathbf{0.525 \pm 0.111}$ \\
\bottomrule
\end{tabular}
\end{table}

The row that matters is the last two: at the dimensionality our features actually have, a $20\sigma$
planted signal is recovered at $0.53 \pm 0.09$, i.e.\ indistinguishable from chance. This is a
property of $n{=}33$ with thousands of features, not of any particular hypothesis, and it is the
reason a below-chance AUC in this report is never read as evidence about a feature's direction
(\S\ref{sec:checkpoints}c). It also contains its own warning: a \emph{single} seed of the $d{=}3584$
row gave $0.369$, which we would have been entitled to call ``far below chance'' had we not run
five. \cmt{%s}{\texttt{cr\_planted\_dims.txt}}""" % CR,
    "심은 신호 표 확장 (실제 차원 + 시드 평균)", 1)

# ---------------------------------------------------------------- 6. 새 부록 셋 삽입
NEW = r"""
\section{Method codes used in Table~\ref{tab:honest}}
\label{app:glossary}
Every code in Table~\ref{tab:honest} in one line, so the body can refer to them without defining
them twice. All operate on the organisers' 33 problem-level labels unless noted.

\begin{center}\small
\begin{tabular}{lp{10.6cm}}
\toprule
code & what it computes \\
\midrule
P1 & Logistic probe on the hidden state of the \emph{problem text} (no generation), mean-pooled over
problem tokens, one probe per model, scores averaged over models. \\
P2--P3 & The mid-generation probe of \S\ref{sec:setup}. P2 re-fits on the organisers' labels;
P3 freezes the weights fitted on ours and applies them (``transfer''). \\
P4 & P3's score with the decision rule changed: instead of a fixed threshold, call the top half of
each model's call ``robust''. \\
P5 & P3's score averaged, rank for rank and weight $1{:}1$, with the problem-length score --- i.e.\
each problem gets $\tfrac{1}{2}(\mathrm{rank}_{\text{probe}} + \mathrm{rank}_{\text{length}})$. \\
P5a--P5b & Ablations of P3's per-model partition: P5a scores every problem with \emph{one} model's
probe; P5b replaces the three per-model thresholds with a single shared one. \\
P6 & \emph{Mass-mean} probe: the direction is simply the difference of class means,
$w = \mu_{\text{robust}} - \mu_{\text{spurious}}$, with no fitted coefficients; the score is
$w^\top x$ after standardisation. Fitted on our labels, transferred. \\
P7 & Per-fold univariate selection: inside each training fold, keep the 24 raw dimensions most
correlated with the label, then fit the same logistic. Exploratory. \\
\midrule
B1 & Three features of the token-entropy trajectory of a short generation (mean over the first
quarter, slope, mean over the last quarter), combined by one logistic fit. \\
B2 & \emph{Logit lens}: the fraction of the depth at which the model's answer token first exceeds
probability $0.5$ when each layer's hidden state is decoded through the output head. \\
B3 & Cut the chain of thought at 512 tokens, force an answer, and measure how often perturbed
versions of the problem give the same forced answer as the original. \\
B4 & As B3 at 1024 tokens with 3 samples, scored as accuracy drop against the \emph{pseudo-gold}
(the majority answer of the original samples) rather than against agreement. \\
B5 & Self-disagreement of three original samples --- no perturbation and no gold needed. \\
B6 & Fit a direction predicting original accuracy on 156 held-out rows, then project the 33 once. \\
B7 & As B4 but scored against \textbf{gold} answers, which exist for 19 of our own problems; both
pre-registered signs reported. \\
\midrule
D1 & Faithful replication of the label definition at test time: $N{=}4$ samples, $K{=}6$
answer-preserving perturbations, majority rule, truncated samples excluded, cap 24576. \\
\midrule
H1--H5 & \emph{Natural termination}: a problem is robust if at least half its attempts finish inside
the token cap. H1--H3 are per model at cap 12288, H4 their mean, H5 the routing hybrid. \\
\bottomrule
\end{tabular}
\end{center}

\section{Case-level results, per model}
\label{app:case}
Table~\ref{tab:honest} is problem-level. The grader scores \emph{cases}, so we give the same
methods at case level, split by model. The constant baseline is not $0.606$ here but $0.732$,
because one model supplies 37 of the 71 labelled cases.

\begin{center}\small
\begin{tabular}{lrrrrr}
\toprule
\texttt{model\_id} & cases & robust rate & constant & length rule & probe \\
\midrule
\texttt{Qwen/Qwen3.5-4B}                     & 12 & $0.667$ & $0.667$ & $0.500$ & $0.500$\,$^{\dagger}$ \\
\texttt{Skywork/Skywork-OR1-Math-7B}          &  3 & $0.667$ & $0.667$ & $0.667$ & $0.667$ \\
\texttt{allenai/Olmo-3-7B-Think}              &  9 & $0.778$ & $0.778$ & $0.778$ & $0.444$ \\
\texttt{deepseek-ai/DeepSeek-R1-0528-Qwen3-8B}& 10 & $0.700$ & $0.700$ & $0.700$ & $0.400$ \\
\texttt{openai/gpt-oss-120b}                  & 37 & $0.757$ & $0.757$ & $0.757$ & $0.757$\,$^{\dagger}$ \\
\midrule
all cases                                     & 71 & $0.732$ & $\mathbf{0.732}$ & $0.704$ & $0.620$ \\
\bottomrule
\end{tabular}
\end{center}
\noindent$^{\dagger}$ no probe weights exist for this model, so the submission falls back to the
length rule, exactly as it would at test time. The probe column uses each model's own weights and
its own fixed threshold. Two readings: the constant baseline is \emph{model-specific} (robust rates
$0.667$ to $0.778$), so a single ``$0.606$'' should not be quoted across models; and the probe is
below the constant on every model that has weights, which is the threshold miscalibration of
\S\ref{app:subs} seen per model. Three of the five models carry fewer than eleven cases, where one
case moves accuracy by $0.1$ or more, so we do not compare models to each other here.
\cmt{%s}{\texttt{cr\_case\_level.txt}}

\section{Reproducing the numbers}
\label{app:repro}
\paragraph{Where each number comes from.} Every table and figure maps to one script and one
committed log. The repository's \texttt{README} carries this same table.

\begin{center}\small
\begin{tabular}{llll}
\toprule
table / figure & script & log under \texttt{experiments/results/} & commit \\
\midrule
Table~\ref{tab:resolution} rows 1--3 & \texttt{analysis/cr\_layer\_matched.py} & \texttt{cr\_layer\_matched.txt} & \texttt{%s} \\
 & \texttt{analysis/org\_sub2048\_transfer.py} & \texttt{org\_sub2048\_transfer.txt} & \texttt{612707b} \\
 & \texttt{analysis/org\_train\_eval.py} & \texttt{org\_train\_report.txt} & \texttt{a1e7498} \\
Table~\ref{tab:resolution} baselines & \texttt{analysis/cr\_baselines93.py} & \texttt{cr\_baselines93.txt} & \texttt{%s} \\
Figure~\ref{fig:maxdrop} & \texttt{analysis/cr\_fig\_maxdrop.py} & \texttt{cr\_fig\_maxdrop.txt} & \texttt{%s} \\
Table~\ref{tab:stability} & \texttt{analysis/aaai\_label\_repro.py} & \texttt{aaai/label\_repro.txt} & \texttt{c43d24d} \\
 & \texttt{analysis/temp\_sens\_eval.py} & \texttt{temp\_sens\_report.txt} & \texttt{261131c} \\
 & \texttt{analysis/dsrelabel\_compare.py} & \texttt{dsrelabel\_compare.txt} & \texttt{0b72579} \\
Table~\ref{tab:honest} probes & \texttt{analysis/probe\_gen\_eval.py} & \texttt{probe\_gen\_report\_supp\_w2048.txt} & \texttt{58b2e7d} \\
Table~\ref{tab:honest} behaviour & \texttt{analysis/ttp\_eval.py} \emph{et al.} & \texttt{ttp\_report.txt}, \texttt{ttp\_r3\_report.txt} & \texttt{f79c33f} \\
Table~\ref{tab:honest} H-FIN & \texttt{analysis/hfin\_eval.py} & \texttt{hfin\_report.txt} & \texttt{98d20b7} \\
Table~\ref{tab:power} & \texttt{analysis/cr\_planted\_dims.py} & \texttt{cr\_planted\_dims.txt} & \texttt{%s} \\
Table~\ref{tab:negatives} & per-hypothesis scripts & one log per row, named in the row & various \\
Appendix~\ref{app:case} & \texttt{analysis/cr\_case\_level.py} & \texttt{cr\_case\_level.txt} & \texttt{%s} \\
classifier span & \texttt{analysis/cmp4\_eval.py}, \texttt{p1\_lit.py} & \texttt{cmp4\_report.txt}, \texttt{p1\_lit\_report.txt} & \texttt{9c7a10e} \\
label rule 82/82 & \texttt{analysis/org\_label\_rule.py} & \texttt{org\_label\_rule.txt} & \texttt{8adae75} \\
row resampling & \texttt{analysis/probe\_subset\_shift.py} & \texttt{probe\_subset\_shift.txt} & \texttt{f730878} \\
label audit & \texttt{analysis/label\_audit.py} & \texttt{label\_audit.txt} & \texttt{e0feda3} \\
budgets & \texttt{analysis/ttp\_budget.py}, \texttt{hfin\_smoke.py} & \texttt{ttp\_budget.txt}, \texttt{hfin\_smoke.txt} & \texttt{0fe94a2} \\
\bottomrule
\end{tabular}
\end{center}

\paragraph{Data, pinned.} Organisers' labels: Hugging Face \texttt{aimo-interp/train-main-v2}
(82 rows), cached in the release as \texttt{experiments/results/train-main-v2.parquet}. Our own
problems: \texttt{AI-MO/aimo-validation-aime} (\texttt{data/train-00000-of-00001.parquet}) and
\texttt{EleutherAI/hendrycks\_math} level 5 (\texttt{\{subject\}/test-00000-of-00001.parquet}),
de-duplicated against the organisers' problems before use --- the resulting overlap is exact-match 0
and maximum 8-gram Jaccard $0.000$. Judged models are the five named by the organisers; we label
three of them. \textbf{The organisers' validation labels and the cached activations are not
redistributed}: the release ships code and logs, and the commands below regenerate the caches.

\paragraph{What it costs to regenerate.} The release omits $3.5$\,GB of \texttt{.npz} feature caches
(six files exceed GitHub's 100\,MB limit). Regenerating them needs two steps and roughly one
GPU-hour per model family:
\begin{itemize}\itemsep1pt
\item \emph{Greedy continuations} (one per problem, cap 32768): 102 sequences across three models
took $0.69$\,h on one H100 (\texttt{experiments/runpod/jobs/genprobe.py}).
\item \emph{Feature extraction} (one forward pass per problem, no generation, 4-bit): $404$\,s for
55 problems on one laptop RTX 2000 Ada (8\,GB), i.e.\ $\approx 7$\,s per problem per model
(\texttt{experiments/probe\_pilot.py}, \texttt{experiments/probe\_gen.py}).
\end{itemize}
Everything downstream of the caches --- every table and figure in this report --- runs on CPU in
minutes, and the five camera-ready calculations added no GPU time at all.

"""
sub(r"""\section{Submissions}
\label{app:subs}""", NEW % (CR, CR, CR, CR, CR, CR) + r"""\section{Submissions}
\label{app:subs}""", "부록 신설: 약어 · 사례단위 · 재현 대응표", 1)


def main():
    t = TEX.read_text(encoding="utf-8")
    for item in E:
        old, new, tag, n = item
        c = t.count(old)
        if c != n:
            raise SystemExit(f"[FAIL] '{tag}' 가 {c}회 매칭 ({n}회여야 한다)")
        t = t.replace(old, new)
        print(f"  OK  {tag}" + (f"  ({n}회)" if n > 1 else ""))
    TEX.write_text(t, encoding="utf-8")
    #  남은 해시 점검 — 본문에 \texttt{해시} 로 남은 것이 없는지
    body = t.split(r"\section{Method codes")[0]
    left = re.findall(r"\\cmt\{([0-9a-f]{6,})\}", body)
    print(f"\n본문 \\cmt 호출 {len(left)}개 — 모두 해시를 **찍지 않는다**(매크로 재정의)")
    print(f"{len(E)}개 치환 완료 -> {TEX}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
