r"""가독성 지시문 (1.7)(6.3)(7.3) — 코드 이름 충돌 · 그림 캡션 · 부록 G 글자 잘림.

(1.7) 표 2 의 자연종료 행 H1--H5 를 **T1--T5** 로 바꾼다. 표 3 의 H1--H23(가설 번호)은
      그대로 둔다 — 같은 글자가 두 뜻이던 것이 문제였다. 바꾸는 줄을 **정확한 문자열로** 지정해
      표 3 쪽(679~681행)을 건드리지 않는다.
(6.3) 그림 1 캡션 첫 문장을 결론으로 바꾼다.
(7.3) 부록 G 매핑표가 넘친다(Overfull hbox 4건). 표를 **줄바꿈 가능한 p{} 칸**으로 바꾸고
      긴 경로에 줄바꿈 허용자를 넣는다. 내용은 그대로다.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "reports" / "aimo_interp_report.tex"
BS = chr(92)
NL = chr(10)

EDITS: list[tuple[str, str, str]] = [
    # ---- (1.7) 표 2 자연종료 행 ----
    ("H1 & cap 12288, DeepSeek", "T1 & cap 12288, DeepSeek", "T1"),
    ("H2 & cap 12288, Skywork", "T2 & cap 12288, Skywork", "T2"),
    ("H3 & cap 12288, Olmo", "T3 & cap 12288, Olmo", "T3"),
    ("H4 & " + BS + ";3-model mean", "T4 & " + BS + ";3-model mean", "T4"),
    ("H5 & " + BS + ";per-model routing hybrid (H2, H3 + length elsewhere)",
     "T5 & " + BS + ";per-model routing hybrid (T2, T3 + length elsewhere)", "T5"),
    # ---- 부록 E 용어표 ----
    ("H1--H5 & " + BS + "emph{Natural termination}",
     "T1--T5 & " + BS + "emph{Natural termination}", "부록 E 표제"),
    ("the token cap. H1--H3 are per model at cap 12288, H4 their mean, H5 the routing hybrid.",
     "the token cap. T1--T3 are per model at cap 12288, T4 their mean, T5 the routing hybrid.",
     "부록 E 설명"),
    # ---- (6.3) 그림 1 캡션 첫 문장 ----
    ("""\\caption{Both panels show the same statistic under the same two thresholds, with the withheld band
shaded. The organisers' 82 cases take 35 distinct values on a $0.01$ grid, 11 of them inside the
band; our 93 labels take 8 distinct values on a $0.125$ grid and none inside it, because the band is
excluded when we build labels.""",
     """\\caption{Our labels can take only 8 values; the organisers' take 35. Both panels show the same
statistic under the same two thresholds, with the withheld band shaded: the organisers' 82 cases
take 35 distinct values on a $0.01$ grid, 11 of them inside the band, and our 93 labels take 8
distinct values on a $0.125$ grid with none inside it, because we exclude the band when we build
labels.""", "그림 1 캡션"),
    # ---- (7.3) 부록 G 매핑표를 줄바꿈 가능하게 ----
    ("""\\begin{center}\\small
\\begin{tabular}{llll}
\\toprule
table / figure & script & log under \\texttt{experiments/results/} & commit \\\\""",
     """\\begin{center}\\scriptsize
\\begin{tabular}{@{}p{0.19\\textwidth}p{0.28\\textwidth}p{0.33\\textwidth}l@{}}
\\toprule
table / figure & script & log under \\texttt{experiments/results/} & commit \\\\""",
     "부록 G 표 p{} 칸"),
    # ---- (7.3) 넘치는 긴 경로 둘 ----
    ("\\texttt{EleutherAI/hendrycks\\_math} level 5 (\\texttt{\\{subject\\}/test-00000-of-00001.parquet}),",
     "\\texttt{EleutherAI/hendrycks\\_math} level 5\n(\\texttt{\\{subject\\}/}\\allowbreak\\texttt{test-00000-of-00001.parquet}),",
     "hendrycks 경로 줄바꿈"),
    ("(\\texttt{experiments/probe\\_pilot.py}, \\texttt{experiments/probe\\_gen.py}).",
     "(\\texttt{experiments/}\\allowbreak\\texttt{probe\\_pilot.py},\n\\texttt{experiments/}\\allowbreak\\texttt{probe\\_gen.py}).",
     "probe 경로 줄바꿈"),
]


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    done, skip = [], []
    for old, new, tag in EDITS:
        n = t.count(old)
        if n == 1:
            t = t.replace(old, new, 1)
            done.append(tag)
        elif t.count(new) >= 1:
            skip.append(tag)
        else:
            raise SystemExit("매칭 %d회 — 중단: %s" % (n, tag))
    TEX.write_text(t, encoding="utf-8")
    print("OK   " + " · ".join(done))
    if skip:
        print("skip " + " · ".join(skip))
    #  표 3 의 H1~H5 가 살아 있는지 확인 (오치환 방지)
    for keep in ("H1 & batch median split", "H2 & difficulty", "H3 & problem pooling",
                 "H4 & external validation", "H5 & memorisation"):
        if keep not in t:
            raise SystemExit("표 3 의 행이 잘못 바뀌었다: " + keep)
    print("     게이트: 표 3 의 H1~H5(가설 번호) 다섯 행 그대로 확인")
    return 0


if __name__ == "__main__":
    sys.exit(main())
