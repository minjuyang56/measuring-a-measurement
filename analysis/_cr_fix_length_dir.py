r"""방향 서술 오류 1건 수정 — 93행에서 길이는 공식 33과 **같은** 방향이다.

내가 패치에 적은 문장: "length ranks 0.332, 0.431, 0.207, i.e. **longer is robust** here,
the opposite of its direction on the organisers' 33".

**틀렸다.** 점수를 `+log(단어수)` 로 두었으므로 AUC < 0.5 는 robust 쪽이 **짧다**는 뜻이다.
직접 재서 확인: robust 평균 단어 45.2 / 50.5 / 43.3 vs spurious 83.2 / 73.9 / 64.0 —
세 모델 모두 robust 가 짧고, 이는 공식 33('짧을수록 robust')과 **같은** 방향이다.
(h23_length_proxy 의 '길수록 robust 0.372' 는 **다른 묶음**(Skywork k=4 88행)의 값이고,
그 부호 반전 주장은 거기서만 성립한다.)
"""
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"

OLD = (
    "destroyed our first probe (\\S\\ref{sec:checkpoints}a) and because \\texttt{base\\_acc} is the left-hand\n"
    "term of the label statistic and therefore the most direct leak available. As raw rankings rather\n"
    "than fitted scores these features also disagree across models --- length ranks $0.332$, $0.431$,\n"
    "$0.207$, i.e.\\ \\emph{longer is robust} here, the opposite of its direction on the organisers' 33\n"
    "--- which is the sign reversal \\S\\ref{sec:checkpoints}(a) uses as a confound test."
)
NEW = (
    "destroyed our first probe (\\S\\ref{sec:checkpoints}a) and because \\texttt{base\\_acc} is the left-hand\n"
    "term of the label statistic and therefore the most direct leak available. Length is weak here but\n"
    "not uninformative: as a raw ranking against $\\log(\\text{words})$ it scores $0.332$, $0.431$ and\n"
    "$0.207$, i.e.\\ \\emph{shorter is robust} in all three (robust problems average 43--51 words\n"
    "against 64--83), the same direction as on the organisers' 33. The probe clears it regardless."
)


def main():
    t = TEX.read_text(encoding="utf-8")
    c = t.count(OLD)
    if c != 1:
        raise SystemExit("매칭 %d회 (1회여야 한다)" % c)
    TEX.write_text(t.replace(OLD, NEW), encoding="utf-8")
    print("OK  방향 서술 수정 (longer -> shorter, 'opposite' -> 'same')")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
