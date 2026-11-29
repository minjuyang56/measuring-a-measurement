r"""6쪽 복귀 3차 — **표 1 캡션**을 줄인다. 거기가 쪽을 밀고 있었다.

초과량이 세 번 연속 정확히 594자로 나왔다 = 끝 텍스트가 아니라 **플로트가 쪽을 넘긴다**.
이번에 커진 플로트는 표 1(캡션이 +310자). 그래서 본문을 더 깎는 대신 **캡션에서** 덜어낸다.

남기는 것: 탐색적 창 공개(지시 ②의 핵심) · 널 판정과 세 수치 · '모델평균' 정의.
부록으로 옮기는 것: 층 정합 설명의 수치(0.981/0.762/0.874 · 0.872)와 그 해석 — 이미
`Supporting detail` 이 가리키는 그 내용이다.
게이트: 파일 전체의 소수 숫자 집합 불변.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"
NUM = re.compile(r"\d\.\d{3,4}")

OLD = ("PCA-24 fitted inside training folds only, $\\ell_2$ logistic, class-balanced, $C$ by inner CV,\n"
       "problem-level folds, 1000-permutation shuffle null. \\textbf{Layer is matched at $L/2$ in all three\n"
       "probe rows}, because the organisers' side has only that layer extracted; with the layer instead\n"
       "chosen by inner CV from four candidates the first row reads $0.981/0.762/0.874$, model mean\n"
       "$0.872$, so the gap is not a layer-selection artefact. ``Model mean'' is the mean of the three per-model AUCs.\n")

NEW = ("PCA-24 fitted inside training folds only, $\\ell_2$ logistic, class-balanced, $C$ by inner CV,\n"
       "problem-level folds, 1000-permutation shuffle null. \\textbf{Layer is matched at $L/2$ in all\n"
       "three probe rows} because the organisers' side has only that layer; choosing it by inner CV\n"
       "instead leaves the gap intact (\\emph{Supporting detail}). ``Model mean'' is the mean of the\n"
       "three per-model AUCs.\n")

APPX = ("\\textbf{Layer matching in Table~\\ref{tab:resolution}.} All three probe rows use $L/2$ because\n"
        "only that layer was extracted on the organisers' side. With the layer chosen by inner CV from\n"
        "four candidates instead, row 1 reads $0.981/0.762/0.874$ with model mean $0.872$ --- so the\n"
        "gap between the two label sources is not a layer-selection artefact.\n")

APPX_ANCHOR = "\\paragraph{The first row's own shuffle null, and a test we first got wrong.}"


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    before = set(NUM.findall(t))
    if t.count(OLD) != 1:
        raise SystemExit("캡션 일치 %d 건" % t.count(OLD))
    t = t.replace(OLD, NEW, 1)
    if t.count(APPX_ANCHOR) != 1:
        raise SystemExit("부록 앵커 일치 %d 건" % t.count(APPX_ANCHOR))
    t = t.replace(APPX_ANCHOR, APPX + "\n" + APPX_ANCHOR, 1)
    lost = before - set(NUM.findall(t))
    if lost:
        raise SystemExit("숫자가 사라졌다: %s" % sorted(lost))
    TEX.write_text(t, encoding="utf-8")
    print("OK   표 1 캡션 축약 + 층 정합 상세를 부록으로 · 숫자 보존 %d개" % len(before))
    return 0


if __name__ == "__main__":
    sys.exit(main())
