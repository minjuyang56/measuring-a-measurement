r"""11/30 개정본: 쪽수 주석 확정 + **줄 번호 켜기**.

왜 lineno 를 직접 올리나. 결정 메일(2026-11-21)이 조건별로 "section and line numbers" 를
요구하는데, NeurIPS 양식의 `final` 옵션은 **저자명을 보이게 하고 줄 번호를 끈다**
(neurips_2025.sty:26-29 `\@neuripsfinaltrue` + `\@anonymousfalse`, 줄 번호는 :389 의 비-final
분기에서만 켠다). 저자명은 보여야 하므로 `final` 을 유지하고, 양식이 비-final 에서 쓰는
**같은 패키지**를 직접 올린다 → 모양이 공식 제출본의 줄 번호와 같다.

이 파일에 디스플레이 수식이 **0개**(align·equation·\\[ 전부 0)라 lineno 의 알려진 수식 충돌은
해당되지 않는다. 12/20 최종본에서는 아래 두 줄을 주석 처리하면 된다(한 곳만 고치면 끝나게 묶어 뒀다).
"""
from __future__ import annotations

import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"

OLD_BUD = ("%  PAGE BUDGET: Sections 1-7 plus the abstract. The AI-usage statement,\n"
           "%  Limitations, References and Appendix are excluded by the call for reports.\n"
           "%  The call for reports says 5 pages; the camera-ready directive this revision\n"
           "%  follows says 6. The file is at 6 -- settle which limit applies before submitting.\n")

NEW_BUD = ("%  PAGE BUDGET: <= 6 pages of main content -- abstract and Sections 1-7.\n"
           "%  Decision email 2026-11-21: \"The final version may use one additional page, for a\n"
           "%  total of six pages of main content, excluding references and appendix.\" The 5-page\n"
           "%  figure applied to the first submission. The AI-usage statement, Limitations,\n"
           "%  References and Appendix are excluded.\n")

ANCHOR = "\\providecommand{\\texorpdfstring}[2]{#1}\n"

LINENO = (
    "% [REVISION 2026-11-30] The decision email asks the response note to cite section AND LINE\n"
    "% numbers, but the style's 'final' option turns line numbers off while keeping author names\n"
    "% (neurips_2025.sty:26-29 vs :389). So we load the same package the style uses in its\n"
    "% non-final branch. Line numbers sit in the margin and do not change the page count --\n"
    "% measured, not assumed (see revision_log 18). **For the 2026-12-20 camera-ready, comment\n"
    "% out the two lines below.**\n"
    "\\usepackage{lineno}\n"
    "\\linenumbers\n")


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    if t.count(OLD_BUD) != 1:
        raise SystemExit("쪽 예산 주석 일치 %d 건" % t.count(OLD_BUD))
    t = t.replace(OLD_BUD, NEW_BUD, 1)

    if "\\linenumbers" in t:
        print("줄 번호가 이미 켜져 있다 (멱등)")
    else:
        if t.count(ANCHOR) != 1:
            raise SystemExit("프리앰블 앵커 일치 %d 건" % t.count(ANCHOR))
        t = t.replace(ANCHOR, ANCHOR + LINENO, 1)

    TEX.write_text(t, encoding="utf-8")
    print("OK   쪽수 주석 확정(6쪽, 결정 메일 인용) + lineno 적용")
    return 0


if __name__ == "__main__":
    sys.exit(main())
