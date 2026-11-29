r"""양식 전환 안내를 **측정으로 알게 된 내용**으로 고친다.

이번에 공식 양식을 실제로 얹어 보고 알게 된 셋을 .tex 머리 주석에 박는다:
  1. 옵션에 **`nonatbib` 가 필요하다** — 양식이 natbib 을 저자-연도 모드로 올리는데 이 파일의
     참고문헌은 손으로 쓴 번호식이라 "Bibliography not compatible with author-year citations"
     오류가 나고, 그 오류가 재실행을 멈춰 참조 71개가 미정의로 남는다.
  2. 2025판은 **트랙 옵션**(`main` 등)도 요구한다 — 없으면 `\@trackname` 미정의로 죽는다.
     2026판이 같은 요구를 할지는 모르니 둘을 다 적는다.
  3. 쪽수: 공식 양식(2025·2024 둘 다)에서 **쪽수 계산 구역 6쪽**으로 측정됐다.
또 쪽 예산 주석이 '<= 5 pages' 로 남아 있는데 카메라레디 지시는 6쪽이다 — 둘을 같이 적어
제출 전에 어느 쪽인지 확인하게 한다.
"""
from __future__ import annotations

import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"

OLD_HEAD = (
    "%  STYLE FILE: the official NeurIPS style is not vendored here (we do not commit\n"
    "%  third-party files). Drop neurips_2026.sty next to this file and switch the\n"
    "%  two lines marked [NEURIPS] below. Until then this compiles as an article at\n"
    "%  roughly the same density.\n")

NEW_HEAD = (
    "%  STYLE FILE: the official NeurIPS style is not vendored here (we do not commit\n"
    "%  third-party files). Drop neurips_2026.sty next to this file and switch the\n"
    "%  two lines marked [NEURIPS] below. Until then this compiles as an article at\n"
    "%  roughly the same density.\n"
    "%\n"
    "%  MEASURED 2026-11-29 with the official neurips_2025.sty and neurips_2024.sty:\n"
    "%    * the counted region is 6 pages under either (it is also 6 with the fallback),\n"
    "%      so the official style costs no extra page as the file now stands;\n"
    "%    * the option list needs 'nonatbib'. The style loads natbib in author-year mode\n"
    "%      and the bibliography here is hand-written and numeric, which raises\n"
    "%      'Bibliography not compatible with author-year citations'. That error stops\n"
    "%      the rerun, leaving 71 references undefined -- so it is not cosmetic;\n"
    "%    * neurips_2025.sty additionally requires a track option (e.g. 'main'), without\n"
    "%      which \\@trackname is undefined and the run dies at \\maketitle. Check whether\n"
    "%      the 2026 style wants one too.\n"
    "%  i.e. use  \\usepackage[final,nonatbib]{neurips_2026}  and add the track option if\n"
    "%  the 2026 style declares one. Re-run analysis/report_pagecount_neurips.py to confirm.\n")

OLD_BUD = ("%  PAGE BUDGET: <= 5 pages for Sections 1-7. The AI-usage statement,\n"
           "%  Limitations, References and Appendix are excluded by the call for reports.\n")

NEW_BUD = ("%  PAGE BUDGET: Sections 1-7 plus the abstract. The AI-usage statement,\n"
           "%  Limitations, References and Appendix are excluded by the call for reports.\n"
           "%  The call for reports says 5 pages; the camera-ready directive this revision\n"
           "%  follows says 6. The file is at 6 -- settle which limit applies before submitting.\n")

OLD_SWITCH = "% [NEURIPS] replace the two lines below with:  \\usepackage{neurips_2026}\n"
NEW_SWITCH = ("% [NEURIPS] replace the two lines below with:\n"
              "%   \\usepackage[final,nonatbib]{neurips_2026}      % 'nonatbib' is required -- see above\n")


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    for old, new in ((OLD_HEAD, NEW_HEAD), (OLD_BUD, NEW_BUD), (OLD_SWITCH, NEW_SWITCH)):
        if t.count(old) != 1:
            raise SystemExit("일치 %d 건: %r" % (t.count(old), old[:60]))
        t = t.replace(old, new, 1)
    TEX.write_text(t, encoding="utf-8")
    print("OK   양식 안내 3블록 갱신 (주석만 — 조판에 영향 없음)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
