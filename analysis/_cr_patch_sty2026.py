r"""2026 공식 양식으로 전환 + 바닥글을 **규정된 방법**으로 고친다 + 제목 줄바꿈.

왜 임의 문구를 쓰지 않나. 1쪽 바닥글이 "39th ... (NeurIPS 2025)" 로 찍힌 것은 내가 2026 양식이
없다고 **틀리게** 판단해 2025판으로 빌드했기 때문이다. 2026판은 있다:
  https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip
(옛 이름 `Styles.zip` 만 두드려 보고 404 를 보고 없다고 단정했다 — 그게 오류였다.)
그 양식에는 워크숍용 트랙 옵션이 **규정돼 있다**: `sglblindworkshop`(단일맹검 워크숍, 저자명 표시)
+ `\workshoptitle{...}` → 바닥글이 "40th ... (NeurIPS 2026). Workshop: <제목>." 으로 찍힌다.
학회 공식 문구를 손으로 바꾸는 것보다 이게 맞다.

폴백 빌드에서도 깨지지 않게 `\workshoptitle` 에 no-op 기본값을 둔다(양식이 올라오면 양식 것이 쓰인다).
"""
from __future__ import annotations

import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"

OLD_SWITCH = ("% [NEURIPS] replace the two lines below with:\n"
              "%   \\usepackage[final,nonatbib]{neurips_2026}      % 'nonatbib' is required -- see above\n")
NEW_SWITCH = ("% [NEURIPS] replace the two lines below with:\n"
              "%   \\usepackage[sglblindworkshop,final,nonatbib]{neurips_2026}\n"
              "% The track option is NOT optional (the 2026 style dies at \\maketitle without one), and\n"
              "% 'sglblindworkshop' is the one that matches this venue: it shows author names and prints\n"
              "% \"... (NeurIPS 2026). Workshop: <workshoptitle>.\" in the first-page footer. Using 'main'\n"
              "% instead prints the main-conference line, which is wrong for a workshop report.\n")

OLD_HEAD = (
    "%  MEASURED 2026-11-29 with the official neurips_2025.sty and neurips_2024.sty:\n")
NEW_HEAD = (
    "%  The 2026 template IS published, under a new file name -- not Styles.zip:\n"
    "%    https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip\n"
    "%    (contains neurips_2026.sty; linked from aimo-interp.github.io rule 4 and the NeurIPS 2026 CFP)\n"
    "%  MEASURED 2026-11-29 with neurips_2026.sty (and cross-checked on 2025/2024):\n")

#  바닥글 제목 + 폴백용 no-op
ANCHOR = "\\author{Minju Yang}\n"
WSTITLE = ("%  Footer text for the workshop track option. Harmless when the fallback preamble is used:\n"
           "%  \\providecommand only defines it if the style has not.\n"
           "\\providecommand{\\workshoptitle}[1]{}\n"
           "\\workshoptitle{AIMO Interpretability Challenge}\n")

#  제목 줄바꿈 — 'overestimate' 한 단어만 둘째 줄에 남지 않게 끊는 자리를 옮긴다
OLD_TITLE = ("\\title{Measuring a measurement: self-generated labels can overestimate\\\\\n"
             "probe performance on reasoning robustness}")
NEW_TITLE = ("\\title{Measuring a measurement: self-generated labels\\\\\n"
             "can overestimate probe performance on reasoning robustness}")


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    for old, new in ((OLD_SWITCH, NEW_SWITCH), (OLD_HEAD, NEW_HEAD), (OLD_TITLE, NEW_TITLE)):
        if t.count(old) != 1:
            raise SystemExit("일치 %d 건: %r" % (t.count(old), old[:70]))
        t = t.replace(old, new, 1)
    if "\\workshoptitle{" not in t.split("\\begin{document}")[0] or "providecommand{\\workshoptitle}" not in t:
        if t.count(ANCHOR) != 1:
            raise SystemExit("저자 줄 일치 %d 건" % t.count(ANCHOR))
        t = t.replace(ANCHOR, ANCHOR + WSTITLE, 1)
    TEX.write_text(t, encoding="utf-8")
    print("OK   2026 양식 안내 · 워크숍 바닥글 제목 · 제목 줄바꿈")
    return 0


if __name__ == "__main__":
    sys.exit(main())
