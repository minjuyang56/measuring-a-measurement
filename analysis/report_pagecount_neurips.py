r"""공식 NeurIPS 양식을 얹었을 때의 쪽수를 잰다 (제출 전 마지막 관문).

왜 따로 두나. 본문 `reports/aimo_interp_report.tex` 는 양식 파일을 커밋하지 않는다는 집 규칙
때문에 폴백 프리앰블(`geometry margin=1in` + `times`)로 돈다. 그 폴백은 본문 폭이 **6.5in**
이고 NeurIPS 양식은 **5.5in** 이라, 쪽수가 그대로일 이유가 없다. 그래서 '양식을 얹은 사본' 을
**스크래치패드에서만** 만들어 재고, 저장소의 .tex·로그·PDF 는 **건드리지 않는다**.

쓰는 것: `report_pagecount.make_cut`(Limitations 앞까지 자르는 그 함수)와 `pages`를 그대로
import 한다 — 경계 규칙을 베껴 적으면 두 숫자가 어긋난다.

양식 파일은 인자로 받는다(`--sty`). 2026판은 아직 공개되지 않아 2025판으로 재면 그 사실을
보고에 적는다 — 해마다 본문 상자(5.5in x 9in)는 같지만 **확인된 2026 값은 아니다**.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from report_pagecount import abs_words, make_cut, pages  # noqa: E402

#  엔진은 본 검사기와 같은 규약으로 고른다(TECTONIC 환경변수).
ENGINE = os.environ.get("TECTONIC", "tectonic")

SRC = ROOT / "reports" / "aimo_interp_report.tex"
FIG = ROOT / "reports" / "fig_maxdrop.pdf"
BS = chr(92)

#  폴백 프리앰블의 두 줄 — 주석의 [NEURIPS] 지시가 가리키는 그 줄이다
FALLBACK = (BS + "usepackage[margin=1in]{geometry}\n" + BS + "usepackage{times}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sty", required=True, help="neurips_YYYY.sty 경로")
    ap.add_argument("--work", default=None, help="작업 디렉터리(기본: sty 옆의 build/)")
    ap.add_argument("--option", default="final",
                    help="양식 옵션. 카메라레디는 final(저자 표시·줄번호 없음)")
    a = ap.parse_args()

    sty = Path(a.sty)
    if not sty.exists():
        raise SystemExit("양식 파일이 없다: %s" % sty)
    name = sty.stem                      # neurips_2025
    work = Path(a.work) if a.work else sty.parent / "build"
    work.mkdir(parents=True, exist_ok=True)

    src = SRC.read_text(encoding="utf-8")
    if src.count(FALLBACK) != 1:
        raise SystemExit("폴백 프리앰블 두 줄을 못 찾았다 — [NEURIPS] 주석의 그 줄이 바뀌었는지 확인")
    swapped = src.replace(FALLBACK, BS + "usepackage[%s]{%s}" % (a.option, name), 1)

    shutil.copy2(sty, work / sty.name)
    shutil.copy2(FIG, work / FIG.name)
    full = work / "paper.tex"
    full.write_text(swapped, encoding="utf-8")
    cut = work / "counted_only.tex"
    cut.write_text(make_cut(swapped), encoding="utf-8")

    print("# 공식 양식을 얹은 쪽수 — %s [%s]" % (sty.name, a.option))
    print("=" * 84)
    print("  원본 .tex 는 건드리지 않았다. 작업 사본: %s" % full)
    print("  요약 단어수 %d" % abs_words(swapped))
    print("  쪽수 계산 구역(Abstract + 1~7절): %s" % pages(ENGINE, cut))
    print("  전체 PDF                      : %s" % pages(ENGINE, full))
    log = work / "paper.log"
    if log.exists():
        txt = log.read_text(encoding="utf-8", errors="replace")
        print("  Overfull %d건 · Underfull %d건"
              % (len(re.findall(r"Overfull", txt)), len(re.findall(r"Underfull", txt))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
