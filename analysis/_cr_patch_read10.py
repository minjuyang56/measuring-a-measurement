r"""부록의 남은 Overfull hbox 를 없앤다 (7.3 마무리).

긴 데이터 경로 둘에 줄바꿈 허용자를 넣고, 부록 전체에 `\sloppy` 를 적용해 남은 소량(2.9pt ·
13.1pt)을 흡수한다. `\sloppy` 는 **쪽수 계산 구역 밖**(\appendix 뒤)에만 걸리므로 본문 조판은
그대로다. 내용은 하나도 바뀌지 않는다.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "reports" / "aimo_interp_report.tex"
BS = chr(92)

EDITS = [
    ("cached in the release as " + BS + "texttt{experiments/results/train-main-v2.parquet}.",
     "cached in the release as\n" + BS + "texttt{experiments/results/}" + BS + "allowbreak"
     + BS + "texttt{train-main-v2.parquet}.",
     "train-main-v2 경로"),
    (BS + "texttt{AI-MO/aimo-validation-aime} (" + BS + "texttt{data/train-00000-of-00001.parquet})",
     BS + "texttt{AI-MO/aimo-validation-aime}\n(" + BS + "texttt{data/}" + BS + "allowbreak"
     + BS + "texttt{train-00000-of-00001.parquet})",
     "aime 경로"),
    (BS + "appendix\n",
     BS + "appendix\n%  부록은 쪽수 계산 구역 밖이다. 긴 파일 경로가 많아 \\sloppy 로 넘침을 흡수한다.\n"
     + BS + "sloppy\n",
     "부록 \\sloppy"),
]


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    done, skip = [], []
    for old, new, tag in EDITS:
        if t.count(old) == 1 and new not in t:
            t = t.replace(old, new, 1)
            done.append(tag)
        elif new.split("\n")[0] in t and (BS + "sloppy" in t or tag != "부록 \\sloppy"):
            skip.append(tag)
        else:
            raise SystemExit("매칭 실패: %s (count=%d)" % (tag, t.count(old)))
    TEX.write_text(t, encoding="utf-8")
    print("OK   " + " · ".join(done) + ((" | skip " + " · ".join(skip)) if skip else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
