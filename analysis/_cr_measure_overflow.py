r"""쪽수 계산 구역의 **초과량**을 글자 수로 잰다 (감으로 자르지 않기 위해).

`report_pagecount.py` 가 만든 `reports/_counted_only.tex` 의 **끝에서부터** 조금씩 지워
6쪽이 되는 지점을 찾는다. 그 차이가 '본문에서 비워야 하는 양' 이다.
내용을 바꾸지 않는다 — 임시 파일에서만 자르고 원본은 건드리지 않는다.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--tex", default=str(ROOT / "reports" / "_counted_only.tex"),
                 help="잴 대상. 양식 사본을 재려면 그 build/counted_only.tex 를 준다")
_A, _ = _ap.parse_known_args()
SRC = Path(_A.tex)
ENGINE = os.environ.get("TECTONIC", "tectonic")


def pages(tex: str, work: Path) -> int:
    f = work / "probe.tex"
    f.write_text(tex, encoding="utf-8")
    r = subprocess.run([ENGINE, "-X", "compile", "--keep-logs", "--outdir", str(work), str(f)],
                       capture_output=True, text=True)
    log = (work / "probe.log")
    txt = log.read_text(encoding="utf-8", errors="replace") if log.exists() else (r.stdout + r.stderr)
    m = re.findall(r"\((\d+) pages?", txt)
    if not m:
        raise SystemExit("쪽수를 못 읽었다:\n" + txt[-1500:])
    return int(m[-1])


def main() -> int:
    if not SRC.exists():
        raise SystemExit("먼저 report_pagecount.py 를 돌려 _counted_only.tex 를 만들어라")
    src = SRC.read_text(encoding="utf-8")
    end = src.rfind(chr(92) + "end{document}")
    head, tail = src[:end], src[end:]

    #  대상 파일 **옆에서** 돈다 — 양식(.sty)과 그림이 거기 있다
    work = SRC.parent
    if True:
        base = pages(src, work)
        print("현재 쪽수: %d" % base)
        if base <= 6:
            print("초과 없음")
            return 0
        lo, hi = 0, len(head) // 3
        #  끝에서 cut 글자를 지웠을 때 6쪽이 되는 최소 cut 을 이분 탐색
        best = None
        while lo <= hi:
            mid = (lo + hi) // 2
            p = pages(head[:len(head) - mid] + tail, work)
            if p <= 6:
                best = mid
                hi = mid - 1
            else:
                lo = mid + 1
        if best is None:
            print("1/3 을 지워도 6쪽이 안 된다 — 블록 이동이 필요하다")
            return 0
        print("초과량 ≈ **%d자** (끝에서 그만큼 지우면 6쪽) — 약 %.1f줄"
              % (best, best / 95.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
