r"""Appendix G 표: 줄 넘침(Overfull 7.70pt) 제거 + 커밋 열의 성격 명시 (지휘 항목 4).

넘침의 정체: 표는 `\resizebox` 안이지만 p{} 칸 **안에서** 줄이 넘친다 — 긴 `\texttt{}` 는
공백이 없어 끊을 자리가 없다. 이 저장소가 이미 쓰는 방식(`}\allowbreak\texttt{`)으로
분할점을 준다. `release_gap_report.py` 가 그 분할을 되붙여 읽으므로 공개 파일 대조는
그대로 작동한다(그 목적으로 만든 처리다).

커밋 열: 그 해시들은 **비공개 개발 히스토리**의 것이다. 공개 릴리스는 스냅샷이라 그
히스토리를 담지 않으므로, 열 머리에 (dev) 를 박아 공개 커밋과 섞이지 않게 한다.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

B = chr(92)
TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"
BRK = "}" + B + "allowbreak" + B + "texttt{"


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    lines = t.split("\n")

    #  표 구역만 손댄다 (1-기반 줄번호로 begin/end tabular 를 찾는다)
    beg = next(i for i, l in enumerate(lines)
               if l.startswith(B + "begin{tabular}{@{}p{0.19"))
    end = next(i for i in range(beg, len(lines)) if lines[i].startswith(B + "end{tabular}"))
    region = "\n".join(lines[beg:end + 1])
    before = region

    #  (1) \texttt{analysis/...}  — 이미 쪼갠 것(`analysis/}`)은 건드리지 않는다
    region = re.sub(re.escape(B + "texttt{analysis/") + r"(?!\})",
                    (B + "texttt{analysis/" + BRK).replace(B, B + B), region)

    #  (2) 가장 긴 로그 이름 하나 (31자, 끊을 자리 없음)
    old_log = B + "texttt{probe" + B + "_gen" + B + "_report" + B + "_supp" + B + "_w2048.txt}"
    new_log = (B + "texttt{probe" + B + "_gen" + B + "_report" + B + "_" + BRK
               + "supp" + B + "_w2048.txt}")
    if region.count(old_log) != 1:
        raise SystemExit("로그 이름 일치 %d 건" % region.count(old_log))
    region = region.replace(old_log, new_log, 1)

    #  (3) 커밋 열 머리
    old_hd, new_hd = "& commit " + B + B, "& commit (dev) " + B + B
    if region.count(old_hd) != 1:
        raise SystemExit("헤더 일치 %d 건" % region.count(old_hd))
    region = region.replace(old_hd, new_hd, 1)

    if region == before:
        raise SystemExit("바뀐 것이 없다")
    n_brk = region.count(BRK) - before.count(BRK)
    t = t.replace(before, region, 1)
    TEX.write_text(t, encoding="utf-8")
    print("OK   Appendix G 표: 분할점 +%d · 커밋 열 머리 (dev) 명시" % n_brk)
    return 0


if __name__ == "__main__":
    sys.exit(main())
