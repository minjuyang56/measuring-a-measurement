r"""백슬래시가 먹힌 LaTeX 명령 잔해를 찾는다 — 조용히 통과하는 종류의 손상이다.

사고: `Table~\ref{tab:honest}` 가 heredoc 을 거치며 `\r` 로 해석돼 **CR + "ef{tab:honest}"**
가 됐다. LaTeX 는 그것을 평범한 글자로 조판하므로 **오류 0 · 미정의 참조 0 으로 통과한다**.
쪽수 검사도, 숫자 검사도 못 잡는다. 그래서 전용 스캐너가 필요하다.

찾는 것 둘:
  1. **외톨이 CR** — CRLF 줄끝이 아닌 CR. `\r` 가 글자로 변한 자리다.
  2. **백슬래시 없는 명령 잔해** — `ef{`, `extbf{`, `exttt{`, `imes`, `able~` 등
     (`\r`→CR+ef, `\t`→TAB+extbf 처럼 앞 글자만 먹힌 흔적).
탐지만 한다. 고치는 것은 사람이 결정한다 — 자동 치환하면 본문을 더 망칠 수 있다.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

BS = chr(92)
CR = chr(13)
LF = chr(10)
TAB = chr(9)

#  (이름, 정규식) — 백슬래시가 앞에 없는 경우만
PATS = [
    ("ef{  (\\ref)", r"(?<![" + BS + BS + r"A-Za-z])ef\{"),
    ("extbf{ (\\textbf)", r"(?<![" + BS + BS + r"A-Za-z])extbf\{"),
    ("exttt{ (\\texttt)", r"(?<![" + BS + BS + r"A-Za-z])exttt\{"),
    ("extit{ (\\textit)", r"(?<![" + BS + BS + r"A-Za-z])extit\{"),
    ("imes   (\\times)", r"(?<![" + BS + BS + r"A-Za-z])imes(?![A-Za-z])"),
    ("able~  (\\Table?)", r"(?<![" + BS + BS + r"A-Za-z])able~"),
    ("extsc{ (\\textsc)", r"(?<![" + BS + BS + r"A-Za-z])extsc\{"),
    ("op     (\\top)", r"(?<![" + BS + BS + r"A-Za-z])oprule"),
]


def scan(path: Path) -> int:
    raw = path.read_bytes()
    txt = raw.decode("utf-8", errors="replace")
    bad = 0

    # 1) 외톨이 CR
    lone = [i for i, ch in enumerate(txt)
            if ch == CR and (i + 1 >= len(txt) or txt[i + 1] != LF)]
    for i in lone:
        bad += 1
        a = max(0, i - 50)
        print("  외톨이 CR @%d: ...%s" % (i, txt[a:i + 40].replace(CR, "<CR>").replace(LF, "<LF>")))

    # 2) 외톨이 TAB (\t 가 글자로 변한 자리 — 들여쓰기 탭과 구분해 줄 중간만 본다)
    for m in re.finditer(TAB, txt):
        line_start = txt.rfind(LF, 0, m.start()) + 1
        if txt[line_start:m.start()].strip():
            bad += 1
            print("  줄 중간 TAB @%d: ...%s" % (m.start(), txt[max(0, m.start() - 45):m.start() + 35]))

    # 3) 명령 잔해
    for name, pat in PATS:
        for m in re.finditer(pat, txt):
            bad += 1
            a = max(0, m.start() - 45)
            print("  %-18s @%d: ...%s" % (name, m.start(),
                                          txt[a:m.end() + 30].replace(CR, "<CR>").replace(LF, "<LF>")))
    return bad


def main() -> int:
    args = sys.argv[1:] or ["reports/aimo_interp_report.tex"]
    total = 0
    for a in args:
        p = Path(a)
        if not p.exists():
            raise SystemExit("없는 파일: %s" % p)
        print("== %s" % p)
        n = scan(p)
        print("   손상 후보 %d건" % n)
        total += n
    print("\n총 %d건" % total)
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
