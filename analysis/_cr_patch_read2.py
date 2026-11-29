r"""가독성 지시문 (1.5) — 본문의 파일 이름 꼬리표를 걷어낸다.

본문에 `\cmt{해시}{파일.txt}` 가 흩어져 있어 읽기 흐름이 끊긴다. 대응표는 부록 G 에 이미
한 곳으로 모여 있으므로 **본문(= \appendix 앞)에서만** 제거한다. 부록 쪽 \cmt 는 건드리지 않는다.

제거 규칙:
  * 중괄호 균형을 세어 `\cmt{..}{..}` 한 덩어리를 정확히 잘라낸다(정규식 안 쓴다 — 중첩 때문).
  * 그 줄이 **꼬리표만으로 이뤄져 있었다면 줄째 지운다**(빈 줄이 남으면 LaTeX 가 문단을 끊는다).
  * 꼬리표가 문장 끝에 붙어 있었다면 꼬리표만 지우고 꼬리 공백을 정리한다.
출처 주장이 약해지지 않게, 사전등록 문단에 **부록 G 를 한 번 가리키는 문장**을 넣는다.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "reports" / "aimo_interp_report.tex"
BS = chr(92)
CMT = BS + "cmt{"

POINTER_OLD = ("is labelled exploratory here and in the code.")
POINTER_NEW = ("is labelled exploratory here and in the code. Every table and figure below names the "
               "script,\nthe configuration and the committed log it comes from in "
               "Appendix~" + BS + "ref{app:repro}.")


def strip_cmt(line: str) -> tuple[str, int]:
    """그 줄에서 \cmt{..}{..} 덩어리를 모두 잘라낸다. (남은 줄, 제거 수)"""
    n = 0
    while True:
        i = line.find(CMT)
        if i < 0:
            return line, n
        j, depth, args = i + len(CMT) - 1, 0, 0
        while j < len(line):
            if line[j] == "{":
                depth += 1
            elif line[j] == "}":
                depth -= 1
                if depth == 0:
                    args += 1
                    if args == 2:
                        j += 1
                        break
                    # 두 번째 인자가 바로 이어지지 않으면 거기서 끝난 것으로 본다
                    if j + 1 >= len(line) or line[j + 1] != "{":
                        j += 1
                        break
            j += 1
        line = line[:i] + line[j:]
        n += 1


def main() -> int:
    src = TEX.read_text(encoding="utf-8")
    ap = src.find(BS + "appendix")
    if ap < 0:
        raise SystemExit("\\appendix 를 못 찾았다")
    head, tail = src[:ap], src[ap:]

    out, removed, dropped = [], 0, 0
    for line in head.splitlines():
        if CMT not in line:
            out.append(line)
            continue
        new, k = strip_cmt(line)
        removed += k
        rest = new.strip()
        if rest in ("", ",", ".", "·"):
            dropped += 1
            continue
        # 꼬리 공백·고아 구두점 정리
        rest = new.rstrip()
        while rest.endswith((" ,", " .", ",", "·")) and not rest.endswith(".."):
            if rest.endswith("·"):
                rest = rest[:-1].rstrip()
            elif rest.endswith(" ,") or rest.endswith(","):
                rest = rest.rstrip(",").rstrip()
            else:
                break
        out.append(rest)

    head2 = "\n".join(out)
    if POINTER_NEW.split("Every table")[1][:20] not in head2:
        if POINTER_OLD not in head2:
            raise SystemExit("사전등록 문단을 못 찾았다 — 부록 G 포인터를 못 넣었다")
        head2 = head2.replace(POINTER_OLD, POINTER_NEW, 1)
        print("OK   사전등록 문단에 부록 G 포인터 1문장 추가")

    TEX.write_text(head2 + "\n" + tail, encoding="utf-8")
    print("OK   본문 꼬리표 %d개 제거 · 꼬리표만이던 줄 %d개 삭제 (부록은 불변)" % (removed, dropped))
    return 0


if __name__ == "__main__":
    sys.exit(main())
