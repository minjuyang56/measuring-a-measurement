r"""응답 노트가 가리킬 지점에 `\linelabel` 을 박는다 (결정 메일: 조건별 절·줄 번호).

왜 라벨인가. 줄 번호를 **손으로 세면 조판이 조금만 바뀌어도 전부 틀린다.** `lineno` 의
`\linelabel{key}` 는 그 줄 번호를 `.aux` 에 적어 주므로, 번호를 기계로 뽑아 노트에 넣을 수 있고
다음 빌드에서 자동으로 맞는다.

라벨은 **본문 텍스트 안**에만 넣는다 — 플로트(표·그림)는 lineno 가 번호를 매기지 않는다.
"""
from __future__ import annotations

import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"

#  (유일 일치 문자열, 라벨)  — 문자열 **뒤에** 라벨을 넣는다
ANCHORS: list[tuple[str, str]] = [
    ("\\paragraph{Terms.}", "ln:terms"),
    ("\\item \\textbf{Changing the classifier does not close the gap, and our decision thresholds "
     "match the organisers'.}", "ln:claims"),
    ("\\paragraph{The label rule, and which family it belongs to.}", "ln:rule"),
    ("\\textbf{$W{=}512$ was the pre-registered primary window", "ln:window"),
    ("\\paragraph{Budget, stated once.}", "ln:budget"),
    ("\\paragraph{And it is not reading length or solve rate.}", "ln:len93"),
    ("\\paragraph{Changing the classifier does not close the gap, and the thresholds match theirs.}",
     "ln:clf"),
    ("\\paragraph{(b) A label-stability test, because labels move when you re-run them.}", "ln:flip"),
    ("\\paragraph{(c) Do not read a multivariate fit's score as a single feature's direction.}",
     "ln:multi"),
    ("\\emph{Third, the inner cross-validation keeps saying the same thing}", "ln:power"),
    ("\\paragraph{The first row's own shuffle null, and a test we first got wrong.}", "ln:null1"),
    ("\\paragraph{Detail moved out of the body for the official style.}", "ln:moved"),
    ("\\paragraph{Where each number comes from.}", "ln:repro"),
]


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    if "\\linelabel{ln:terms}" in t:
        print("이미 박혀 있다 (멱등)")
        return 0
    for i, (needle, key) in enumerate(ANCHORS, 1):
        if t.count(needle) != 1:
            raise SystemExit("앵커 %d(%s): 일치 %d 건\n  %r" % (i, key, t.count(needle), needle[:70]))
        t = t.replace(needle, needle + "\\linelabel{%s}" % key, 1)
    TEX.write_text(t, encoding="utf-8")
    print("OK   줄 라벨 %d개 삽입" % len(ANCHORS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
