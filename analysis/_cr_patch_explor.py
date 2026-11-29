r"""지시 ② (최우선) — 0.850 이 **탐색적 창**의 결과임을 앞쪽에 밝힌다.

왜 중요한가. §2 에는 "사전등록 주창은 512, 2048 은 결과를 보고 고른 탐색적 선택" 이라고 적었는데
초록·Claims 1·표 1 캡션·결론에는 0.850 과 p=0.001 만 있다. 그러면 독자는 그 숫자가 **처음부터
계획된 주검정**에서 나온 것으로 읽는다. 게다가 창을 결과를 보고 골랐으므로 **그 창에서 계산한
p 는 창 선택에 대한 다중비교 보정을 포함하지 않는다**(민주 추가 지시).

넣는 곳 넷: 초록 · Claims 1 · 표 1 캡션 · 결론. 숫자는 바꾸지 않는다.
"""
from __future__ import annotations

import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"

PAIRS: list[tuple[str, str]] = [
    # --- 초록 ---
    ("A mid-generation probe reaches AUC $0.850$ on 93 labels we generated and\n"
     "$0.573$--$0.610$ on theirs, same features and protocol; the latter sit inside their\n"
     "shuffle nulls and the former is above its own ($p = 0.001$), though only one of three models "
     "clears alone.",
     "A mid-generation probe reaches AUC $0.850$ on 93 labels we generated and\n"
     "$0.573$--$0.610$ on theirs, same features and protocol, at a window we picked after seeing\n"
     "three (the pre-registered one gives $0.619$ and clears nothing). Theirs sit inside their\n"
     "shuffle nulls and ours is above its own ($p = 0.001$, uncorrected for that pick), though only\n"
     "one of three models clears alone."),
    # --- Claims 1 ---
    ("\\item \\textbf{A probe score on self-generated labels need not transfer}: $0.850$ on ours,\n"
     "$0.573$--$0.610$ on the organisers' with the same features and path (\\S\\ref{sec:resolution}).",
     "\\item \\textbf{A probe score on self-generated labels need not transfer}: $0.850$ on ours,\n"
     "$0.573$--$0.610$ on the organisers' with the same features and path. The $0.850$ is at an\n"
     "\\textbf{exploratory window} ($W{=}2048$); the pre-registered $W{=}512$ gives $0.619$ and does\n"
     "not clear its null, so every $p$ we quote for this row is conditional on that choice and is not\n"
     "corrected for it (\\S\\ref{sec:setup}, \\S\\ref{sec:resolution})."),
    # --- 표 1 캡션 ---
    ("\\textbf{Row 1 clears its own null; rows 2--3 do not clear theirs.} For row 1 the model mean\n"
     "$0.850$ is above the 95th percentile of the per-draw mean of the three model AUCs ($0.648$,\n"
     "one-sided $p = 0.001$), as is its length residual ($0.785$ against $0.632$); taken one model at\n"
     "a time, only Skywork clears alone.",
     "\\textbf{Row 1 is at an exploratory window} ($W{=}2048$, picked after seeing all three; the\n"
     "pre-registered $W{=}512$ gives model mean $0.619$ and does not clear), so its $p$ is conditional\n"
     "on that choice and carries no correction for it. \\textbf{Row 1 clears its own null; rows 2--3\n"
     "do not clear theirs.} For row 1 the model mean $0.850$ is above the 95th percentile of the\n"
     "per-draw mean of the three model AUCs ($0.648$, one-sided $p = 0.001$), as is its length\n"
     "residual ($0.785$ against $0.632$); taken one model at a time, only Skywork clears alone."),
    # --- 결론 ---
    ("A probe scoring $0.850$ on labels we generated scored $0.610$ with those weights frozen on the\n"
     "organisers' labels and $0.573$ refitted on them,",
     "A probe scoring $0.850$ on labels we generated --- at a window picked after seeing three, the\n"
     "pre-registered one scoring $0.619$ --- scored $0.610$ with those weights frozen on the\n"
     "organisers' labels and $0.573$ refitted on them,"),
]


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    n0 = len(t)
    for i, (old, new) in enumerate(PAIRS, 1):
        if t.count(old) != 1:
            raise SystemExit("항목 %d: 일치 %d 건\n  %r" % (i, t.count(old), old[:90]))
        t = t.replace(old, new, 1)
    TEX.write_text(t, encoding="utf-8")
    print("OK   탐색적 창 공개 4곳(초록·Claims 1·표 1 캡션·결론) · %+d 자" % (len(t) - n0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
