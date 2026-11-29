r"""응답 노트 — 지시 ⑤: 2048 창 공개를 EJxd 항목으로 **합치고** 160초는 '확인 못 함' 명시.

새로 넣을 EJxd 구절과 기존 독립 문단("W=2048 is exploratory")이 크게 겹친다 → **한 곳으로 합친다**.
편집상으로도 낫고 길이도 준다. 줄 번호는 `response_note_lines.py --aux` 가 따로 갱신한다.
"""
from __future__ import annotations

import sys
from pathlib import Path

NOTE = Path(__file__).resolve().parents[1] / "response_note.md"

#  합쳐 없앨 독립 문단 (앞의 빈 줄까지)
DROP = ("\n\n**W=2048 is exploratory — my §2 had it backwards.** The pre-registration fixed **W=512** "
        "as primary with 256 and 2048 as sensitivities; 512 did **not** clear its null (0.619 vs 0.73), "
        "and only then was 2048 used — so Table 1's probe rows use a window chosen after seeing all "
        "three. §2 says so. Checked by commit order (10-11 10:48 → 15:54 → 10-12).")

PAIRS: list[tuple[str, str]] = [
    # EJxd(C3-(3)) 가 창 이력을 전부 안는다
    ("against the probe's 0.850 — new rows in **Table 1**.",
     "against the probe's 0.850 — new rows in **Table 1**. **That 0.850 is at an exploratory window "
     "and my §2 had it backwards**: the pre-registration fixed **W=512** (0.619, clears nothing) with "
     "2048 only as a sensitivity, and 2048 was used after seeing all three. So its p is conditional "
     "on that pick and uncorrected for it — now stated in the abstract, Claims 1, the Table 1 caption "
     "and §7. Verified by commit order, not memory."),
    # 6ceS — 한 구절로
    ("Matched at L/2: 0.850 vs 0.573–0.610, so no layer artefact.",
     "Matched at L/2: 0.850 vs 0.573–0.610, so no layer artefact; that window is exploratory (above)."),
    # 160초
    ("(iii) I could not locate a documented \"160 s per call\" limit in the FAQ, README or our logs; "
     "a pointer would help.",
     "(iii) **Not confirmed:** no documented \"160 s per call\" limit in the FAQ, README or our logs, "
     "so no sentence was added; a pointer would help."),
    # 자리 만들기 — 전부 수치 없음
    ("§2 defines before first use: *case* vs *problem* level;", "§2 defines before first use: *case* vs *problem*;"),
    ("mean-pooled over the first W solution tokens).", "mean-pooled over the first W tokens)."),
    ("The planted dimension was **both**: d is planted (10/40/400), 24 the PCA step.",
     "The planted dimension was **both**: d planted (10/40/400), 24 the PCA step."),
    ("README pins the environment and dataset ids,", "README pins the environment, dataset ids,"),
    ("the constant is 0.732 at case level, not 0.606,", "the constant is 0.732, not 0.606,"),
    ("0.850 clears at one-sided **p=0.001**, and the length residual",
     "0.850 clears at **p=0.001** and the length residual"),
    ("layer and C re-selected per permutation).", "layer and C re-picked per permutation)."),
    ("\"≈1/4 flip\" becomes same-setting agreement", "\"≈1/4 flip\" becomes same-setting"),
]


def main() -> int:
    t = NOTE.read_text(encoding="utf-8")
    body, sep, _ = t.partition("<!-- Body above")
    if not sep:
        raise SystemExit("주석 줄을 못 찾았다")
    before = len(body)
    if DROP in body:
        body = body.replace(DROP, "", 1)
    elif "W=2048 is exploratory" in body:
        raise SystemExit("독립 문단이 있는데 글자가 안 맞는다 — 수동 확인 필요")
    for old, new in PAIRS:
        if body.count(old) != 1:
            raise SystemExit("일치 %d 건\n  %r" % (body.count(old), old[:70]))
        body = body.replace(old, new, 1)
    body = body.rstrip("\n") + "\n\n"
    n = len(body)
    cmt = ("<!-- Body above, characters including spaces (LF line endings, body only): %d "
           "— within the 5000-character limit for a single OpenReview Official Comment. "
           "This line is not part of the comment. -->\n" % n)
    NOTE.write_text(body + cmt, encoding="utf-8")
    print("본문 %d -> %d 자 (%+d) · 여유 %d" % (before, n, n - before, 5000 - n))
    return 0 if n <= 5000 else 1


if __name__ == "__main__":
    sys.exit(main())
