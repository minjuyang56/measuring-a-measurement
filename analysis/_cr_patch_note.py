r"""응답 노트 갱신 — 가독성 작업 반영 · 쪽 번호 제거 · 5,000자 유지.

바꾸는 것 넷:
  1. **쪽 번호(p.N) 를 전부 뺀다.** 이유 둘: (a) 부록을 읽는 순서로 재배치해 번호가 바뀌었고
     (b) `neurips_2026.sty` 를 적용하면 쪽수가 또 바뀐다(판단필요 4번). 지금 찍은 쪽 번호는
     폴백 프리앰블 기준이라 제출본과 어긋날 수 있다. 절·부록·표/그림 번호만 남긴다.
  2. 부록 글자 갱신: 방법 코드표 E -> **A**, 사례 단위표 F -> **E** (재배치 결과).
  3. 새 문단 하나 — 가독성 작업과 **표 1 1행의 자기 널**(리뷰어 질문), 그리고
     '아무것도 널을 못 넘는다' -> '**사전등록한 것 중엔** 없다' 사실 정정.
  4. 글자 수를 다시 세어 마지막 주석에 적는다.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTE = ROOT / "response_note.md"

NEWPARA = (
    "**Readability (meta-review 2).** The abstract is rewritten: 15+ figures down to 8, no "
    "undefined `max_drop`/`k`/band, and it no longer contradicts itself — it said *nothing* clears "
    "its shuffle null while Table 2 shows three rows that do, so it and §5 now say **nothing "
    "pre-registered** clears, with the constant above 14 of 22 rows. §1 gains a five-term "
    "definition box; §§2–7 open with a one-line conclusion; the natural-termination codes are "
    "**T1–T5** so they stop colliding with hypothesis numbers H1–H23; the 27 inline log tags left "
    "the body for the Appendix G mapping table; and the appendices are reordered into reading "
    "order. **Table 1's own null, asked for by a reviewer, is now reported and it cuts against "
    "us**: per-model upper bounds 0.84/0.75/0.92, so 0.850 clears their average 0.83 by 0.02, one "
    "model of three clears alone, and the length-residual mean 0.785 does *not* clear 0.81 "
    "(Table 1 caption; Appendix A of the *Supporting detail* text). Neither side is significant at "
    "this n, which is §5's point applied to our own benchmark. The AI-usage statement no longer "
    "says the agent both ran the measurements and produced no number: it ran the scripts, and no "
    "figure is an AI assertion (189 of 189 three- and four-decimal figures occur in committed logs; "
    "the checker matches strings, and one derived figure that passed by coincidence was traced to "
    "its own script)."
)


def main() -> int:
    t = NOTE.read_text(encoding="utf-8")
    body, sep, _ = t.partition("<!-- Body above")
    if not sep:
        raise SystemExit("주석 줄을 못 찾았다")
    before = len(body)

    #  1) 쪽 번호 제거 — "§2 (p.1)" · "(p.11)" · ", p.8" · "§4.2 p.3" 꼴을 모두 지운다
    body = re.sub(r"\s*\(p\.\s*\d+\)", "", body)
    body = re.sub(r"\s*\(([^()]*?)\s+p\.\s*\d+\)", r" (\1)", body)
    body = re.sub(r"\s*;\s*per-model values p\.\s*\d+", "", body)
    body = re.sub(r"\s+p\.\s*\d+", "", body)

    #  2) 부록 재배치 반영
    body = body.replace("**App. E**", "**Appendix A**").replace("**App. E (p.11)**", "**Appendix A**")
    body = body.replace("App. E", "Appendix A")
    body = body.replace("**Appendix F**", "**Appendix E**")
    body = body.replace("Appendix F", "Appendix E")

    #  3) 새 문단 — 'Not addressed.' 바로 앞에 넣는다
    if "Readability (meta-review 2)" not in body:
        anchor = "**Not addressed.**"
        if anchor not in body:
            raise SystemExit("'Not addressed.' 문단을 못 찾았다")
        body = body.replace(anchor, NEWPARA + "\n\n" + anchor, 1)

    body = body.rstrip("\n") + "\n\n"
    n = len(body)
    cmt = ("<!-- Body above, characters including spaces (LF line endings, body only): %d "
           "— within the 5000-character limit for a single OpenReview Official Comment. "
           "This line is not part of the comment. -->\n" % n)
    NOTE.write_text(body + cmt, encoding="utf-8")
    print("본문 %d -> %d 자 · 한도 5000 · 여유 %d" % (before, n, 5000 - n))
    if n > 5000:
        print("**초과** — 압축이 필요하다")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
