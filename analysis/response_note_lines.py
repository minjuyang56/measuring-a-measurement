r"""응답 노트에 조건별 **절·줄 번호**를 넣는다 (결정 메일 2026-11-21 요구).

왜 스크립트인가. 줄 번호는 조판에 따라 달라진다 — 12/20 최종본에서 2026 양식을 얹으면 전부
바뀐다. 그래서 번호를 손으로 적지 않고 **공식 양식 빌드의 `.aux` 에서 뽑아** 넣는다.
`lineno` 의 `\linelabel{ln:*}` 이 그 번호를 aux 에 적어 준다.

사용:
  1. analysis/report_pagecount_neurips.py 로 양식 사본을 만든다
  2. 그 폴더에서  tectonic -X compile paper.tex --keep-intermediates
  3. python analysis/response_note_lines.py --aux <그 폴더>/paper.aux

멱등이다 — 이미 들어 있는 `L###` 은 새 번호로 **덮어쓴다**.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTE = ROOT / "response_note.md"

#  (노트에서 찾을 고정 구절, 그 뒤에 붙일 꼬리표 틀)  — {L} 자리에 줄 번호가 들어간다
TAGS: list[tuple[str, str, str]] = [
    ("and the cost of omitted caches.", "App. G L{L}", "repro"),
    ("R3 → B7." if False else "hashes in Appendix G.", "§2 L{L}", "rule"),
    ("attribution needs a design varying k alone.", "§1 L{L}", "claims"),
    ("plus binomial s.e. (6–10 pp) and the k=8 ceiling, both now in App.", "§4 L{L}, App. L{L2}", "flip"),
    ("new rows in **Table 1**.", "§3 L{L}, App. L{L2}", "len93"),
    ("the 825/1650 split is now in App.).", "§5 L{L}, App. L{L2}", "power"),
    ("Pre-registration is **self-attested**.", "§4 L{L}", "multi"),
    ("Figure 1 shows both grids; we say \"about 100\".", "§2 L{L}, App. L{L2}", "rule"),
    ("three of four models below chance on each.", "App. E L{L}", "case"),
    ("the AI statement's contradiction is fixed.", "§1 L{L}", "terms"),
    ("other wording fixes are in `revision_log.md`." if False else
     "Abstract, §7 and the caption say this.", "App. L{L}", "null1"),
    ("Verified by commit order, not memory.", "§2 L{L}", "window"),
]

#  두 번째 번호(App. 쪽)를 쓰는 항목의 라벨
SECOND = {"flip": "moved", "len93": "moved", "power": "moved", "rule": "null1"}

RX_TAG = re.compile(r"\s*\((?:§|App\.)[^()]*L\d+[^()]*\)")


def read_lines(aux: Path) -> dict[str, int]:
    txt = aux.read_text(encoding="utf-8", errors="replace")
    out = {}
    for m in re.finditer(r"newlabel\{ln:([a-z0-9]+)\}\{\{(\d+)\}", txt):
        #  **오프셋 0** (2026-11-29 재측정). 전에는 −1 을 뺐는데, 그건 구절을 눈으로 찾아
        #  고른 세 곳에서 나온 값이었고 **틀렸다**. 이번에는 PDF 여백 번호 → 그 줄 본문
        #  지도를 만들어(`report_pdf_lines.py`) 라벨 **12개 전수**를 닻으로 대조했다
        #  (`note_lines_verify.py`): aux 값이 그 문단 첫 줄이고, −1 은 **앞 문단의 마지막
        #  줄**을 가리켰다 (예: aux 29 = "Terms. A case is …", 28 = "…ative result with an
        #  audit …" / aux 380 = "The first row's own shuffle null …", 379 = "was not the
        #  missing piece."). 심사자가 보는 것은 여백 번호이므로 aux 값을 그대로 쓴다.
        out[m.group(1)] = int(m.group(2))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aux", required=True)
    ap.add_argument("--check", action="store_true",
                    help="노트의 L 번호가 이 aux 와 맞는지만 보고 끝낸다(쓰지 않는다). "
                         "제출 직전 관문: 노트 번호는 **양식 빌드** 기준이라 폴백 빌드와 다르다.")
    a = ap.parse_args()
    nums = read_lines(Path(a.aux))
    if len(nums) < 10:
        raise SystemExit("aux 에서 줄 라벨을 %d개만 찾았다 — --keep-intermediates 로 컴파일했나?" % len(nums))
    print("줄 번호 %d개: %s" % (len(nums), dict(sorted(nums.items(), key=lambda kv: kv[1]))))

    t = NOTE.read_text(encoding="utf-8")
    if a.check:
        bad = 0
        for needle, tmpl, lab in TAGS:
            want = tmpl.format(L=nums[lab], L2=nums.get(SECOND.get(lab, ""), 0))
            i = t.find(needle)
            if i < 0:
                print("  구절 없음: %r" % needle[:60]); bad += 1; continue
            m = RX_TAG.match(t[i + len(needle):])
            got = m.group(0).strip()[1:-1] if m else "(없음)"
            if got != want:
                print("  어긋남 %-9s 노트 %-24s aux %s" % (lab, got, want)); bad += 1
        print("검사: %d/%d 어긋남 — %s" % (bad, len(TAGS),
              "이 aux 의 PDF 를 내면 된다" if not bad else "**이 aux 의 PDF 와 노트가 안 맞는다**"))
        return 0 if bad == 0 else 1
    body, sep, _ = t.partition("<!-- Body above")
    if not sep:
        raise SystemExit("주석 줄을 못 찾았다")
    before = len(body)

    for needle, tmpl, lab in TAGS:
        if needle not in body:
            raise SystemExit("노트에서 못 찾았다: %r" % needle[:60])
        if lab not in nums:
            raise SystemExit("라벨 %s 의 줄 번호가 없다" % lab)
        tag = tmpl.format(L=nums[lab], L2=nums.get(SECOND.get(lab, ""), 0))
        #  이미 붙은 꼬리표는 덮어쓴다
        i = body.index(needle) + len(needle)
        rest = body[i:]
        m = RX_TAG.match(rest)
        if m:
            rest = rest[m.end():]
        body = body[:i] + " (" + tag + ")" + rest

    body = body.rstrip("\n") + "\n\n"
    n = len(body)
    cmt = ("<!-- Body above, characters including spaces (LF line endings, body only): %d "
           "— within the 5000-character limit for a single OpenReview Official Comment. "
           "This line is not part of the comment. -->\n" % n)
    NOTE.write_text(body + cmt, encoding="utf-8")
    print("본문 %d -> %d 자 · 한도 5000 · 여유 %d" % (before, n, 5000 - n))
    return 0 if n <= 5000 else 1


if __name__ == "__main__":
    sys.exit(main())
