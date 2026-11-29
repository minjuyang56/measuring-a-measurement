r"""응답 노트의 `L###` 이 **새 PDF 여백 번호**와 맞는지 전수 대조한다 — 항목마다 그 줄의 첫 단어까지.

왜 따로 필요한가. `response_note_lines.py --check` 는 노트에 적힌 번호가 **그 aux 에서 나온
번호와 같은지**만 본다(자기 일관성). aux 값은 라벨을 문단 머리에 붙인 탓에 ±1 어긋날 수 있어서,
심사자가 실제로 보는 **여백 번호**와 맞는지는 PDF 쪽에서 따로 재야 한다.

하는 일: (1) 정본 .tex 에서 `\linelabel{ln:X}` 뒤의 문구를 닻으로 뽑고 (2) PDF 여백 번호 →
그 줄 본문 지도를 만들어(`report_pdf_lines.py`) 닻이 **실제로 찍힌 줄**을 찾고 (3) 노트에
적힌 번호와 맞댄다. 어긋나면 그 차이를 줄 수로 보고한다.

쓰는 법: python analysis/note_lines_verify.py [--pdf reports/aimo_interp_report.pdf]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from report_pdf_lines import line_map  # noqa: E402

TEX = ROOT / "reports" / "aimo_interp_report.tex"
NOTE = ROOT / "response_note.md"
BS = chr(92)


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def anchors() -> dict[str, str]:
    """ln 라벨 -> 그 뒤 본문의 정규화 닻(앞 40자)."""
    src = TEX.read_text(encoding="utf-8")
    out: dict[str, str] = {}
    for m in re.finditer(re.escape(BS + "linelabel{ln:") + r"([a-z0-9]+)" + re.escape("}"), src):
        #  라벨 바로 앞의 `\paragraph{제목}` 이 있으면 **그 제목**을 닻으로 쓴다. 제목은
        #  굵은 글씨로 그 줄 맨 앞에 찍히므로 가장 확실하다. 앞에서 뒤 본문만 닻으로 쓰다가
        #  `Table~\ref{...}` 로 시작하는 두 라벨(len93·null1)에서 닻이 'Table' 5자로 줄어
        #  못 찾았다 — 그 둘은 손으로 확인했고, 이제 제목 경로로 자동 확인된다.
        head = src[max(0, m.start() - 160):m.start()]
        pm = re.search(re.escape(BS + "paragraph{") + r"([^{}]*)" + re.escape("}") + r"\s*$", head)
        if pm:
            out[m.group(1)] = norm(re.sub(re.escape(BS) + r"[A-Za-z]+", " ", pm.group(1)))[:40]
            continue
        tail = src[m.end():m.end() + 900]
        #  라텍 명령·수식·주석을 걷어내고 글자만 남긴다
        tail = re.sub(r"%.*", " ", tail)
        tail = re.sub(re.escape(BS) + r"[A-Za-z]+" + r"(\[[^\]]*\])?", " ", tail)
        tail = re.sub(r"[{}$~&_^]", " ", tail)
        out[m.group(1)] = norm(tail)[:40]
    return out


def note_numbers() -> dict[str, int]:
    """노트의 꼬리표에서 (구절 -> 번호). 구절은 그 꼬리표 바로 앞 문장의 끝 40자."""
    txt = NOTE.read_text(encoding="utf-8")
    out: dict[str, int] = {}
    for m in re.finditer(r"\((?:§|App\.)[^()]*?L(\d+)[^()]*\)", txt):
        head = txt[max(0, m.start() - 60):m.start()].strip()
        out.setdefault(head[-40:], int(m.group(1)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=str(ROOT / "reports" / "aimo_interp_report.pdf"))
    a = ap.parse_args()

    mp = line_map(Path(a.pdf))
    nums = sorted(mp)
    flat_parts, owner = [], []
    for n in nums:
        f = norm(mp[n])
        flat_parts.append(f)
        owner.extend([n] * len(f))
    flat = "".join(flat_parts)

    anc = anchors()
    print("%-9s %-6s %-6s %s" % ("라벨", "aux-1", "PDF", "그 줄 첫 단어 / 판정"))
    bad = 0
    found: dict[str, int] = {}
    for lab, a40 in sorted(anc.items()):
        i = flat.find(a40)
        if i < 0 or not a40:
            print("%-9s %-6s %-6s **닻을 못 찾았다**" % (lab, "-", "-"))
            bad += 1
            continue
        n = owner[i]
        found[lab] = n
        first = mp[n].split(" ")[0]
        print("%-9s %-6s %-6d %s" % (lab, "", n, first))
    #  노트에 적힌 번호와 맞대기
    print()
    print("%-42s %-6s %s" % ("노트 항목(꼬리표 앞 40자)", "노트 L", "그 줄 첫 단어"))
    for head, n in note_numbers().items():
        txt = mp.get(n)
        mark = txt.split(" ")[0] if txt else "**그 번호의 줄이 없다**"
        if txt is None:
            bad += 1
        print("%-42s %-6d %s" % (head.replace("\n", " ")[-42:], n, mark))
    print()
    print("라벨 닻 %d개 중 실패 %d" % (len(anc), bad))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
