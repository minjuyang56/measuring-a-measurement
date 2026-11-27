"""`paper/refs.bib` 를 생성한다. 저자·제목은 `bib_arxiv.json`(arxiv.org/abs 메타 태그)에서
그대로 가져온다 — 내가 옮겨 적지 않는다.

arXiv 에 없는 셋은 아래 MANUAL 에 두고, **확인 출처를 주석으로 파일에 박는다**.

실행: .venv/Scripts/python.exe analysis/aaai_make_bib.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "experiments/results/aaai/bib_arxiv.json"
OUT = ROOT / "paper/refs.bib"

#  arXiv 가 아닌 것 — 검색으로 확인한 값과 그 출처를 같이 적는다
MANUAL = [
    ("""@inproceedings{natarajan2013noisy,
  author    = {Natarajan, Nagarajan and Dhillon, Inderjit S. and Ravikumar, Pradeep K. and Tewari, Ambuj},
  title     = {Learning with Noisy Labels},
  booktitle = {Advances in Neural Information Processing Systems 26 (NIPS 2013)},
  pages     = {1196--1204},
  year      = {2013}
}""", "확인: nips.cc / papers.nips.cc / researchr NatarajanDRT13 (권 26, 1196-1204)"),
    ("""@article{uma2021disagreement,
  author  = {Uma, Alexandra and Fornaciari, Tommaso and Hovy, Dirk and Paun, Silviu and Plank, Barbara and Poesio, Massimo},
  title   = {Learning from Disagreement: A Survey},
  journal = {Journal of Artificial Intelligence Research},
  volume  = {72},
  pages   = {1385--1470},
  year    = {2021},
  doi     = {10.1613/jair.1.12752}
}""", "확인: jair.org/index.php/jair/article/view/12752 (권 72, 1385-1470, 2021-12)"),
]

#  주최측 챌린지 논문 — arXiv abs 메타 태그에서 직접 확인했다
CHALLENGE_ID = "2607.13899"
CHALLENGE = """@article{aimointerp2026,
  author       = {{\\v S}tef{\\'a}nik, Michal and Mondorf, Philipp and Waldis, Andreas and others},
  title        = {{AIMO} Interpretability Challenge},
  journal      = {arXiv preprint arXiv:2607.13899},
  year         = {2026}
}"""


def esc(s):
    return (s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
             .replace("#", r"\#"))


def main():
    if not J.exists():
        raise SystemExit("%s 없음 — analysis/aaai_bib_check.py 를 먼저 돌려라" % J)
    d = json.loads(J.read_text(encoding="utf-8"))
    lines = [
        "%% paper/refs.bib — `analysis/aaai_make_bib.py` 가 생성한다. 손으로 고치지 말 것.",
        "%% arXiv 항목의 저자·제목·연도는 arxiv.org/abs 의 citation_* 메타 태그에서 가져왔다",
        "%% (확인 로그: experiments/results/aaai_bib_check.txt).",
        "",
    ]
    n = 0
    for aid, v in sorted(d.items(), key=lambda kv: kv[1]["key"]):
        if v.get("error"):
            lines.append("%% %s (%s): 받지 못함 — %s" % (aid, v["key"], v["error"]))
            continue
        au = " and ".join(v["authors"])
        jr = v.get("journal_ref")
        lines.append("@article{%s," % v["key"])
        lines.append("  author       = {%s}," % esc(au))
        lines.append("  title        = {{%s}}," % esc(v["title"]))
        if jr:
            lines.append("  journal      = {%s}," % esc(jr))
        else:
            lines.append("  journal      = {arXiv preprint arXiv:%s}," % aid)
        lines.append("  year         = {%s}," % v["year"])
        lines.append("  eprint       = {%s}," % aid)
        lines.append("  archiveprefix = {arXiv}")
        lines.append("}")
        lines.append("")
        n += 1
    for ent, src in MANUAL:
        lines.append("%% " + src)
        lines.append(ent)
        lines.append("")
        n += 1
    lines.append("%% 확인: arxiv.org/abs/%s 메타 태그 (제목 'AIMO Interpretability Challenge',"
                 % CHALLENGE_ID)
    lines.append("%% 저자 18명, 2026/07/15). 저자 전체 목록은 그 페이지에 있다.")
    lines.append(CHALLENGE)
    lines.append("")
    n += 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("[기록] %s — 항목 %d개" % (OUT, n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
