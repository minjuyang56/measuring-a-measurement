"""참고문헌 서지정보를 **직접 확인**한다 (회상으로 적지 않는다 — 민주 지시).

arXiv API 는 이 환경에서 429 로 막혀 있다. 대신 `arxiv.org/abs/<id>` 의 메타 태그를
읽는다(`citation_title` · `citation_author` · `citation_date` · journal-ref 블록).
논문 저자·제목이 내가 기억하던 것과 다르면 그 사실을 표에 찍는다.

실행: .venv/Scripts/python.exe analysis/aaai_bib_check.py
출력: experiments/results/aaai/bib_arxiv.json · aaai_bib_check.txt
"""
from __future__ import annotations

import html
import json
import re
import sys
import time
import urllib.request as R
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
A = ROOT / "experiments/results/aaai"

#  arXiv id -> (내가 쓰려는 인용 키, 기억하고 있던 제목 일부 · 확인용)
WANT = [
    ("1909.03368", "hewitt2019control", "Designing and Interpreting Probes with Control Tasks"),
    ("2003.12298", "voita2020mdl", "Information-Theoretic Probing with Minimum Description Length"),
    ("2102.12452", "belinkov2022probing", "Probing Classifiers: Promises, Shortcomings, and Advances"),
    ("2207.05221", "kadavath2022know", "Language Models (Mostly) Know What They Know"),
    ("2304.13734", "azaria2023lying", "The Internal State of an LLM Knows When It's Lying"),
    ("2310.06824", "marks2023geometry", "The Geometry of Truth"),
    ("2212.03827", "burns2023dlk", "Discovering Latent Knowledge in Language Models Without Supervision"),
    ("2203.11171", "wang2023selfconsistency", "Self-Consistency Improves Chain of Thought Reasoning"),
    ("1911.00068", "northcutt2021confident", "Confident Learning"),
    ("2007.08199", "song2022noisy", "Learning from Noisy Labels with Deep Neural Networks: A Survey"),
    ("1908.07086", "peterson2019human", "Human uncertainty makes classification more robust"),
    ("2004.07667", "ravfogel2020inlp", "Null It Out: Guarding Protected Attributes by Iterative Nullspace Projection"),
    ("2006.00995", "elazar2021amnesic", "Amnesic Probing"),
    ("2306.03819", "belrose2023leace", "LEACE: Perfect linear concept erasure in closed form"),
    ("2411.00640", "miller2024errorbars", "Adding Error Bars to Evals"),
]

META = re.compile(r'<meta\s+name="citation_([a-z_]+)"\s+content="([^"]*)"', re.I)


def fetch(aid):
    u = "https://arxiv.org/abs/%s" % aid
    raw = R.urlopen(R.Request(u, headers={"User-Agent": "bibcheck/1.0"}), timeout=40)
    t = raw.read().decode("utf-8", "replace")
    got = {}
    for k, v in META.findall(t):
        v = html.unescape(v).strip()
        if k == "author":
            got.setdefault("authors", []).append(v)
        else:
            got[k] = v
    jr = re.search(r'journal-ref[^>]*>\s*</td>\s*<td[^>]*>(.*?)</td>', t, re.S | re.I)
    if not jr:
        jr = re.search(r'Journal&nbsp;ref:\s*</td>\s*<td[^>]*>(.*?)</td>', t, re.S | re.I)
    if jr:
        got["journal_ref"] = " ".join(html.unescape(re.sub(r"<[^>]+>", "", jr.group(1))).split())
    doi = re.search(r'<meta\s+name="citation_doi"\s+content="([^"]*)"', t, re.I)
    if doi:
        got["doi"] = doi.group(1)
    return got


def main():
    out, L = {}, []

    def say(s=""):
        print(s, flush=True)
        L.append(s)

    say("참고문헌 서지정보 확인 — 출처: arxiv.org/abs 메타 태그 (회상 아님)")
    say("=" * 100)
    say()
    for aid, key, guess in WANT:
        try:
            g = fetch(aid)
        except Exception as e:
            say("%-12s %-24s !! 못 받음: %s" % (aid, key, str(e)[:50]))
            out[aid] = dict(key=key, error=str(e)[:120])
            time.sleep(2)
            continue
        ti = g.get("title", "")
        au = g.get("authors", [])
        dt = g.get("date", "")
        yr = dt[:4] if dt else ""
        jr = g.get("journal_ref")
        #  제목이 내가 쓰려던 것과 어긋나는지 (앞 40자 비교, 대소문자·공백 무시)
        norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
        match = "OK" if norm(guess)[:30] in norm(ti) else "**어긋남**"
        out[aid] = dict(key=key, title=ti, authors=au, year=yr, journal_ref=jr,
                        doi=g.get("doi"), guess=guess, title_match=match)
        say("%-12s %-24s %s" % (aid, key, match))
        say("%-12s   제목: %s" % ("", ti))
        say("%-12s   저자(%d): %s%s" % ("", len(au), ", ".join(au[:4]),
                                        " 외" if len(au) > 4 else ""))
        say("%-12s   연도: %s%s" % ("", yr, ("  | " + jr) if jr else "  | (저널 정보 없음)"))
        say()
        time.sleep(2)

    bad = [a for a, v in out.items() if v.get("error") or v.get("title_match") != "OK"]
    say("=" * 100)
    say("확인 %d/%d · 문제 있는 항목: %s" % (len(WANT) - len(bad), len(WANT), bad or "없음"))
    say()
    say("## arXiv 에 없어 따로 확인해야 하는 것")
    say()
    say("* Natarajan, Dhillon, Ravikumar, Tewari — Learning with Noisy Labels, NIPS 2013.")
    say("  arXiv 판이 없다 -> proceedings 쪽에서 확인해야 한다. [미확인]")
    say("* Uma, Fornaciari, Hovy, Paun, Plank, Poesio — Learning from Disagreement: A Survey,")
    say("  JAIR 2021. arXiv id 를 모른다 -> [미확인]")
    say("* 주최측 챌린지 논문 arXiv 2607.13899 — 우리 기록에 있는 id. [별도 확인]")

    A.mkdir(parents=True, exist_ok=True)
    (A / "bib_arxiv.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    (ROOT / "experiments/results/aaai_bib_check.txt").write_text("\n".join(L) + "\n",
                                                                 encoding="utf-8")
    print("\n[기록] experiments/results/aaai_bib_check.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
