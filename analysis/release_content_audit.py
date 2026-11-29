r"""공개 전 내용 검사 — 주최측 문제 텍스트와 원본 모델 생성문이 어디에 실려 있나.

비밀정보·신원 검사(`release_scan_tree.py`)와 **다른 축**이다. 여기서 보는 것 둘:
  (a) 대회 측 **문제 텍스트**가 공개 트리의 어느 파일에 그대로 들어 있나 (재배포 문제)
  (b) 모델이 생성한 **풀이 원문**이 들어 있나 (우리 출력이지만 분량·성격을 알고 공개해야 한다)
판단은 사람이 한다 — 이 스크립트는 세고 목록만 낸다.

문제 텍스트는 개발 저장소의 `org33_problems.json`(공식 33문제)에서 **지문 60자**를 뽑아 찾는다.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

DEV = Path(__file__).resolve().parents[1]
ORG = DEV / "experiments" / "runpod" / "org33_problems.json"
SKIP_DIR = {".git"}
TEXT_EXT = {".json", ".txt", ".md", ".csv", ".log", ".tex", ".py"}


def fingerprints(n: int = 60) -> list[str]:
    raw = json.loads(ORG.read_text(encoding="utf-8"))
    #  이 파일은 {model_id: [{pidx, problem, ...}]} 꼴이다 (리스트로 가정했다가 지문 0개가 나왔다)
    rows = []
    if isinstance(raw, dict):
        for v in raw.values():
            rows.extend(v if isinstance(v, list) else [v])
    else:
        rows = raw
    out = set()
    for r in rows:
        p = r.get("problem") if isinstance(r, dict) else r
        s = re.sub(r"\s+", " ", str(p or "")).strip()
        if len(s) >= n:
            out.add(s[:n])
    return sorted(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default="C:/side/aimo-cr-release")
    ap.add_argument("--published", default=None, help="공개 트리 경로 목록(있으면 '이미 공개' 여부 표시)")
    a = ap.parse_args()
    tree = Path(a.tree)
    pub = set()
    if a.published:
        pub = {l.strip() for l in Path(a.published).read_text(encoding="utf-8").splitlines() if l.strip()}

    fps = fingerprints()
    print("공식 33문제 지문 %d개로 검사한다 (지문 = 문제 앞 60자)\n" % len(fps))

    prob_hits: dict[str, int] = {}
    gen_hits: dict[str, int] = {}
    for f in tree.rglob("*"):
        if not f.is_file() or any(p in SKIP_DIR for p in f.parts) or f.suffix.lower() not in TEXT_EXT:
            continue
        try:
            s = f.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        flat = re.sub(r"\s+", " ", s)
        k = sum(1 for fp in fps if fp in flat)
        rel = f.relative_to(tree).as_posix()
        if k:
            prob_hits[rel] = k
        #  생성 원문: 모델 풀이로 보이는 긴 텍스트 필드
        if f.suffix == ".json" and ('"text"' in s or '"greedy_text"' in s or '"gen"' in s):
            n = len(re.findall(r'"(?:text|greedy_text|gen)"\s*:\s*"', s))
            if n:
                gen_hits[rel] = n

    def show(title: str, d: dict[str, int], unit: str) -> None:
        print("## %s — 파일 %d개" % (title, len(d)))
        for rel, n in sorted(d.items(), key=lambda kv: -kv[1])[:12]:
            mark = "이미 공개" if rel in pub else "미공개(이번에 올라감)"
            print("   %-72s %3d %s  [%s]" % (rel, n, unit, mark))
        if len(d) > 12:
            print("   ... 그 외 %d개" % (len(d) - 12))
        print()

    show("주최측 문제 텍스트가 그대로 들어 있는 파일", prob_hits, "문제")
    show("모델 생성 원문 필드가 있는 파일", gen_hits, "건")
    print("합계: 문제 텍스트 %d파일 · 생성 원문 %d파일" % (len(prob_hits), len(gen_hits)))
    if pub:
        print("      그중 이미 공개된 것: 문제 %d · 생성 %d"
              % (sum(1 for k in prob_hits if k in pub), sum(1 for k in gen_hits if k in pub)))
    print("\n**판단은 사람이 한다** — 이 스크립트는 공개하지 않는다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
