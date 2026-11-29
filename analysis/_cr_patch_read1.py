r"""가독성 지시문 — 글만 고치는 묶음 1 (측정값 불변).

  (7.1) AI 사용 진술의 모순: "AI 가 측정을 실행했다" 와 "숫자 생산에 AI 관여 없음" 이 부딪힌다.
        경계를 좁혀 정확히 적고, **낡은 수치 123 → 실측 190** 으로 고친다(검증기 현재값).
        덧붙여 이 턴에 발견한 **검증기의 거짓 통과**(0.5727 이 무관한 JSON 에 우연히 있었다)를
        같은 자리에 공개한다 — 검증기의 사정거리를 독자가 알아야 한다.
  (2)   초록의 주장 강도를 한 단계 낮춘다: 'leading candidate' -> 'the one difference we can measure'.
  (1.6) 'prefill probe, token-mean pooled' -> 'prefill mean-pooled probe' (지시문 문구).
  (7.4) 4절 (b) 와 결론의 'a quarter' 가 **k=4 조건**임을 같은 문장 안에 밝힌다.

측정값은 하나도 바꾸지 않는다. 190 은 `report_numbers_check.txt` 의 현재 출력이다.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "reports" / "aimo_interp_report.tex"
CHK = ROOT / "experiments" / "results" / "report_numbers_check.txt"

OLD_AI = (
    "To state the boundary explicitly, the following involved no AI system: the decision of what to\n"
    "pre-register, when to abandon a line of work and what to claim or retract; every Codabench\n"
    "submission and every leaderboard reading; and the production of any reported number --- each\n"
    "value is printed into a committed log by a committed script, and a checker confirms that every\n"
    "three- and four-decimal figure in this report occurs in one of those logs (123 of 123, with\n"
    "integers and two-decimal leaderboard scores outside its scope)."
)
NEW_AI = (
    "To state the boundary explicitly, the following involved no AI system: the decision of what to\n"
    "pre-register, when to abandon a line of work and what to claim or retract; and every Codabench\n"
    "submission and every leaderboard reading. Reported numbers are a narrower claim rather than an\n"
    "exception. The agent ran the measurement scripts, but no figure here was typed or edited by hand\n"
    "or asserted by the AI: every value is printed by a committed script into a committed log, and a\n"
    "checker confirms that every three- and four-decimal figure in this report occurs in one of those\n"
    "logs ({N} of {N}, with integers and two-decimal leaderboard scores outside its scope). That\n"
    "checker matches strings and not provenance, which is a real limit: one derived figure in\n"
    "Table~\\ref{tab:resolution} passed only because the same digits occur in an unrelated log, so we\n"
    "recomputed it from its own sources in a script of its own (Appendix~\\ref{app:repro})."
)

EDITS = [
    # (2) 초록 — 주장 강도 한 단계 낮춤
    ("The leading candidate we\ncan measure is \\textbf{label resolution}:",
     "The one difference we can\nmeasure is \\textbf{label resolution}:"),
    # (1.6) 지시문 문구로 통일
    ("H16/H16b & prefill probe, token-mean pooled",
     "H16/H16b & prefill mean-pooled probe"),
]


def checker_count() -> int:
    if not CHK.exists():
        raise SystemExit("검증기 로그가 없다 — report_numbers_check.py 를 먼저 돌려라")
    for ln in CHK.read_text(encoding="utf-8", errors="replace").splitlines():
        if "확인됨" in ln:
            for tok in ln.replace("개", " ").split():
                if tok.isdigit():
                    return int(tok)
    raise SystemExit("검증기 로그에서 '확인됨 N개' 를 못 찾았다")


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    n = checker_count()
    done, skip = [], []

    if OLD_AI in t:
        t = t.replace(OLD_AI, NEW_AI.replace("{N}", str(n)), 1)
        done.append("7.1 AI 진술 (123 -> %d · 모순 제거 · 검증기 한계 공개)" % n)
    elif ("logs (%d of %d" % (n, n)) in t:
        skip.append("7.1 (이미 적용)")
    else:
        raise SystemExit("7.1: AI 진술 블록을 못 찾았다 — 본문이 바뀐 것 같다")

    for old, new in EDITS:
        if old in t:
            t = t.replace(old, new, 1)
            done.append(old.split(" &")[0].strip()[:46])
        elif new in t:
            skip.append(new.split(" &")[0].strip()[:46] + " (이미 적용)")
        else:
            raise SystemExit("못 찾은 구문: %r" % old[:60])

    TEX.write_text(t, encoding="utf-8")
    for d in done:
        print("OK   " + d)
    for s in skip:
        print("skip " + s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
