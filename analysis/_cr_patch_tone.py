r"""리뷰 지적 1~4 반영 — 결론 문장을 데이터 수준으로 낮추고 이름을 통일한다.

1) 7절 첫 문장: "far better than it was" 는 0.850 이 자기 널을 0.02 로 넘는다는
   이번 측정과 충돌한다(바로 다음 문장이 "neither side is significant").
2) 초록: "both inside their shuffle nulls" 는 표 1 캡션과 어긋난다 — 주최측 쪽만
   널 안이고 우리 쪽은 간신히 넘는다.
3) "H-FIN" 세 곳 -> T1--T5 / natural-termination (표 2 행 이름과 통일).
4) 6절 둘째 문장이 첫 문장과 겹친다 -> 운영 세부만 남긴다.

전부 유일 일치 검사. 하나라도 못 찾으면 SystemExit.
"""
from __future__ import annotations

import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"

PAIRS: list[tuple[str, str]] = [
    # (1) 7절 첫 문장
    ("Self-generated labels made a probe look far better than it was.",
     "The same probe looks strong on labels we generated and at chance on the organisers',\n"
     "though at this $n$ neither score is firmly significant."),
    # (2) 초록 — 줄바꿈이 "shuffle\nnulls" 사이에 있다
    ("$0.573$--$0.610$ on theirs, same features and protocol --- both inside their shuffle\nnulls.",
     "$0.573$--$0.610$ on theirs, same features and protocol; the latter are inside their\n"
     "shuffle nulls, and the former clears its own only narrowly."),
    # (3) H-FIN 세 곳
    ("H-FIN rows are exploratory (\\S\\ref{sec:acting});",
     "The natural-termination rows T1--T5 are exploratory (\\S\\ref{sec:acting});"),
    ("The H-FIN result in \\S\\ref{sec:acting} is computed from stored",
     "The natural-termination result (T1--T5) in \\S\\ref{sec:acting} is computed from stored"),
    ("Table~\\ref{tab:honest} H-FIN &",
     "Table~\\ref{tab:honest} T1--T5 &"),
    # (4) 6절 중복 문장
    ("If a probe cannot read the label off internal states, the remaining option is to \\emph{act}: load the\n"
     "judged model, perturb the problem in ways that preserve the answer, and watch the answer.",
     "Concretely: load the judged model, perturb the problem in ways that preserve the answer,\n"
     "and watch the answer."),
]


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    n0 = len(t)
    for i, (old, new) in enumerate(PAIRS, 1):
        c = t.count(old)
        if c != 1:
            raise SystemExit("항목 %d: 일치 %d 건 (1 이어야 한다)\n  %r" % (i, c, old[:70]))
        t = t.replace(old, new, 1)
    if "H-FIN" in t:
        raise SystemExit("H-FIN 이 아직 남아 있다")
    TEX.write_text(t, encoding="utf-8")
    print("OK   치환 %d/%d · 본문 %d -> %d 자 (%+d)" % (len(PAIRS), len(PAIRS), n0, len(t), len(t) - n0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
