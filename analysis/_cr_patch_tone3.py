r"""남은 204자 — 본문의 **중복 괄호**를 지운다. 숫자는 빼지 않는다.

5절의 괄호 "($\sigma$ 는 ... PCA-24 step is inside the pipeline, not the planted
dimension ... 한 초고가 이를 혼동했다)" 는 바로 그 문장이 가리키는 부록
`app:power` 의 표 캡션에 **이미 같은 두 사실이 적혀 있다**:
  (a) sigma 의 정의와 심는 절차 (X ~ N(0,1) 의 0열에 sigma 를 더한다)
  (b) d 는 심은 차원이고 PCA 성분 수가 아니다 — 서로 다른 단계다

그래서 본문에서 지워도 **사라지는 사실이 없다**. 지우기 전에 (a)(b) 가 부록에
실제로 있는지 확인하고, 없으면 멈춘다(그 경우엔 옮겨야 한다).
"""
from __future__ import annotations

import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"

# 본문에서 지울 괄호 (유일 일치)
BODY = (" ($\\sigma$ is one standard deviation of a single feature:\n"
        "we draw $X \\sim \\mathcal{N}(0,1)^{n \\times d}$ and add $\\sigma$ to column 0 of the robust rows. The\n"
        "PCA-24 step is inside the pipeline, not the planted dimension --- the two numbers describe different\n"
        "stages, which an earlier draft conflated.)")

# 부록에 있어야 하는 두 사실 (게이트)
GATES = [
    "$\\sigma$ is one standard deviation of a single\nfeature: $X \\sim \\mathcal{N}(0,1)^{n \\times d}$ "
    "with $\\sigma$ added to column 0 of the robust rows.",
    "\\textbf{$d$ is the planted feature dimension, not the PCA component count} --- those are different\n"
    "stages of the same pipeline.",
]


def main() -> int:
    t = TEX.read_text(encoding="utf-8")

    head, sep, appx = t.partition("\n\\appendix")
    if not sep:
        raise SystemExit("\\appendix 를 못 찾았다")

    for i, g in enumerate(GATES, 1):
        if g not in appx:
            raise SystemExit("게이트 %d 실패 — 부록에 그 사실이 없다. 지우지 말고 옮겨야 한다.\n  %r"
                             % (i, g[:70]))
    print("게이트 2/2 통과 — 두 사실이 부록 app:power 캡션에 있다")

    if head.count(BODY) != 1:
        raise SystemExit("본문 괄호 일치 %d 건 (1 이어야 한다)" % head.count(BODY))
    n0 = len(t)
    t = (head.replace(BODY, "", 1)) + sep + appx
    TEX.write_text(t, encoding="utf-8")
    print("OK   본문 중복 괄호 제거 · %d -> %d 자 (%+d)" % (n0, len(t), len(t) - n0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
