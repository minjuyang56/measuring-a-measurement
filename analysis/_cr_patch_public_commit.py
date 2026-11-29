r"""공개 릴리스 커밋을 논문에 반영한다 — 개발 이력과 공개 이력을 구분 (지휘 항목 4).

고치는 것 셋. 전부 쪽수 제외 구역(Limitations · 부록)이라 쪽수 예산에 영향이 없다.

1. Limitations 의 릴리스 한계 문단: 파일 수·용량이 낡았다(664 / 13 MB → 실측 1019 / 22 MB,
   GitHub 트리 API 의 blob 수·바이트와 공개 전 게이트 스캔이 독립으로 같은 값을 냈다).
   그리고 **공개 릴리스 커밋을 적고, 그것이 무엇을 증명하지 않는지 같이 적는다** —
   스냅샷의 커밋 하나는 사전등록이 측정보다 앞섰다는 것을 **보여줄 수 없다**.
   그 순서는 비공개 개발 히스토리의 커밋 시각에만 있다. 공개 커밋을 사전등록의 증거로
   내세우면 이 리포트가 지키려는 바로 그 규율을 어기는 것이 된다.

2. 부록 G: 표의 커밋 열이 개발 해시임을 본문에서도 한 번 말하고(열 머리는 이미 (dev)),
   공개 릴리스 커밋을 따로 적는다. 즉 **두 이력을 한 문단에서 갈라 놓는다**.

3. '재현성' 절: "pre-registration ... is in the versioned notebook file in the repository" 는
   맞지만, 그 파일이 공개본에 **내용으로만** 있고 **시각으로는** 없다는 점이 빠졌다.
"""
from __future__ import annotations

import sys
from pathlib import Path

B = chr(92)
TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"
NL = chr(10)

OLD1 = (
    "snapshot containing all code and all measurement logs (664 files, 13" + B + ",MB) but not the "
    + B + "texttt{.npz}" + NL + "caches. Commit hashes cited above refer to the private development "
    "history."
)
NEW1 = (
    "snapshot containing all code and all measurement logs (1019 files, 22" + B + ",MB) but not the "
    + B + "texttt{.npz}" + NL
    + "caches. The two histories are therefore distinct and we keep them labelled as such: every "
    "commit" + NL
    + "hash cited in this report identifies the " + B + "emph{private development} commit that produced "
    "that number," + NL
    + "while the public snapshot is a single release commit (" + B + "texttt{5873da9}). We rely on the "
    "private" + NL
    + "history for one thing the snapshot cannot show: that each pre-registration was committed "
    + B + "emph{before}" + NL
    + "its measurement. A release commit carries no such ordering, so we do not offer it as evidence "
    "of" + NL
    + "pre-registration --- it only shows what the code and logs contain."
)

OLD2 = (
    B + "paragraph{Data, pinned.} Organisers' labels:"
)
NEW2 = (
    B + "paragraph{Two histories.} The " + B + "texttt{commit (dev)} column above names the "
    + B + "emph{private}" + NL
    + "development commit that produced each log; those hashes are not reachable in the public "
    "snapshot," + NL
    + "which is one release commit (" + B + "texttt{5873da9}) holding every script and log this table "
    "names." + NL
    + "The snapshot is what makes the numbers checkable; it is " + B + "emph{not} evidence that any "
    "pre-registration" + NL
    + "preceded its measurement, since a single commit has no internal ordering." + NL + NL
    + B + "paragraph{Data, pinned.} Organisers' labels:"
)

OLD3 = (
    "pre-registration for each hypothesis, including the ones that failed, is in the versioned "
    "notebook" + NL + "file in the repository."
)
NEW3 = (
    "pre-registration for each hypothesis, including the ones that failed, is in the versioned "
    "notebook" + NL
    + "file in the repository --- present there as " + B + "emph{content}, while the ordering that makes "
    "it a" + NL
    + "pre-registration lives in the private commit times, not in the public snapshot."
)

PAIRS = [(OLD1, NEW1), (OLD2, NEW2), (OLD3, NEW3)]


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    for i, (old, new) in enumerate(PAIRS, 1):
        if t.count(old) != 1:
            raise SystemExit("항목 %d: 일치 %d 건%s  %r" % (i, t.count(old), NL, old[:90]))
        t = t.replace(old, new, 1)
    TEX.write_text(t, encoding="utf-8")
    print("OK   공개 커밋 5873da9 반영 · 개발/공개 이력 구분 · 사전등록 비주장 명시")
    return 0


if __name__ == "__main__":
    sys.exit(main())
