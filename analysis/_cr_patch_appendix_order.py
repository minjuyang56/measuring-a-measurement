r"""가독성 지시문 (8) — 부록을 읽는 순서로 재배치한다.

지시 순서:
  A 방법 코드 설명(glossary) -> B 가설 전체 목록(negatives) -> C 가짜 신호(power)
  -> D 정답지 해상도·재현(stability) -> E 사례 단위(case) -> F 측정 오류(defects)
  -> G 재현 방법(repro) -> H 제출 기록(subs)

본문·부록의 참조는 전부 `\ref{app:...}` 이므로 **번호는 자동으로 따라온다** — 손으로 바꿀 것이
없다. 그래서 이 작업은 블록 이동만으로 끝난다.

안전장치 셋:
  * `\appendix` 뒤의 `\section{` 경계로만 자른다. 번호 없는 선두 절(Supporting detail)은
    맨 앞에 그대로 둔다.
  * 재배치 전후로 **라벨 집합과 글자 수가 같아야 한다**(한 절이 사라지거나 중복되면 멈춘다).
  * 참고문헌·AI 진술 등 `\appendix` 앞 내용은 건드리지 않는다.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "reports" / "aimo_interp_report.tex"
BS = chr(92)
SEC = BS + "section{"

ORDER = ["app:glossary", "app:negatives", "app:power", "app:stability",
         "app:case", "app:defects", "app:repro", "app:subs"]


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    i = t.find(BS + "appendix")
    if i < 0:
        raise SystemExit("\\appendix 를 못 찾았다")

    first = t.find(SEC, i)
    if first < 0:
        raise SystemExit("부록 안에서 \\section{ 을 못 찾았다")
    head, rest = t[:first], t[first:]

    #  \section{ 경계로 쪼갠다
    idx = []
    k = 0
    while True:
        k = rest.find(SEC, k)
        if k < 0:
            break
        idx.append(k)
        k += 1
    blocks = [rest[a:b] for a, b in zip(idx, idx[1:] + [len(rest)])]

    by_label = {}
    for b in blocks:
        lab = None
        for ln in b.splitlines():
            if BS + "label{app:" in ln:
                lab = ln.strip().split("{", 1)[1].rstrip("}")
                break
        if lab is None:
            raise SystemExit("라벨 없는 부록 절: " + b.splitlines()[0][:60])
        if lab in by_label:
            raise SystemExit("라벨 중복: " + lab)
        by_label[lab] = b

    if set(by_label) != set(ORDER):
        raise SystemExit("라벨 집합 불일치\n파일: %s\n지시: %s"
                         % (sorted(by_label), sorted(ORDER)))

    new_rest = "".join(by_label[l] for l in ORDER)
    if len(new_rest) != len(rest):
        raise SystemExit("글자 수가 달라졌다 %d -> %d — 중단" % (len(rest), len(new_rest)))

    if rest == new_rest:
        print("이미 지시 순서다 (멱등)")
        return 0

    TEX.write_text(head + new_rest, encoding="utf-8")
    print("OK   부록 8절 재배치:")
    for n, l in enumerate(ORDER):
        title = by_label[l].splitlines()[0].replace(SEC, "").rstrip("}")
        print("     %s. %-16s %s" % (chr(65 + n), l, title[:52]))
    print("     글자 수 보존 확인 · 참조는 \\ref 라 번호 자동 갱신")
    return 0


if __name__ == "__main__":
    sys.exit(main())
