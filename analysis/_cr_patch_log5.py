r"""revision_log.md §5 '판단 필요' 3번 갱신 — 초록 길이 항목이 해소됐다.

231 → 199단어로 사내 기준(200)을 통과했으므로 그 항목을 '해소' 로 바꾸고, 그 과정에서
새로 생긴 내 판단(changed-setting 세 분수를 초록에서 'about two thirds' 로 묶은 것)을
같은 번호 아래 적는다. 낡은 '판단 필요' 를 남겨 두면 사람이 이미 끝난 일을 또 본다.
"""
from __future__ import annotations

import sys
from pathlib import Path

LOG = Path(__file__).resolve().parents[1] / "revision_log.md"

OLD = """3. **초록 길이.** 231 → 약 200단어로 줄였으나 사내 검사기 기준(200)을 아직 조금 넘는다
   (`report_pagecount.txt`). 대회 공고에 초록 단어 제한은 **없다**. 더 줄이려면 흔들림 수
   (16/17·14/19·13/20·13/21·12/18) 중 일부를 빼야 하는데 그건 리뷰어가 **분모를 적으라고 한**
   수라서 내가 임의로 빼지 않았다."""

NEW = """3. **초록 길이 — 해소됐다 (§11).** 231 → 221 → **199단어**로 사내 검사기 기준(200)을
   통과했다(`report_pagecount.txt`). 대회 공고에 초록 단어 제한은 **없다**.
   **다만 그 과정에서 생긴 내 판단 하나는 남는다**: 리뷰어가 분모를 적으라고 한 흔들림 수 중
   같은 설정 두 개(**16/17 · 14/19**)는 초록에 분모째 남겼고, 설정이 바뀐 세 개
   (13/20 · 13/21 · 12/18)는 **'about two thirds' 로 묶었다**(불일치 0.350·0.381·0.333).
   세 분수는 §4.2 와 부록 D 에 그대로 있다. 묶지 않으면 초록이 다시 200단어를 넘는다 —
   분모를 전부 초록에 넣을지는 사람이 정한다."""


def main() -> int:
    t = LOG.read_text(encoding="utf-8")
    if NEW.splitlines()[0] in t:
        print("이미 적용돼 있다 (멱등)")
        return 0
    n = t.count(OLD)
    if n != 1:
        raise SystemExit("매칭 %d회 (1회여야 한다)" % n)
    LOG.write_text(t.replace(OLD, NEW), encoding="utf-8")
    print("OK  §5 3번 갱신 — 초록 길이 해소 + 새 판단 항목")
    return 0


if __name__ == "__main__":
    sys.exit(main())
