r"""revision_log.md §14 추가 — 3차 리뷰(톤 정합성) 수정 기록."""
from __future__ import annotations

import sys
from pathlib import Path

LOG = Path(__file__).resolve().parents[1] / "revision_log.md"

SEC = """

## §14 3차 리뷰 — 결론 문장이 데이터보다 셌던 것 (2026-11-29)

리뷰어 지적의 핵은 내가 §12.1 에서 **새로 잰 널이 우리에게 불리하다는 사실**을 표 1 캡션과
7절 둘째 문장에는 적었는데, **7절 첫 문장과 초록은 그 전의 세기로 남아 있었다**는 것이다.
같은 문단 안에서 "far better than it was" 와 "neither side is significant" 가 충돌한다.
지적이 맞다. 고친 것 다섯과 그 대가를 적는다.

| # | 위치 | 이전 → 이후 | 왜 |
|---|---|---|---|
| 14.1 | 7절 첫 문장 | "Self-generated labels made a probe look **far better than it was**." → "The same probe looks strong on labels we generated and at chance on the organisers', though at this $n$ **neither score is firmly significant** (§6)." | 0.850 이 자기 널(평균 0.83)을 **0.02** 로 넘고 길이잔차(0.785)는 **못 넘는다**. '훨씬 좋아 보였다' 는 그 측정이 지지하지 않는다 |
| 14.2 | 초록 | "--- **both** inside their shuffle nulls." → "; **the latter are** inside their shuffle nulls, and **the former clears its own only narrowly**." | 표 1 캡션("clears its own null by 0.02")·Supporting detail 첫 문단(0.84/0.75/0.92)과 어긋나 있었다. 이제 세 곳이 같은 말을 한다 |
| 14.3 | 표 2 캡션 · 한계 · 부록 G | "H-FIN" **3곳** → "natural-termination rows **T1--T5**" | 표 2 행 이름이 T1–T5 인데 캡션만 옛 이름이었다(1.7 의 잔여) |
| 14.4 | 6절 둘째 문장 | "If a probe cannot read the label off internal states, the remaining option is to *act*: load the judged model…" **삭제** | 첫 문장이 같은 말을 한다 |
| 14.5 | 7절 | "Neither side is significant at this $n$ (§6)." **삭제** | 14.1 의 새 첫 문장이 그 말을 하므로 중복. 절 참조만 첫 문장으로 옮겼다 |

### 쪽수·단어수를 다시 측정으로 맞췄다 (감으로 자르지 않았다)
14.1~14.2 가 글자를 늘려 **초록 199 → 209단어(기준 200 초과)** 이고 **쪽수 계산 구역 6 → 7쪽**이
됐다. `_cr_measure_overflow.py` 가 초과량을 **418자**로 재 줬고, 세 단계로 비웠다:

1. **초록 낱말만 −10단어**(−180자): `more than twenty`→`over twenty` · `we generated ourselves`→
   `we generated` · `problem length included`→`length included` · `is above most`→`beats most` ·
   `that does clear`→`that clears` · `our thresholds reproduce`→`ours reproduces` ·
   `about two thirds … also changed`→`two thirds … changed` · `beside any probe score from them`→
   `beside any probe score`. **수치·구조는 그대로** → 199단어 복귀.
2. **중복 문장 둘 삭제**(14.4·14.5, −160자).
3. **5절의 중복 괄호 삭제**(−301자) — σ 의 정의와 "$d$ 는 심은 차원이고 PCA 성분 수가 아니다" 는
   **그 문장이 가리키는 부록 `app:power` 표 캡션에 이미 글자 그대로 있다**. 지우기 전에 그 두
   사실의 존재를 게이트로 확인했고(2/2 통과), 없으면 멈추게 해 뒀다 — 없으면 지우는 게 아니라
   옮겨야 하기 때문이다. 그 자기정정("한 초고가 혼동했다")도 부록 캡션에 남아 있다.
4. 6절 산문 두 곳(`the simplest behavioural signal in the set and` · `Lowering the cap`)의
   수식어만 줄였다.

**결과를 빼서 맞춘 곳은 없다.** 숫자 검증기 **189/189 확인 · 미확인 0** 으로 그것을 확인했다.

### 검증 (전부 실측)
쪽수 계산 구역 **6쪽** · 전체 PDF **15쪽** · 오류 **0** · 미정의 참조 **0** · `\\TODO` **0** ·
요약 **199단어** · 숫자 **189/189** · 조판 손상 스캔 **0건** · **Overfull 1건**(2.87pt, 부록 =
쪽수 제외 구역 — 직전 2건에서 vbox 하나가 사라졌다).
PDF sha256 `6c091213a0475dea` · `paper/camera_ready_aimo44.pdf` 와 공개 트리 복사본이 **바이트 동일**.

### 응답 노트
리뷰 5번이 요구한 둘은 **이미 들어 있었다** — 0.850 셔플 널 계산(0.84/0.75/0.92 · 0.02 · 길이잔차
0.785 가 0.81 미달)과 160초 제한의 확인 여부("FAQ·README·우리 로그 어디에도 없다, 포인터를
주면 좋겠다"). 빠진 것은 **'그 널에 맞춰 초록·7절의 세기를 내렸다'** 는 사실이라 한 구절을 넣고,
같은 분량을 기존 문장의 군더더기에서 뺐다(수치는 그대로). 본문 **4,998자** / 한도 5,000.

### 아직 X 인 것 하나
**5번 160초 제한** — 그대로 X. 출처를 못 찾았고 지시문대로 문장을 만들지 않았다.
"""


def main() -> int:
    t = LOG.read_text(encoding="utf-8")
    if "## §14" in t:
        print("이미 있다 (멱등)")
        return 0
    LOG.write_text(t.rstrip("\n") + SEC, encoding="utf-8")
    print("OK   §14 추가 · %d -> %d 자" % (len(t), len(LOG.read_text(encoding='utf-8'))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
