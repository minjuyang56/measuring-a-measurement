r"""revision_log.md §18 — 6쪽 확정 + 줄 번호 + 응답 노트의 절·줄 번호."""
from __future__ import annotations

import sys
from pathlib import Path

LOG = Path(__file__).resolve().parents[1] / "revision_log.md"

SEC = """

## §18 11/30 개정본: 6쪽 확정 · 줄 번호 켜기 · 노트에 절·줄 번호 (2026-11-29)

결정 메일(2026-11-21)로 두 가지가 확정됐고, 둘째는 **놓칠 뻔한 조건**이었다.

### 1. 쪽수는 6쪽이 맞다 — 5쪽으로 줄이지 않는다
메일 원문: *"The final version may use one additional page, for a total of **six pages of main
content**, excluding references and appendix."* `.tex` 머리의 "≤ 5 pages" 는 **첫 제출** 기준이었다.
주석을 그 인용과 함께 **"≤ 6 pages of main content"** 로 고쳤다. §17 에서 공식 양식 아래 6쪽으로
맞춰 뒀으므로 **추가 압축은 하지 않았다** — 줄일 이유가 없는데 줄이면 내용만 잃는다.

### 2. 줄 번호 — `final` 이 그것을 끈다는 것이 함정이었다
메일: *"Include a short note that says, for each condition, where and how you addressed it,
**with section and line numbers**."* 그런데 NeurIPS 양식의 `final` 옵션은
**저자명을 보이게 하면서 줄 번호를 끈다**(neurips_2025.sty:26-29 의 `\\@neuripsfinaltrue` +
`\\@anonymousfalse`; 줄 번호는 :389 의 **비-final** 분기에서만 켠다). 저자명은 보여야 하므로
`final` 을 유지하고, **양식이 비-final 에서 쓰는 같은 패키지**(`lineno`)를 직접 올렸다 →
줄 번호 모양이 공식 제출본과 같다. 이 파일에 디스플레이 수식이 **0개**(align·equation·`\\[` 전부
0)라 lineno 의 알려진 수식 충돌은 해당되지 않는다.

**쪽수는 안 바뀐다는 것을 쟀다**(추측하지 않았다): 켠 뒤에도 공식 양식 **6쪽** · 폴백 **6쪽** ·
오류 0 · 미정의 참조 0. 번호가 실제로 찍힌 것도 PDF 본문에서 확인했다(1~1200 정수 토큰 1,795개 ·
최대 1024 · 연속 증가 구간 12).
**12/20 최종본에서는 프리앰블의 두 줄(`\\usepackage{lineno}` · `\\linenumbers`)을 주석 처리한다** —
그 지시를 주석으로 그 자리에 적어 뒀다.

### 3. 줄 번호를 손으로 세지 않았다 — `\\linelabel` 로 뽑는다
줄 번호는 조판이 조금만 바뀌어도 전부 틀리고, 12/20 에 2026 양식을 얹으면 반드시 바뀐다.
그래서 노트가 가리킬 **14곳에 `\\linelabel{ln:*}`** 을 박고, 그 번호를 **양식 빌드의 `.aux` 에서
기계로 뽑아** 노트에 넣는다(`analysis/response_note_lines.py`). 멱등이고, 다시 돌리면 번호만 갱신된다.

| 라벨 | 위치 | 공식 양식 줄 | (폴백 줄) |
|---|---|---:|---:|
| `ln:terms` | §1 Terms | 29 | 27 |
| `ln:claims` | §1 Claims 2 | 39 | 36 |
| `ln:rule` | §2 라벨 규칙 | 60 | 55 |
| `ln:window` | §2 창 2048 이력 | 74 | 66 |
| `ln:budget` | §2 예산 | 83 | 74 |
| `ln:len93` | §3 길이·정답률 | 109 | 97 |
| `ln:clf` | §3 분류기 | 115 | 102 |
| `ln:flip` | §4(b) 라벨 안정성 | 140 | 123 |
| `ln:multi` | §4(c) 다변량 오독 | 154 | 135 |
| `ln:power` | §5 내부 CV | 178 | 156 |
| `ln:moved` | 부록 '본문에서 옮긴 상세' | 323 | 284 |
| `ln:null1` | 부록 1행 널 | 360 | 316 |
| `ln:case` | 부록 E 사례 단위 | 493 | 430 |
| `ln:repro` | 부록 G 재현 | 519 | 452 |

**폴백과 공식 양식의 번호가 최대 67줄 다르다** — 단 폭이 다르니 줄바꿈이 달라지는 게 당연하다.
즉 **노트의 번호는 공식 양식 PDF 에만 맞는다.** 잘못된 PDF 를 내면 심사자가 못 찾으므로
`response_note_lines.py --check <aux>` 를 넣었다: 노트의 L 번호를 그 aux 와 대조해
**0/12 어긋남이면 그 PDF 를 내면 되고**, 폴백 aux 로 돌리면 **12/12 어긋남**으로 잡아낸다
(실제로 그렇게 동작하는 것을 확인했다).

### 4. 부록으로 옮긴 숫자는 노트도 부록을 가리킨다 (민주 지적)
§17 에서 쪽수 때문에 본문 → 부록으로 옮긴 것 중 **리뷰어가 짚은 숫자** 셋의 포인터를 고쳤다:
| 조건 | 이전 포인터 | 이후 |
|---|---|---|
| EJxd 재실행 비율의 이항 s.e.·천장 효과 | §4.2 | "both now in App." + **(§4 L140, App. L323)** |
| EJxd 93 vs 88 라벨 수 | (§3) | **(now in App.)** + (§3 L109, App. L323) |
| EJxd 예산의 825/1650 분배 | (§2, §6) | "the 825/1650 split is now in App." + **(§5 L178, App. L323)** |
조건 **12개 전부**에 §·줄 꼬리표가 붙었다. 머리말에도 "Locations are section and line numbers of
this line-numbered PDF" 를 적어 **어느 빌드 기준인지** 밝혔다 — 12/20 최종본은 줄 번호를 끄므로
그때 이 문장과 번호를 같이 갱신해야 한다.

### 노트 길이
자리는 수치 없는 수식어 아홉 곳에서 만들었다(리뷰어가 요구한 수는 하나도 빼지 않았다).
**4,966자 / 한도 5,000.**

### 검증 (전부 실측)
공식 양식 **6쪽**(줄 번호 켠 상태) · 폴백 6쪽 · 전체 16쪽 · 오류 0 · 미정의 참조 0 · `\\TODO` 0 ·
요약 200단어 · 숫자 192/192 · 조판 손상 0건 · 재현성 62/62 · 노트 4,966자 ·
노트 줄 번호 대조 **0/12 어긋남**(공식 양식 aux).

### 12/20 최종본 체크리스트 (이 순서대로)
1. 2026 양식이 나왔으면 교체, `\\usepackage[final,nonatbib]{neurips_2026}`(+ 트랙 옵션이 있으면 그것)
2. 프리앰블의 `lineno` 두 줄 **주석 처리** (줄 번호 끔)
3. `analysis/report_pagecount_neurips.py --sty <새 양식>` 으로 **6쪽 재확인**
4. 노트를 쓸 거라면 2번을 하기 **전에** `response_note_lines.py --aux` 로 번호 갱신 ·
   머리말의 "this line-numbered PDF" 문장 조정
"""


def main() -> int:
    t = LOG.read_text(encoding="utf-8")
    if "## §18" in t:
        print("이미 있다 (멱등)")
        return 0
    LOG.write_text(t.rstrip("\n") + SEC, encoding="utf-8")
    print("OK   §18 추가")
    return 0


if __name__ == "__main__":
    sys.exit(main())
