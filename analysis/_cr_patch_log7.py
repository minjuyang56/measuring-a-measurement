r"""revision_log.md §15 — 최종 감사(A·B·C·D) 기록."""
from __future__ import annotations

import sys
from pathlib import Path

LOG = Path(__file__).resolve().parents[1] / "revision_log.md"

SEC = """

## §15 최종 감사 — 내 통계 하나가 무효였다 (2026-11-29)

가장 중요한 항목부터. **A1 지적이 맞고, 그 때문에 §14 에서 내린 톤 하향의 근거도 무효다.**

### A1 모델평균의 널 — 비교 자체가 검정이 아니었다
`cr_layer_matched_null.py` 는 모델평균 **0.850** 을 **모델별 95% 상한의 평균(0.83)** 과 비교했다.
그건 검정이 아니다 — `mean(상한) != 상한(mean)` 이고, 세 모델이 독립 추출이면 평균의 분포는
개별 분포보다 **좁다**(분산 약 1/3). 즉 그 어림은 보수적인지 반보수적인지조차 정해지지 않았다.

회차별 AUC 는 로그에 저장돼 있지 않았지만 `_perm_list` 가 `default_rng(0)` 으로 순열을 고정하므로
**그대로 재계산된다**(CPU, GPU 0). `analysis/cr_meanauc_null.py` 신규 ·
`experiments/results/cr_meanauc_null.txt`. **재현 게이트 둘을 통과**해야 돌아간다:
(1) 원점수가 `cr_layer_matched.txt` 의 L/2 값과 일치 (2) 모델별 널 95% 구간이
`cr_layer_matched_null.txt` 와 소수 둘째 자리까지 일치 → '같은 널을 다시 재서 집계만 바꿨다' 가 보장된다.

| 지표 | 관측 | 옛 비교(무효) | **평균의 95% 선** | 단측 p |
|---|---:|---:|---:|---:|
| 모델평균 AUC | 0.850 | 상한평균 0.83 → "0.02 로 간신히" | **0.648** | **0.001** |
| 길이잔차 | 0.785 | 0.81 → **"실패"** | **0.632** | **0.002** |

**옛 비교는 길이잔차를 '실패' 로 보이게 했고, 올바른 검정에서는 둘 다 넘는다.**
무작위 재짝짓기 10,000회로 95% 선이 0.656 → 짝짓기 방식에 의존하지 않는다.

### A2 셔플 설계 코드 감사 — 네 항목 (줄 번호)
| 항목 | 코드 | 판정 |
|---|---|---|
| (a) 폴드가 정답에 의존? 섞을 때마다 재생성? | `probe_final_eval.py:62` `StratifiedKFold(...).split(X, y)` · `null_band` 가 `plan["outer"]` 재사용 | **참 라벨로 층화해 한 번 고정**하고 재생성하지 않는다 |
| (b) PCA·표준화·C 선택이 훈련 폴드 안에서만? | `:72-77` scaler·PCA 는 `X[tr]` 로만 적합(y 미사용) · `:88-104` 내부 CV 가 `y[tr]` 로 층·C 선택 | **그렇다.** C 는 **순열마다 다시** 고른다 → 선택 편향이 널 안에 든다 |
| (c) class-balanced 가중치를 섞은 정답으로 다시? | `:97`·`:111` `class_weight="balanced"` + `.fit(Ztr, y[tr])` | **그렇다** — sklearn 이 `fit` 에 넘긴 라벨에서 계산한다 |
| (d) 모델평균 시 모델별로 따로 섞나? | `cr_layer_matched_null.py` 가 모델마다 `null_band(y_model, ...)` 호출 | **그렇다.** 세 모델의 라벨이 서로 다르므로(26/4 · 21/10 · 29/3) 독립 섞기가 맞다 |

**(a) 가 걱정거리였다**: 폴드가 참 라벨로 층화돼 고정되므로 섞은 라벨에서는 폴드가 한 클래스로
퇴화할 수 있고, 그러면 `nested_scores:108-110` 이 그 폴드 점수를 0 으로 두거나 C 를 기본값으로
떨어뜨려 **널을 아래로 끌어내린다**(반보수적). 빈도는 크다 — 내부 훈련분 한 클래스가
**Skywork 524/1000 · DeepSeek 965/1000 · Olmo 0/1000**.
**그래서 추측하지 않고 쟀다**: 검정을 가르는 97.5%ile 에서 퇴화 회차 **0.83 vs 정상 0.84**(Skywork) ·
**0.92 vs 0.89**(DeepSeek, 정상 35회차뿐이라 잡음) → **꼬리는 깎이지 않는다.** 내 걱정이 틀렸다.
**코드는 고치지 않았다** — 설계 변경은 민주 승인 사항이라 보고만 한다.

**논문이 코드보다 셌던 곳 둘을 코드에 맞췄다**(A2 지시대로 논문을 고쳤다):
| 위치 | 이전 → 이후 |
|---|---|
| §2 용어 박스 | "A shuffle null re-runs **the whole pipeline** on 1000 permuted label vectors" → "re-fits the classifier, and re-selects its layer and C ... the fold split and the label-free standardisation and PCA are fitted **once and held fixed**" |
| §2 사전등록 | "**the full pipeline re-run** inside each" → "with the classifier and its layer and C re-selected inside each" |
| Supporting detail | 폴드 고정·층화를 **명시**하고, 옛 비교가 검정이 아니었음을 그 문단에서 **스스로 철회**한다 |

### 그래서 §14 의 톤 하향을 되돌렸다 — 다시 세게가 아니라 **정확하게**
§14 는 "0.02 로 간신히 넘고 길이잔차는 실패" 라는 **무효 숫자**에 맞춰 문장을 낮췄다.
그 숫자가 사라졌으므로 그 문장도 유지할 수 없다.
| 위치 | §14 (무효 근거) | **§15 (올바른 검정)** |
|---|---|---|
| 초록 | "the former clears its own **only narrowly**" | "the former is above its own (**p = 0.001**), though only one of three models clears alone" |
| 7절 첫 문장 | "at this $n$ **neither score is firmly significant**" | "**clears its own shuffle null** on labels we generated and **sits inside the null** on the organisers', though one model of three carries that first result" |
| 표 1 캡션 | "Significance is weak on both sides ... clears by 0.02 and **fails** the length-residual companion" | "**Row 1 clears its own null; rows 2--3 do not clear theirs.**" + 0.648 · p=0.001 · 길이잔차 0.785 vs 0.632 + "taken one model at a time, only Skywork clears alone" |
**주장이 세진 것이 아니라 대비가 선명해졌다** — 자체 라벨 점수는 자기 널을 넘고 주최측 점수는
못 넘는다. 그게 이 논문의 요지이고, 올바른 검정이 그것을 더 또렷하게 만든다. 동시에 약한 쪽도
그대로 적는다: **모델별로는 셋 중 하나만 단독 통과**이고, 퇴화가 없는 유일한 모델(Olmo, spurious 10)은
**통과하지 못한다**.

### B 일관성
| # | 이전 → 이후 | 근거 |
|---|---|---|
| B3-a | "both label sets have an **empty band**" → "Their statistic still has **11 cases** in that gap and only the labels are withheld; ours has none, because we drop the band when building labels" | 그림 1 캡션이 이미 "11 of them inside the band" 라 §2 와 어긋났다 |
| B3-b | "which **implies** on the order of 100 samples" → "which **is consistent with** about 100 samples" | 35칸·0.01 격자는 ~100 과 **양립**할 뿐 함의하지 않는다 |

### C 주장 강도
| # | 이전 → 이후 | 위치 |
|---|---|---|
| C4 | "**neither** the classifier **nor** the label rule" → "**changing among five classifiers does not close the gap**, and our decision thresholds reproduce the organisers' on all 82 public rows" | 초록 · 7절 (3절은 이미 그 형태) |
| C5 | "a planted $20\\sigma$ signal reaches only 0.53" → "a $20\\sigma$ signal **planted in one feature dimension and recovered through our PCA pipeline**" | 초록 · 5절 |
| C6 | "treat the score as an **upper bound until it survives** a label source you did not generate" → "treat the score as **provisional until it is validated against an independent label source**" | 7절 마지막 문장 |

### D 제출 확인
* **D7 쪽수**: 쪽수 계산 구역 **6쪽** (초록 **200단어**, 기준 200). A1 문단이 길어졌지만 그 대부분이
  **쪽수 제외 부록**으로 들어가 쪽수는 안 늘었다. 초록은 낱말만 15개 줄여 200 에 맞췄다.
* **D7 재현성**: `analysis/report_repro_check.py` 신규 — 리포트가 `\\texttt{}` 로 이름 댄 파일을
  정규식으로 뽑아 개발 저장소와 **공개 트리** 양쪽에서 존재를 전수 확인한다. 처음 돌렸을 때
  **5건 누락**이었고 가른 결과:
  - 거짓 양성 3: 범주로 쓴 `.npz`(파일명이 아니다) · 외부 HF 데이터셋 **안의** parquet 두 경로
    → 검사기에서 제외 규칙으로 고쳤다.
  - **실제 2**: 새 로그 `cr_meanauc_null.txt`(릴리스 재빌드로 해결) · **`dist/sub2048.zip`** —
    `build_release.py` 의 1 MB 상한에 걸려 **리포트가 지명 제출물로 이름 대는 파일이 공개본에
    없었다.** 제출 zip 전용 상한 `MAXZIP = 8 MB` 를 두어 넣었다(2.9 MB · GitHub 50 MB 한참 아래 ·
    zip 내부 신원 검사는 그대로). → 최종 **62/62 양쪽 모두 존재**.
* **D8 응답 노트**: A1 결과를 넣고 **4,998자**(한도 5,000). 자리는 ¶9 의 순열 설계 설명과 ¶11 의
  옛 0.850 문장이 새 문단과 **중복**이라 합쳐서 만들었다 — 리뷰어가 요구한 수는 하나도 빼지 않았다.
  머리말에 "**one invalid statistic of my own**" 을 적어 철회를 먼저 알린다.

### 검증 (전부 실측)
6쪽 · 전체 15쪽 · 오류 0 · 미정의 참조 0 · `\\TODO` 0 · 요약 200단어 · 숫자 **191/191 확인 · 미확인 0** ·
조판 손상 0건 · Overfull 1건(부록) · 재현성 **62/62** · 응답 노트 4,998자.
"""


def main() -> int:
    t = LOG.read_text(encoding="utf-8")
    if "## §15" in t:
        print("이미 있다 (멱등)")
        return 0
    LOG.write_text(t.rstrip("\n") + SEC, encoding="utf-8")
    print("OK   §15 추가")
    return 0


if __name__ == "__main__":
    sys.exit(main())
