# 프로브 기제 조사 — 데이터 계보와 측정 가능성 (PHASE 0)

조사 대상: **Skywork-OR1-Math-7B 풀이 도중 벡터 프로브의 OOF AUC 0.9808** (30문제 · robust 26 / spurious 4).
생성 스크립트 `audit/probe_mechanism/inventory.py` → `inventory.txt` · `inventory.json`. **GPU 0회 · 원본 수정 없음.**

---

## 1. 한 줄 결론

**토큰 단위 활성값이 없다. 그러나 그 평균이 덮은 풀이 원문은 30/30 있다.**
→ H1(기호)·H2(불안정)·H4(구조)는 **텍스트로** 측정 가능하고, H3(불확실성)과 모든 시계열 분석은
**새 추론 없이는 측정 불가**다.

---

## 2. 특징 파일이 실제로 담고 있는 것

`experiments/results/probe/Skywork-OR1-Math-7B_gen2048.npz`

| 키 | 모양 | 뜻 |
|---|---|---|
| `h7` `h14` `h21` `h28` | **(30, 3584)** | 층별 특징. **2차원 = 토큰 축이 없다** |
| `y` `y_fin` `y_major` | (30,) | 주라벨 · 대조 · 과반 규칙 |
| `pidx` `problems` `words` `n_tok` `gen_k` `base_acc` | (30,) | 메타 |
| `layers` | (4,) | [7, 14, 21, 28] |

**평균에서 원소를 되돌릴 수 없다.** 다만 창 256·512·2048 **세 접두 평균**이 따로 저장돼 있어
구간 `256:512` · `512:2048` 두 개는 **산술로 정확히 복원된다**
(`mean(a:b) = (b·mean(0:b) − a·mean(0:a)) / (b−a)`, 복원 오차 0.00e+00 — `skywork_auc_segments.py` 에서 검증).
**그게 이 데이터에 존재하는 유일한 시간 해상도다 — 세 구간.**

## 3. 토큰 단위 활성값 · logit · token id

`experiments/results` 전체 npz 를 크기·키로 걸러 스캔했다.

* 3차원 배열이 있는 파일: `*_gen2048_seg.npz`(**(30, 16, 3584)** = 16 구간 평균, `probe_seg.py` 산출) ·
  `sensitivity_*.npz` · `trainv2_conf_*_N512.npz`(엔트로피류, **다른 문제셋**).
  → `_seg.npz` 의 16구간은 **#CMP4 에서 만든 것**이고 토큰 단위가 아니다(구간 평균).
* `experiments/results/sae/*_hidden_l16_*.npz` 는 **(2048, 4096) 토큰 단위**지만 **Olmo 전용**이고
  Skywork 는 없다 — 이 조사의 대상 모델이 아니다.
* **`ids`·`input_ids`·`logits`·`logprobs` 키를 가진 npz: 0개.**

**→ H3(불확실성) 측정 불가.** #LIT-PLAN P2 의 토큰 엔트로피는 **공식 33문제**에 대한 것이고
이 30문제(자체 라벨)가 아니다.

## 4. 풀이 원문이 특징 행과 붙는가 — **붙는다**

`experiments/results/runpod/genprobe/oi8q4v8ia3ojq0/out/Skywork-OR1-Math-7B_greedy.json`
키: `answer` `correct` `finished` `gen_cap` `gold` `greedy` `greedy_text` `n_tok` `pidx` `problem` `set`

| 검사 | 결과 |
|---|---|
| 특징 npz 30행 ↔ 원문 매칭(텍스트 정규화) | **30/30** |
| npz `n_tok` ↔ greedy json `n_tok` 일치 | **30/30** → **그 특징을 만든 바로 그 생성** |
| `greedy_text` 길이 | 최소 3,319 · 중앙 **12,703** · 최대 119,014 자 |
| `n_tok` | 최소 1,125 · 중앙 **5,583** · 최대 32,768 |

**단 중요한 제약**: 프로브가 평균한 것은 풀이의 **앞 2048 토큰**(`n_sol_used`)이다. 전체 원문으로
특징을 재면 **프로브가 보지 못한 텍스트**를 재는 것이 된다 → 분석은 반드시
`decode(tokenize(greedy_text)[:n_sol_used])` 로 자른 창에서만 센다.

**그리고 이것은 텍스트의 성질이고 내부 표현의 성질이 아니다.** 텍스트 특징이 프로브 점수를
설명해도 말할 수 있는 것은 '프로브가 그것과 상관된 무엇을 읽었다' 까지다.

## 5. 라벨 정의 (파일로 재확인)

`runpod/labelgen32k/pj7vh1qllei51i/out/Skywork-OR1-Math-7B_off40_v2_labels.json` · 30행 · `gen_k=8` · `gen_cap=32768`

```
base_acc    = (완주 & 정답) / k            미완주는 오답 (개정 #37)
var_acc[t]  = 유형 t 변형의 같은 비율       t ∈ {rename, typos, distract}
max_drop    = base_acc − min_t var_acc[t]
label       = True (max_drop ≤ 0.10) · False (≥ 0.25) · None (사이, 제외)
rename drop = base_acc − var_acc[rename]   (적용 불가 행은 결측, 6/30)
```
규칙 재적용 불일치 **0행**. OOF 점수는 `audit/skywork_auc/skywork_auc_predictions.csv` 의 `oof_score`
(재현 AUC 0.9808, `skywork_auc_repro.py`).

## 6. 재현 설정 — 하나가 비어 있다

| 항목 | 값 |
|---|---|
| 모델 | `Skywork/Skywork-OR1-Math-7B` |
| 특징 정밀도 | **로컬 4bit nf4** (compute bf16) — `probe_gen.py` 기본값 |
| 층 후보 | hidden_states 7 · 14 · 21 · 28 |
| 창 | 풀이 앞 2048 토큰 (중첩 접두사, `probe_gen.py:88,96,98`) |
| 생성 | vLLM greedy n=1 T=0 top_p=1 seed=0 cap 32768 (`jobs/genprobe.py:107`) |
| 라벨 생성 | vLLM k=8 T=0.6 top_p=0.95 seed=0 cap 32768 (`genlab_v2.py:139`) |
| 토크나이저 | `safe_detok` / `PreTrainedTokenizerFast` |
| 프로브 | StandardScaler → PCA 24 → ℓ2 로지스틱, 층·C 폴드 내부 CV |
| 폴드 | StratifiedKFold(min(5, 소수클래스 4)) = **4** · shuffle · seed 0 |
| **체크포인트 리비전** | **기록 없음** — HF 기본 리비전을 썼고 커밋 해시를 저장하지 않았다 |

## 7. 낙관 편향의 출처 (이미 감사된 것 포함)

1. **창 선택** — 0.981 은 창 3개(256·512·2048) 중 최댓값. 사전등록 주창 512 는 **0.692**. [F-1]
2. **라벨 모집단 선별** — 38행 중 `max_drop = 0.125` 인 **8행(21%)** 이 중간대역으로 제거됐다. [F-2]
3. `base_acc ≥ 0.5` 선별 — 40문제 중 2개만 걸러 부차적. [F-2]
4. **소수 클래스 4** — 104쌍 중 불일치 2쌍. 전 파이프라인 재실행 부분추출에서 4행만 빼면
   95% 하단 **0.291**. [F-7, F-8]
5. **같은 30행을 반복 측정** — #GEN-PROBE · #DS-RELABEL · #CMP4 · F-11 · F-12 · F-13 이 같은 행을 봤다.
   **이 조사도 같은 행을 본다 → 새 발견은 전부 탐색적이고 확증이 될 수 없다.**
6. 이 조사의 텍스트 특징은 **사후에 고안**된다 → 가족별 다중비교 보정이 필수다.

## 8. 그래서 지금 측정 가능한 것 / 새 추론이 필요한 것

| | 측정 가능 (GPU 0) | 새 추론 필요 |
|---|---|---|
| H1 기호·역할 | 창 텍스트의 기호 개수·재사용·의존 거리 대리 | 기호 역할의 **표현** 자체 |
| H2 불안정·자기수정 | 창 텍스트의 사건 **후보**(자동, 미검증) + 근거 구간 | 검증된 수학적 오류 사건 라벨 |
| H3 불확실성 | **없음** | 토큰 logprob·엔트로피 (전부) |
| H4 구조·아티팩트 | 수식 비율·중첩·LaTeX·답 서식·토큰수 | — |
| 시계열 | **세 구간**(0:256, 256:512, 512:2048)과 16구간 평균뿐 | 토큰 단위 활성값 |
| rename 인과 | **없음** | rename 변형본의 활성값·정확도 |

**보존**: 이 조사의 모든 산출물은 `audit/probe_mechanism/` 에만 쓴다. 기존 실험 파일·라벨은
읽기만 한다.
