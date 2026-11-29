# Revision log — AIMO #44 camera-ready

작업 날짜 2026-11-26. 대상 `reports/aimo_interp_report.tex`.
규칙: **측정값을 새로 지어내지 않는다.** 모든 수는 `experiments/results/` 의 커밋된 로그에서 왔고
아래 표의 "근거 파일" 이 그 출처다. 결과 파일과 논문이 다르면 **결과 파일이 기준**이다.

기계 검증 두 개가 이 문서의 주장을 받친다:

* `analysis/report_numbers_check.py` → `report_numbers_check.txt` —
  .tex 의 3~4자리 소수 **188개 전부**가 커밋된 로그 안에 있다(미확인 **0개**).
  사정거리: 정수와 두 자리 리더보드 점수는 범위 밖이다.
* `analysis/report_pagecount.py` → `report_pagecount.txt` —
  쪽수 계산 구역(Abstract + §1–§7) **6쪽**, 전체 14쪽, 오류 0, 미정의 참조 0.

---

## 1. 바꾼 숫자 — 이전 → 새 값 → 근거

| # | 위치 | 이전 | 새 값 | 근거 파일 |
|---|---|---|---|---|
| 1 | 초록·§3 표 1 1행·결론 | 프로브 $0.872$ | **$0.850$** (층 $L/2$ 로 맞춘 값). $0.872$ 는 "층 4후보 내부CV" 로 캡션에 병기 | `cr_layer_matched.txt` |
| 2 | §3 표 1 1행 모델별 | $0.981$ / $0.762$ / $0.874$ | **$0.990$ / $0.686$ / $0.874$** (층 $L/2$) | `cr_layer_matched.txt` |
| 3 | 초록·§3·부록 | 분류기 span $0.109$ | **$0.232$** ($0.109$ 는 다섯 중 앞 넷의 폭이었다) | `p1_lit_report.txt` 31–34행, `cmp4_report.txt` |
| 4 | §5 본문 | "fifteen of twenty rows sit below $0.606$" | **22행 중 14행**이 아래, 1행(B2)이 같음 | `aimo_interp_report.tex` 표 2 자체를 다시 셈 |
| 5 | §5 본문 | "seven rows below $0.5$" | **4행** (B1 0.413 · B3 0.455 · B4 0.481 · B5 0.405) | 같은 표 |
| 6 | 초록·§4(b) | "약 1/4 의 라벨이 뒤집힌다" | **같은 설정** 16/17 ($k{=}8$) · 14/19 ($k{=}4$) / **바뀐 설정** 13/20 · 13/21 · 12/18 | `aaai/label_repro.txt`, `temp_sens_report.txt`, `dsrelabel_compare.txt` |
| 7 | §5·부록 표 3 | 심은 신호 $20\sigma$ → $0.696$ "at the dimensionality we use" | $d{=}400$ 에서 $0.696$, **실제 차원 $3584$/$4096$ 에서 $0.53 \pm 0.09$** | `cr_planted_dims.txt` |
| 8 | §6·부록 | "$911$ s, 28% of the budget" (분모 불명) | **28% of the 3300 s soft cap** (3600 s 기준으로는 25%) | `ttp_budget.txt` 5·13행 |
| 9 | §4(b) | "$0.721 \to 0.571$ … nothing changed but the sample count" | 어느 쪽이 어느 $k$ 인지 명시: **$0.721$ = $k{=}8$ 라벨 · $0.571$ = 같은 30문제의 $k{=}4$ 라벨** | `flipent_report.txt` |
| 10 | 제목·초록·Claims·결론 | "self-generated labels **overestimate**" (인과 단정) | "**can** overestimate" + "다섯 차이 중 **측정 가능한 후보**" | — (주장 범위 수정) |
| 11 | §2 | 상수 기준선 $0.606$ 만 제시 | **사례 단위 $0.732$ · 문제 단위 $0.606$** 을 구분해 제시 | `cr_case_level.txt` |
| 12 | §5 표 2 캡션 | "R3 uses a different 19-problem label set" | **B7** (표의 행 이름과 통일) | 표 자체 |

### 바꾸지 않은 것과 그 이유

* **$0.573$ / $0.610$** (주최측 라벨 쪽 두 값) — 그쪽은 원래부터 층 $L/2$ 고정이라 수정 불필요.
* **$0.868$ / $0.175$ / $0.693$** (예산 벽) — 리뷰어 지적 없음, 로그와 일치.
* **$82/82$** (라벨 규칙 재현) — 값은 맞고, 다만 **in-sample** 이라는 단서는 이미 부록에 있었다.
* 흔들림 숫자 중 `aaai_stability_report.txt` 의 부분추출 곡선($0.2$–$16.6\%$)은 **조건부 하한**이라는
  단서와 함께 §4(b) 에 새로 넣었다 — 이전 판에는 없던 측정이다.

---

## 2. 새로 계산한 값과 스크립트 (전부 GPU 0)

다섯 개 전부 **기존 특징 캐시와 기존 라벨만** 읽는다. 커밋 `c7a50b6`.

| 스크립트 | 왜 | 핵심 결과 | 출력 |
|---|---|---|---|
| `analysis/cr_baselines93.py` | EJxd (3): 93개 자체 라벨에서 **프로브와 같은 fold** 로 길이 단독·base_acc 단독 AUC | 길이 $0.621$ · `base_acc` $0.505$ · 풀이길이 $0.475$ · greedy정답 $0.504$ (프로브 $0.872$) | `cr_baselines93.txt/.json` |
| `analysis/cr_layer_matched.py` | 6ceS: 표 1 캡션은 "$L/2$ 고정" 인데 코드는 폴드 안에서 층을 고른다 — **코드가 기준** | $L/2$ 로 맞추면 $0.990/0.686/0.874$, 모델평균 **$0.850$** (4후보 $0.872$) | `cr_layer_matched.txt/.json` |
| `analysis/cr_planted_dims.py` | EJxd (5): 심은 신호 차원이 24 인지 400 인지 | $d \in \{10,24,40,400,3584,4096\}$ × $\sigma \in \{1,3,8,20\}$, 시드 5회. **$20\sigma$ · $d{=}3584$ → $0.534 \pm 0.088$** | `cr_planted_dims.txt/.json` |
| `analysis/cr_case_level.py` | jEia: **모델별 사례 단위** 표 | 사례 상수 $0.732$ · 길이 $0.704$ · 프로브 $0.620$; 모델별 robust율 $0.667$–$0.778$ | `cr_case_level.txt/.json` |
| `analysis/cr_fig_maxdrop.py` | jEia: `max_drop` 히스토그램에 $0.10$/$0.25$ 표시 | 주최측 서로 다른 값 **35개**(격자 0.01) · 우리 **8개**(0.125) · 중간대역 11행 vs **0행** | `reports/fig_maxdrop.pdf`, `cr_fig_maxdrop.txt` |

**재현 게이트를 세 스크립트에 박았다.** 행 집합이나 경로가 어긋난 채로 새 수를 내면 비교가 깨지므로:

* `cr_baselines93.py` — 세 모델 프로브 AUC 가 커밋된 `probe_gen_report_supp_w2048.txt` 와
  소수 셋째 자리까지 같아야 진행. **통과** (0.981 / 0.762 / 0.874).
* `cr_layer_matched.py` — 같은 게이트. **통과**.
* `cr_planted_dims.py` — `label_audit.txt` (e) 의 $d \in \{10,40,400\}$ × 4$\sigma$ = **12칸 전부**
  일치해야 진행. **통과**.

### 새 계산에서 드러난 것 둘 (리포트에 반영)

1. **표 1 의 세 행은 서로 다른 설정이었다.** 1행만 층 4후보 내부CV, 2·3행은 $L/2$ 고정
   (주최측 쪽 특징 파일에 $L/2$ 만 추출돼 있다). 맞춰도 간격은 유지된다($0.850$ vs $0.573$–$0.610$).
2. **심은 신호의 시드 1회 값은 믿을 수 없었다.** $d{=}3584$, $20\sigma$ 에서 시드 0 은 $0.369$
   (우연 **아래**)였는데 5회 평균은 $0.534 \pm 0.088$ 이다. 시드 1회였다면 "far below chance" 로
   적었을 값이고, 그건 이 논문이 §4(c) 에서 경고하는 바로 그 오독이다. **평균±표준편차를 쓴다.**

---

## 3. 글 수정 (C2) — 무엇을 어디에 넣었나

| jEia 요청 | 어디에 |
|---|---|
| 처음 나오는 용어 정의 | §2 에 "Labels, and the two units" · "The label rule" · "Features" 세 문단 신설 |
| 가설 코드명 풀어쓰기 (`mass-mean`, `1:1 rank average` 등) | **부록 "Method codes used in Table 2"** 신설 — P1–P7 · B1–B7 · D1 · H1–H5 전부 한 줄씩 |
| 어떤 활성값을 읽었는지 | §2 Features: "그 모델의 **greedy 풀이 1개**를 프롬프트에 붙여 **순전파 1회**, 풀이 토큰 앞 $W$ 개 평균" |
| `mid-generation` · `window-2048` 정의와 중간을 고른 이유 | 같은 문단 — 누출 통제이고, 답이 풀이 끝에 있어 2048 은 $16$–$37\%$ 지점까지만 본다 |
| 예측 단위(사례 vs 문제) | §2 첫 문단 + **부록 사례 단위 표** |
| 임계값 정의 | §2 "The label rule": $\le 0.10$ robust · $\ge 0.25$ spurious · 사이는 보류 |
| 모델별 사례 단위 표 | 부록 (신규 측정) |
| `max_drop` 히스토그램 + 구간 표시 | 부록 그림 1 (신규) |
| 4(c) "robust problems move more" 를 숫자로 | 본문에 요약 1문장 + **부록 Supporting detail 에 네 도구의 모델별 값** |
| 구간 표기 | `$0.49$--$0.76$` → `$0.49$ to $0.76$` (3곳) |
| 표 1 머리글 pooled/mean | "model mean" 으로 명시 + 캡션에 정의 |
| "at bound" 정의 | 표 2 캡션에 추가 |
| 표 3(negatives) 라벨 | span 값 갱신, "four classifiers" → "five classifiers" |
| R3 → B7 | 표 2 캡션 |
| 본문 커밋 해시 → 부록 표 | `\cmt` 매크로를 **해시를 찍지 않게** 재정의하고, 부록 "Reproducing the numbers" 에 로그→커밋 대응표 |

**분량**: 계산 구역이 7쪽이 되어 1쪽을 줄였다. 지시 5절대로 **결과는 하나도 빼지 않고**,
jEia 가 "부록 가능" 이라고 명시한 둘(그림 1 · 안정성 표)을 부록으로 옮기고 설명 문장을 줄였다.
→ **6쪽** (한도 6).

---

## 4. 코드 공개 (C1)

* `analysis/build_release.py` 에 **`--camera-ready`** 모드 추가. 익명 심사판은 저자명·핸들까지
  지웠지만, 카메라레디는 저자가 밝혀진 판이므로 **공개 핸들은 남기고** 개인 정보만 지운다:
  윈도우 사용자명(= `C:\Users\...` 개인 경로)과 개인 이메일 계정 둘.
* README 에 C1 요구 항목을 전부 넣었다 — 한 줄 요약 · 논문 링크 자리 · 환경(파이썬 3.12.7 ·
  패키지 버전 표 · GPU 종류) · **표/그림 → 스크립트 → 설정 → 결과파일 대응표**(22행) ·
  피처 캐시 재생성 명령과 **측정된 GPU 시간** · 데이터셋 **버전 고정 표** · 주최측 데이터 미포함 안내.
* 같은 대응표를 논문 부록 "Reproducing the numbers" 에도 넣었다(6ceS 가 둘 다 요청).

---

## 5. 판단 필요 (사람이 정할 것)

1. **저장소 이름과 기존 공개 저장소 처리.** 기존 `minjuyang56/aimo-interp-log` 는 **익명 심사판**
   스냅샷이고 심사용 `anonymous.4open.science` 링크가 그것을 가리킨다. 지시대로 **새 저장소·새
   히스토리**로 올렸고 옛 저장소는 건드리지 않았다(익명 링크가 죽지 않게). 옛 저장소를 보관할지
   내릴지는 사람이 정한다.
2. **`paper/` 디렉터리.** 지시의 산출물 1번은 "`paper/` 아래 camera-ready PDF" 인데, `paper/` 에는
   이미 **다른 논문**(AAAI-27 워크숍 투고, 2026-11-10)이 들어 있다. 덮어쓰면 그쪽을 잃으므로
   #44 카메라레디는 `reports/` 에 두고 `paper/camera_ready_aimo44.pdf` 로 **복사본**을 뒀다.
3. **초록 길이 — 해소됐다 (§11).** 231 → 221 → **199단어**로 사내 검사기 기준(200)을
   통과했다(`report_pagecount.txt`). 대회 공고에 초록 단어 제한은 **없다**.
   **다만 그 과정에서 생긴 내 판단 하나는 남는다**: 리뷰어가 분모를 적으라고 한 흔들림 수 중
   같은 설정 두 개(**16/17 · 14/19**)는 초록에 분모째 남겼고, 설정이 바뀐 세 개
   (13/20 · 13/21 · 12/18)는 **'about two thirds' 로 묶었다**(불일치 0.350·0.381·0.333).
   세 분수는 §4.2 와 부록 D 에 그대로 있다. 묶지 않으면 초록이 다시 200단어를 넘는다 —
   분모를 전부 초록에 넣을지는 사람이 정한다.
4. **NeurIPS 양식 파일.** `neurips_2026.sty` 를 저장소에 넣지 않았다(제3자 파일 미커밋 관행).
   현재 PDF 는 폴백 프리앰블(article + geometry + times)로 빌드된 것이고, 양식을 적용하면
   **쪽수가 달라질 수 있다**. 양식 적용 후 `analysis/report_pagecount.py` 를 한 번 더 돌려
   6쪽을 확인해야 한다 — 이것이 제출 전 마지막 관문이다.
5. **6ceS 의 "호출당 160초 제한".** 그런 수치를 공식 문서·우리 로그 어디에서도 찾지 못했다.
   확인된 것은 전체 3600 s(FAQ 8)와 우리가 스스로 건 3300 s, 그리고 거기서 나온 호출당
   825 s(4호출)·1650 s(2호출)뿐이다. 논문에는 그 회계를 한 문단으로 고정해 적었고, 응답 노트에
   "160 s 의 출처를 찾지 못했다" 고 적었다. 리뷰어가 다른 수를 염두에 뒀다면 그 지적은 미해결이다.
6. **"0.01 격자 추론" (6ceS 선택 항목).** 주최측 `max_drop` 의 최소 간격이 정확히 $0.010$ 이고
   서로 다른 값이 35개, 음수가 6개라는 사실까지는 적었다(그림 1 + §3). "그러므로 샘플 수가
   100 이다" 는 **추론**이므로 "on the order of 100" 으로만 적었고 단정하지 않았다.

---

## 6. 반영하지 못한 것

* **라벨 생성 설정을 바꾼 추가 실험** — 지시 2절(새 계산은 GPU 없이)에 따라 하지 않았다.
  "다섯 차이 중 해상도만 분리" 하려면 문제집합을 고정한 채 $k$ 만 바꿔 라벨을 다시 만들어야 하고,
  그건 GPU 수십 시간이다. 한계 절에 그렇게 적었다.
* **H-FIN 의 사전등록 반복** — 같은 이유. 논문은 그것을 exploratory 로 유지한다.

---

## 7. 체크리스트 — 조건별 반영 여부

O = 반영 · △ = 부분 반영(사유 표기) · X = 미반영(사유 표기)

| 조건 | 반영 | 어디에 / 사유 |
|---|:-:|---|
| **C1** 공개 GitHub 저장소 (새 저장소·새 히스토리) | **O** | `github.com/minjuyang56/measuring-a-measurement` · 커밋 1개 · 928파일 |
| C1 커밋 작성자 noreply · 개인 이메일 없음 | **O** | `Minju Yang <minjuyang56@users.noreply.github.com>` · 트리 grep 개인 이메일 0건 |
| C1 토큰·키·개인 경로 없음 | **O** | `release_scan_tree.py --camera-ready` 키 0 · 자격증명 0 · 개인정보 0 (zip 49개 내부 포함) + 독립 grep 0건 |
| C1 README: 한 줄 요약 · 논문 링크 자리 | **O** | README 머리말 |
| C1 README: 환경 (파이썬·패키지·GPU) | **O** | README §1 (3.12.7 · 패키지 표 · RTX 2000 Ada / T4×2 / H100) |
| C1 README: 표/그림 → 스크립트 → 설정 → 결과 대응표 | **O** | README §3 (22행) · 논문 부록 G |
| C1 README: 피처 캐시 재생성 명령 + GPU 시간 | **O** | README §3 (0.69 h 생성 · 404 s/55문제 추출) |
| C1 README: 데이터셋 버전 고정 | **O** | README §2 (repo id + 파일 경로 표) |
| C1 주최측 데이터 미포함 안내 | **O** | README §2 · §6 |
| C1 논문 재현성 절에 URL | **O** | 리포트 p.14 |
| **C2** 처음 나온 용어 정의 | **O** | §2 세 문단 신설 |
| C2 가설 코드명 풀어쓰기 · 본문에서 줄이기 | **O** | 부록 E (P1–P7 · B1–B7 · D1 · H1–H5) |
| C2 어떤 활성값인지 명시 | **O** | §2 Features |
| C2 `mid-generation` · `window-2048` 정의와 이유 | **O** | §2 Features |
| C2 예측 단위 (사례 vs 문제) | **O** | §2 첫 문단 + 부록 F |
| C2 임계값 정의 | **O** | §2 The label rule |
| C2 모델별 사례 단위 표 | **O** | 부록 F (신규 측정) |
| C2 `max_drop` 히스토그램 + 0.10/0.25 구간 | **O** | 그림 1 (부록 D, 신규) |
| C2 4(c) 를 숫자로 | **O** | §4(c) 요약 + Supporting detail 모델별 값 |
| C2 표기 정리 (구간·소수·머리글·at bound·표3·R3→B7) | **O** | 각 해당 위치 |
| C2 커밋 해시를 부록 표로 | **O** | `\cmt` 재정의 + 부록 G |
| **C3-(1)** 인과 주장 좁히기 (제목·초록·결론) | **O** | "can" · 다섯 차이 명시 (한계 절) |
| **C3-(2)** 흔들림 수치 분리 + n·분모 | **O** | §4(b) + 부록 D |
| **C3-(3)** 93행 길이·base_acc 단독 AUC (같은 fold) | **O** | 표 1 하단 4행 (신규 계산) |
| C3-(3) 88 vs 93 설명 | **O** | §3 |
| **C3-(4)** 표 세기 (22행/14행/4행) | **O** | §5 |
| C3-(4) 예산 3600/3300/1650 통일 + 911 s 근거 | **O** | §2 Budget · §6 |
| **C3-(5)** 0.721·0.571 의 k 명시 | **O** | §4(b) |
| C3-(5) 심은 신호 차원 통일 + σ 정의 | **O** | §5 · 부록 B 표 4 (실제 차원까지 신규 측정) |
| C3-(5) 사전등록 self-attested | **O** | 한계 절 |
| C3-(5) 피처 캐시 재생성 계산량 | **O** | README §3 · 부록 G |
| C3-(5) 선택: AUC 범위 0.109 → 0.232 | **O** | §3 · 부록 · 표 3 |
| C3-(5) 선택: 0.01 격자 추론 | **△** | 격자·값 개수·음수는 적되 "on the order of 100" 으로만. 정확한 샘플 수는 추론이라 단정하지 않았다 |
| **6ceS** 라벨 규칙 worst vs majority | **O** | §2 The label rule |
| 6ceS 재샘플링 분모 구분 | **O** | §4(b) + 부록 D |
| 6ceS 표 1 고정 L/2 vs 폴드 내 층 선택 (코드 기준) | **O** | 층을 L/2 로 **맞춰 재계산**(0.850), 4후보 값은 캡션에 병기 |
| 6ceS `make_plan` 순열 설계 설명 | **O** | §2 · 부록 G |
| 6ceS 내부 검증 전처리 범위 (누수) | **O** | 같은 곳 (StandardScaler·PCA 는 학습분만, y 미사용) |
| 6ceS 심은 신호 = 이 파이프라인 한정 진단 | **O** | §5 · 부록 B |
| 6ceS "기각 못 함 ≠ 신호 없음" | **O** | 한계 절 |
| 6ceS 표/그림 → 스크립트 대응표 (README + 부록) | **O** | README §3 · 부록 G |
| 6ceS "호출당 160초 제한" 구분 | **X** | 그 수치를 공식 문서·로그 어디서도 찾지 못했다. 확인 가능한 회계(3600/3300/825/1650)를 §2 에 고정하고 응답 노트에 출처 요청을 적었다 |
| **산출물** camera-ready PDF (본문 ≤6쪽) | **O** | `paper/camera_ready_aimo44.pdf` · 계산 구역 **6쪽** · 전체 15쪽 |
| 산출물 공개 저장소 URL | **O** | 위 |
| 산출물 `revision_log.md` | **O** | 이 파일 |
| 산출물 `response_note.md` (영어 ≤5000자) | **O** | **4,998자** (본문 기준, 마지막 줄에 수 기재) |
| 산출물 체크리스트 표 | **O** | 이 절 |

**관문 재확인 (마지막 빌드 기준)**
`report_numbers_check` 189/189 확인 · 미확인 **0** · 남은 `\TODO` **0개** ·
쪽수 계산 구역 **6쪽** · 전체 PDF 오류 **0** · 미정의 참조 **0** ·
공개 트리 스캔 키 0 · 자격증명 0 · 개인정보 0.

---

## 8. 작업 중 내가 낸 오류와 그 수정 (기록)

1. **길이 방향을 반대로 적었다 (수정됨).** C3-(3) 설명 문단에 "length ranks 0.332, 0.431,
   0.207, i.e. **longer is robust** here, the opposite of its direction on the organisers' 33"
   라고 썼는데 **틀렸다**. 점수를 `+log(단어수)` 로 뒀으므로 AUC < 0.5 는 robust 쪽이 **짧다**는
   뜻이다. 직접 재서 확인: robust 평균 단어 **45.2 / 50.5 / 43.3** vs spurious **83.2 / 73.9 /
   64.0** — 세 모델 모두 robust 가 짧고, 공식 33('짧을수록 robust')과 **같은** 방향이다.
   혼동의 출처는 `h23_length_proxy.txt` 의 "길수록 robust 0.372" 인데 그건 **다른 묶음**
   (Skywork k=4 88행)이고, 부호 반전 주장은 거기서만 성립한다.
   → `analysis/_cr_fix_length_dir.py` 로 "shorter is robust … the same direction" 으로 고쳤다.
   숫자 검증기는 이 오류를 **잡지 못한다** — 문자열 일치만 보므로 0.332 는 로그에 있고 방향
   서술은 검사 범위 밖이다. 그 한계가 실제로 드러난 사례라 여기 남긴다.

2. **심은 신호를 시드 1회로 읽을 뻔했다 (수정됨).** `d=3584`, 20σ 에서 시드 0 은 **0.369**
   (우연 아래)였고 그대로 적었으면 "far below chance" 가 될 뻔했다. 5시드 평균은
   **0.534 ± 0.088** 이다. 이 논문이 §4(c) 에서 경고하는 바로 그 오독이라 평균±표준편차를 쓴다.

3. **첫 심은신호 확장이 원본 표를 재현하지 못했다 (수정됨).** 라벨을 `[1]*20+[0]*13` 으로
   정렬해 만들었더니 `StratifiedKFold` 의 분할이 달라져 `label_audit.txt` 와 어긋났다
   (d=10/3σ 가 0.885 vs 원본 0.996). **공식 33 의 실제 라벨을 실제 순서로** 쓰도록 고치고
   12칸 재현 게이트를 박았다 — 통과.

---

## 9. jEia 질문 (3) 에 대한 추가 수정 — "8번 푼 것 중 어느 것인가"

리뷰어가 **세 가지**를 물었고 셋째가 논문에 **명시돼 있지 않았다**:
(1) 어느 지점을 읽었나 · (2) 왜 중간인가 · (3) **8번 푼 것 중 어느 것의 머릿속인가**.

(1)(2)는 §2 Features 문단이 답한다. (3)은 "one greedy continuation" 과 "a label aggregates
k=8 stochastic ones" 로 **추론만 가능**했다 — 리뷰어가 물었다는 것은 안 읽혔다는 뜻이다.

**정확한 답: 여덟 중 어느 것도 아니다.** 라벨의 8샘플은 T=0.6 확률적 샘플이고
**텍스트를 저장하지 않았다**(정확도 집계만 남겼다 — `genlab_v2.py:306` 의 `greedy_text` 저장이
`if do_traj` 안에 있었고 k=8 실행은 전부 `--no-traj` 였다. k=8 라벨 파일 4종 전수에서
`greedy_text` 0건). 그래서 특징은 **같은 프롬프트로 나중에 다시 돌린 9번째 greedy 생성**이다.

→ §2 Features 마지막 문장을 바꿔 **"not one of the eight samples the label aggregates"** 를
명시하고, 그 비대칭(결정적 특징 vs 8샘플 평균 라벨)을 측정으로 받쳤다(4샘플 평균 0.757, 더 나쁨).
재검증: 쪽수 계산 구역 **6쪽** 유지 · 오류 0 · 미정의 참조 0 · 숫자 189/189.

## 10. pooled vs model mean — 머리글 지적의 뒷정리 (EJxd 선택 항목)

**원래 제출본의 표 1 머리글은 `pooled / mean` 이었다**(커밋 `12c6792`). 슬래시 하나로 서로 다른
두 통계를 뭉갰고, 그 아래 숫자는 **mean 하나**였다. 카메라레디에서 머리글을 `model mean` 으로
바꾸고 캡션에 정의를 박았는데, **같은 오류가 한 군데 더 살아 있었다.**

### 10.1 고친 것 셋
| 위치 | 전 | 후 |
|---|---|---|
| 부록 H (Submissions, 지명 문단) | `transfer at pooled AUC $0.610$` | `transfer at a model-mean AUC of $0.610$` |
| 부록 A 표 H16/H16b 행 | `prefill pooled probe` | `prefill probe, token-mean pooled` |
| 표 1 캡션 | 정의만 | 정의 + **두 집계가 0.573 에서 겹친다는 사실** |
0.610 의 출처 `org_sub2048_transfer.txt` 는 그 값을 **`모델평균 AUC 0.610`** 으로 적는다 →
부록 H 의 'pooled' 는 틀린 이름이었다. H16 행의 `pooled` 는 **토큰축 평균풀링**이라 뜻이 또
달랐다 — 한 단어가 이 리포트에서 **세 가지**를 가리키고 있었다(모델 간 점수 풀링 · 모델별 AUC
평균 · 토큰축 풀링).

### 10.2 표 1 3행 대조 — **행은 맞고, 내 설명이 틀렸다**
민주 지적으로 `org_train_report.txt` 를 전수 대조했다. 그 로그는 집계를 **셋** 적는다:
| 로그 줄 | 값 | 실제 계산 (`org_train_eval.py:143,149`) |
|---|---:|---|
| `풀링 99행` (주지표) | **0.573** | 폴드밖 점수를 (모델,문제) 99행으로 모아 AUC 한 번 |
| `모델평균 33행` | **0.581** | `avg = np.mean(stack(세 모델 점수))` → 33문제 AUC |
| 모델별 AUC | 0.565 / 0.638 / 0.515 | → 산술평균 **0.5727 → 0.573** |
**표 1 은 정확하다**: 모델별 세 수가 로그와 글자 그대로 일치하고, 캡션 정의(모델별 AUC 평균)대로
0.5727 → 0.573 이다. 초록·§3·결론의 `0.573–0.610` 도 같은 정의라 **고칠 숫자가 없었다.**
**틀린 것은 내가 대화에서 적은 라벨이다** — "모델평균 0.581 vs 풀링 0.573" 이라고 했는데
0.581 은 '모델별 AUC 의 평균' 이 아니라 **'세 모델 점수를 평균한 뒤 낸 AUC'** 다. 로그가 그것을
'모델평균' 이라 부르는 바람에 그대로 옮겼다.

**남은 위험은 숫자가 아니라 이름이었다**: 표 1 의 0.573(모델별 AUC 평균)과 표 2 P2 의
0.573(풀링 AUC)이 **서로 다른 통계인데 같은 값으로 찍힌다**(차 −0.0003). 리포트가 그 사실을
어디에도 안 적어서, 로그와 대조하는 독자는 0.581 을 찾으며 혼란에 빠진다 → 표 1 캡션에 명시했다.

### 10.3 숫자 검증기가 거짓 통과를 했다 — 그래서 출처를 만들었다
`report_numbers_check.py` 가 `0.5727` 을 '확인됨' 으로 찍었는데, 실제 일치 파일은
**무관한 Olmo 엔트로피 JSON** 두 개였다(`entlens/…_p2.json` · `flipent/…_p2.json`).
그 검증기가 스스로 적어 둔 한계("문자열 일치만 본다")가 실현된 것이다.
→ `analysis/table1_aggregates.py`(커밋 `f9025c1`)를 새로 두어 **표 1 세 행 전부**를 근거 로그의
모델별 값에서 다시 평균하고, 로그가 같이 적은 값과 대조해 **어긋나면 멈추게** 했다. GPU 0 · 비용 0.
```
[1행] L/2 고정 0.990/0.686/0.874 -> 0.8500 (로그 0.850 · 일치)
      4후보 CV 0.981/0.762/0.874 -> 0.8723 (로그 0.872 · 일치)
[2행] 전이     0.642/0.627/0.562 -> 0.6103 (로그 0.610 · 일치)
[3행] 직접학습 0.565/0.638/0.515 -> 0.5727 (풀링과 -0.0003 · 점수평균과 -0.0083)
```
본문 출처와 부록 G 매핑표에 그 로그를 추가했다. **사전등록 1회 실행 산출물은 다시 돌리지 않았다** —
이 스크립트는 그 로그를 읽기만 한다.

### 10.4 응답 노트 — 귀속을 EJxd 로 고쳤다
머리글 항목이 C2(가독성 = jEia) 목록에 들어가 있었는데, 그건 **EJxd 의 선택 항목**이다 →
C3-(5)(EJxd) 문단으로 옮겼다. 한도가 4자뿐이어서 뜻을 바꾸지 않는 압축 넷으로 자리를 만들었다
(`planted feature dimension`→`planted dimension` · `left the body for Appendix G`→`moved to
Appendix G` · `Appendix E`→`App. E` · `"on the order of 100 samples"`→`"order 100 samples"`).
본문 **4,998자 / 한도 5,000** (여유 2).
부수로 글자 수 셈법을 명시했다 — 옛 주석의 `4997` 은 꼬리 개행 한 자를 뺀 값이었다. 이제 주석이
`(LF line endings, body only)` 로 세는 방식을 적는다. 어느 셈법이든 한도 안이다.

### 10.5 재검증
쪽수 계산 구역 **6쪽** · 전체 14쪽 · 오류 0 · 미정의 참조 0 · `\TODO` 0 ·
숫자 190/190 확인 · 요약 221단어(사내 기준 200 초과, 학회 한도 없음 — §5 '판단 필요' 유지).

## 11. 초록 재작성 (수정 목록 8번 — 가독성 + 내부 모순)

**가장 많이 읽히는 단락이 가장 불친절했다.** 지적 넷을 전부 받았다: 정의 없는 용어
(`max_drop`·`k=8`·`24 → 0`·셔플 null 폭) · 숫자 15개 이상 · 한 문장에 과적 · 흐름 부재.
틀은 **문제 → 방법 → 결과 → 원인 후보 → 의미** 로 바꿨다. 스크립트 `analysis/_cr_abstract.py`
(멱등 · 정규식 미사용).

### 11.1 **고치면서 사실 오류 둘을 잡았다** — 이게 이 작업의 실제 수확이다
1. **옛 초록은 자기모순이었다.** 2문장이 "통과한 규칙이 하나 있고 테스트타임에 못 쓴다" 인데
   끝에서 "At $n{=}33$ nothing clears its shuffle null on accuracy" 라고 적었다. 표 2 에서
   **H3·H4·H5(자연종료)가 실제로 null 을 넘는다**(H2 는 at bound). 즉 뒤 문장이 틀렸다.
   → **"nothing we pre-registered clears its own shuffle null"** 로 바꿨다. 사전등록 행
   P1–P7 · B1–B7 · D1 은 전수 `no` 이고, 넘는 행은 전부 탐색(라우팅을 결과 보고 골랐다)이다.
2. **내가 1차로 쓴 대체 문장도 틀렸다.** 제안문의 "nothing beats always predicting robust" 를
   그대로 받았는데, 표 2 의 **P5(길이와 1:1 랭크 평균)가 정확도 0.626 > 상수 0.606** 이고
   본문도 "7개 행이 상수 위" 라고 적는다. → "상수가 **대부분**(22행 중 14행) 위" 로 고쳤다.
   **제안문을 검산 없이 넣었으면 새 오류를 심을 뻔했다.**

### 11.2 양보하지 않은 것 둘 (리뷰어 요구라서)
* **EJxd (1)**: 원인 단정 금지 → `The leading candidate we can measure is label resolution`.
* **EJxd (2)**: 재실행 일치율을 **분모와 함께**, **같은 설정 / 설정 바뀜을 구분**해서
  → `agree on 16/17 at 8 samples but 14/19 at 4, and on about two thirds when a setting also
  changed`. 제안문은 분모를 빼고 `6% / 약 1/4` 로 줄였는데, 그러면 EJxd 가 명시적으로 요구한
  '분모' 가 초록에서 사라진다 → **분모를 살렸다**. 세 changed-setting 분수(13/20·13/21·12/18)는
  본문 §4.2·부록 D 에 그대로 두고 초록에선 'about two thirds' 로 묶었다 (불일치 0.350·0.381·
  0.333 → '약 1/3' 의 여집합). **이 묶음은 내 판단이므로 §5 '판단 필요' 에 올린다.**
* 방향도 본문과 맞췄다 — 1차 초안은 **불일치**(1/17·5/19)로 뒤집어 썼는데 본문·응답 노트는
  **일치율**(16/17·14/19)이다. jEia 의 표기 일관성 지적에 걸리므로 일치율로 되돌렸다.

### 11.3 출처 (전부 커밋된 로그)
| 초록의 수 | 로그 |
|---|---|
| 0.850 / 0.573–0.610 | `cr_layer_matched.txt` · `org_sub2048_transfer.txt` · `org_train_report.txt` · `table1_aggregates.txt` |
| 82 public rows | `org_label_rule.txt` (82/82) |
| 8 samples vs 약 100 | `org_label_rule.txt` (주최측 격자 0.01 → 약 100샘플) |
| 16/17 · 14/19 | `aaai/label_repro.txt` (94.1% · 73.7%) · `label_repeat.txt` |
| about two thirds | `temp_sens_report.txt`(n=20 불일치 7) · `dsrelabel_compare.txt`(13/21 62% · 12/18 67%) |
| 20σ → 0.53 ± 0.09 | `cr_planted_dims.txt` |

### 11.4 결과
**요약 221단어 → 199단어** (사내 기준 200 이하 **통과** — §5 에 '판단 필요' 로 올려 뒀던
221단어 항목이 이로써 닫힌다). 숫자 15개 이상 → 8개.
쪽수 계산 구역 **6쪽** · 전체 14쪽 · 오류 0 · 미정의 참조 0 · `\TODO` 0 · 숫자 190/190.
응답 노트는 손대지 않았다 — C3-(1)("초록이 resolution 을 candidate 로 부른다")과
C3-(2)(분모 병기)가 **새 초록에서도 그대로 참**이다.

### 11.5 작업 중 낸 오류 (기록)
heredoc 이 백슬래시를 먹는 함정에 **이 프로젝트 13·14번째**로 걸렸다 — `\begin` → `\begin`.
내가 §10 직후에 "백슬래시 편집은 파일로 쓴 뒤 실행" 이라고 적어 두고도 두 번 더 밟았다.
덧붙여 내 정규식 버그 둘(`\end` 의 `\e` 가 bad escape · 문자클래스 `[{}$~\]` 미종결).
→ 스크립트는 **Write 로만** 만들고, LaTeX 마커는 **정규식 없이 문자열 탐색**으로 찾게 고정했다.

## 12. 가독성 지시문 반영 (메타리뷰 조건 2) — 2026-11-29

측정값은 **하나도 바꾸지 않았다.** 새로 **잰** 것 하나(표 1 1행의 셔플 널)와 **고친 사실 오류
셋**이 있고, 나머지는 문장·배치다.

### 12.1 새로 측정한 것 — 표 1 1행의 셔플 널 (리뷰어 질문 2)
표 1 은 주최측 두 행에만 널 상단(0.71 · 0.72)을 붙이고 **비교 기준인 0.850 에는 안 붙였다**.
같은 방식으로 재니(`analysis/cr_layer_matched_null.py` → `cr_layer_matched_null.txt`,
널 1000 · 층 L/2 고정 · C 는 순열마다 재선택 · CPU · 비용 0):
| 모델 | AUC | 널 95% | 통과 |
|---|---:|---|---|
| Skywork | 0.990 | [0.10, **0.84**] | ▲ |
| Olmo | 0.686 | [0.20, **0.75**] | 아니다 |
| DeepSeek | 0.874 | [0.06, **0.92**] | 아니다 |
| **모델평균** | **0.850** | 상단 평균 **0.83** | 넘는다(+0.02) |
| 모델평균 길이잔차 | 0.785 | 상단 평균 0.81 | **못 넘는다** |
→ **우리 쪽에 불리한 결과이고 그대로 적었다**: 0.850 은 자기 널을 **0.02 차로** 넘고, 3모델 중
**1모델만** 개별 통과하고, 길이잔차는 **못 넘는다**. DeepSeek 널이 넓은 이유는 spurious 가
32문제 중 3건이기 때문이다. 즉 표 1 의 대비는 **점추정의 대비**이고 양쪽 다 이 n 에서 유의하지
않다 — §5 가 반대 방향에서 말하는 것과 같은 결론이다. 표 1 캡션에 한 구절, 부록
`Supporting detail` 에 전문을 넣었다.

### 12.2 고친 사실 오류 셋 (전부 '주장을 약하게' 하는 방향)
1. **초록의 자기모순**: 2문장 "통과한 규칙이 하나 있다" vs 끝 문장 "아무것도 널을 못 넘는다".
   표 2 에서 **T3·T4·T5 가 실제로 넘는다**(T2 는 at bound) → **"사전등록한 것 중엔 없다"** 로.
2. **§5 제목과 Claim (4)의 "nothing beats a constant predictor"** → 같은 절 본문이
   "22행 중 **7행이 상수 위**"라고 적는다(표 2 P5 정확도 0.626 > 0.606). 제목을
   **"nothing we pre-registered clears its null"**, Claim 을 "상수가 22행 중 14행 위" 로 고쳤다.
   **지시문이 준 대체 문장도 같은 오류를 담고 있었다** — 검산 없이 넣었으면 새 오류를 심었다.
3. **AI 사용 진술의 모순**: "AI 가 측정을 실행했다" ↔ "숫자 생산에 AI 관여 없음". 경계를 좁혀
   적고(스크립트를 실행했을 뿐, 어떤 수치도 AI 의 주장이 아니다) **낡은 수치 123 → 실측 189** 로
   고쳤다. 덧붙여 **검증기의 거짓 통과**(0.5727 이 무관한 Olmo JSON 에 우연히 있어 '확인됨' 으로
   찍혔다 — §10.3)를 같은 자리에 공개했다.

### 12.3 조용히 통과하던 조판 손상 하나 — **전용 스캐너를 만들었다**
표 1 캡션의 `Table~\ref{tab:honest}` 가 heredoc 을 거치며 `\r`(CR) + `ef{tab:honest}` 로 깨져
**본문에 글자 그대로 조판되고 있었다**. LaTeX 오류도 아니고 미정의 참조도 아니라서
쪽수 검사(오류 0)·숫자 검사(190/190) **둘 다 통과했다**.
→ `analysis/tex_corruption_scan.py` 가 (ㄱ) 외톨이 CR (ㄴ) 줄 중간 TAB (ㄷ) 백슬래시 없는 명령
잔해(`ef{`·`extbf{`·`exttt{`·`imes`·`oprule` …)를 찾는다. 현재 **0건**.
heredoc 백슬래시 함정은 이 세션에서 **13~16번째**로 재발했다 — 편집 스크립트는 **Write 로만**
만들고 LaTeX 마커는 정규식 없이 문자열 탐색으로 찾게 고정했다.

### 12.4 글만 고친 것
| 지시 | 한 것 |
|---|---|
| 1.1 절마다 결론 첫 문장 | §§2–7 여섯 절에 넣었다. §4 는 기존 문장과 중복이라 기존 쪽을 지웠다 |
| 1.2 용어 첫 등장 정의 | §1 에 **Terms** 박스 — case/problem · `max_drop` · k · shuffle null · constant predictor |
| 1.5 본문 파일 꼬리표 제거 | `\cmt` **27개**와 그것만 있던 **12줄** 삭제(부록은 불변) + 사전등록 문단에 부록 G 포인터 1문장 |
| 1.6 pooled 한 뜻으로 | 부록 H `pooled AUC 0.610` → `model-mean AUC`(§10) · H16 → `prefill mean-pooled probe` |
| 1.7 코드 이름 충돌 | 표 2 자연종료 **H1–H5 → T1–T5** · 부록 A 용어표도 같이. **표 3 의 H1–H23 은 불변**(게이트로 확인) |
| 1.8 숫자 첫 등장 설명 | `82/82` → **all 82 public rows** |
| 2 초록 교체 | §11 에 기록. 221 → **199단어** |
| 3-2 Claims | 4항 번호 목록 · (2) 를 "the one difference we can measure" 로 하향 |
| 6.2 표 2 캡션 | 'clears own null' 정의 중복 둘 → 하나 |
| 6.3 그림 1 캡션 | 첫 문장 "Our labels can take only 8 values; the organisers' take 35." |
| 7.3 부록 G 글자 잘림 | 매핑표를 `p{}` 칸으로 · 긴 경로에 `\allowbreak` · 부록에 `\sloppy`. **Overfull 5건 → 2건**(남은 건 2.87pt 와 vbox 68pt, 둘 다 쪽수 제외 구역) |
| 7.4 'a quarter' 가 k=4 | 결론이 이미 같은 문장에서 `k{=}4` 를 밝히고 있었다 — 확인만 했다 |
| 8 부록 순서 | **A 용어 → B 가설목록 → C 가짜신호 → D 해상도·재현 → E 사례단위 → F 측정결함 → G 재현 → H 제출**. 참조는 `\ref` 라 자동 갱신 · 글자 수 보존 게이트 통과 |

### 12.5 6쪽을 지킨 방법 — 실측으로 잘랐다
용어 박스와 절 첫 문장을 넣자 **7쪽**이 됐다. 감으로 자르지 않고
`analysis/_cr_measure_overflow.py` 가 끝에서부터 이분 탐색해 **초과량을 글자 수로** 쟀다
(817자 → 414자 → 0). 옮긴 것은 전부 **설명**이고, 옮기기 전에 **그 숫자가 부록에 있는지
게이트로 확인**했다:
* 표 1 캡션의 널 설명 → 부록 `Supporting detail`
* §3 분류기·규칙 단락 압축 — 일곱 숫자(0.232 · 0.872 · 0.640 · 0.49 · 0.76 · 10.9% · 82/82)가
  부록에 **전부 있음을 확인한 뒤** 줄였다
* 결론에서 뺀 0.868 · 0.175 · 0.53±0.09 → **§5·§6 에 그대로 있음을 확인**한 뒤 뺐다
* §5 의 긴 괄호(임계 −4.197174 · 9.15 ms) → **부록 H** 로 이동(존재 게이트 통과)
**결과를 빼서 쪽수를 맞춘 곳은 없다.**

### 12.6 응답 노트 — 쪽 번호를 **뺐다** (판단)
지시문 서식은 '절 번호 + 쪽 + 표/그림 번호' 인데 **쪽 번호를 전부 지웠다**. 이유 둘:
(a) 부록을 재배치해 번호가 바뀌었고 (b) **`neurips_2026.sty` 를 적용하면 쪽수가 또 바뀐다**
(§5 판단필요 4번). 지금 찍히는 쪽 번호는 폴백 프리앰블 기준이라 제출본과 어긋난다.
절·부록·표/그림 번호만 남겼고, 노트 첫 줄에 그 이유를 적었다. 본문 **4,990자 / 5,000**.
머리글 지적은 지시대로 **EJxd** 항목(C3-(5))에 있다.

### 12.7 못 한 것
* **5번 '호출당 160초 제한'** — 공식 FAQ·README·우리 로그 어디에도 없다. 지시문대로
  **문장을 넣지 않고** §5 판단필요 5번에 남겼다. 확인되는 것은 전체 3600 s(FAQ 8) ·
  자체 3300 s · 호출당 825 s(4호출)·1650 s(2호출)뿐이다.

### 12.8 재검증
쪽수 계산 구역 **6쪽** · 전체 15쪽 · 오류 0 · 미정의 참조 0 · `\TODO` 0 · 요약 **199단어** ·
숫자 **189/189 확인 · 미확인 0** · 조판 손상 **0건** · Overfull 2건(부록, 2.87pt·vbox).

## 13. 체크리스트 — 가독성 지시문 1~8번

| # | 항목 | 상태 | 근거 |
|---|---|:-:|---|
| 1.1 | 절마다 결론 첫 문장 (숫자 포함) | **O** | §§2–7 여섯 절 · §4 는 중복 제거 |
| 1.2 | 용어 첫 등장 정의 | **O** | §1 Terms 박스 (case/problem · max_drop · k · shuffle null · constant) |
| 1.3 | 한 문장 숫자 3개 이하 | **△** | 초록·Claims·§3 은 맞췄다. §5·§6 의 일부 결과 문장은 숫자가 넷 이상 — 쪼개면 6쪽을 넘긴다 |
| 1.4 | 괄호 설명 최소화 | **O** | §5 의 긴 괄호(−4.197174 · 9.15 ms) → 부록 H |
| 1.5 | 본문 파일 꼬리표 제거 | **O** | `\cmt` 27개 · 12줄 삭제 · 부록 G 포인터 1문장 |
| 1.6 | 'pooled' 한 뜻으로 | **O** | 부록 H → model-mean · H16 → prefill mean-pooled · 표 1 캡션에 겹침 명시 |
| 1.7 | 코드 이름 충돌 (H→T) | **O** | 표 2 T1–T5 · 부록 A 용어표 · 표 3 H1–H23 불변 게이트 |
| 1.8 | 숫자 첫 등장 설명 | **O** | `82/82` → all 82 public rows · 초록에서 `24 → 0` 삭제 |
| 2 | 초록 교체 | **O(수정)** | §11 — 지시문 초안의 사실 오류 둘을 고쳐 넣었다. 199단어 |
| 3-1 | 용어 박스 | **O** | 지시문은 3~4줄, 내가 9줄로 써서 7쪽이 됐다 → 6줄로 압축 |
| 3-2 | Claims 번호 목록 | **O** | 4항 · (2) 강도 하향 · (4) 사실 정정 |
| 4 | 절별 한 줄 요약 | **O** | 1.1 과 같은 작업 |
| 5 | 160초 제한 한 문장 | **X** | 출처를 못 찾았다 → 지시대로 넣지 않고 판단필요 5번 |
| 6.1 | 표 1 머리글·0.573 대조·0.850 널 | **O** | §10(대조: model mean 확정) · §12.1(널 신규 측정) |
| 6.2 | 표 2 캡션 정의 중복 제거 | **O** | 'clears own null' 둘 → 하나 |
| 6.3 | 그림 1 캡션 첫 문장 | **O** | "Our labels can take only 8 values; the organisers' take 35." |
| 7.1 | AI 진술 모순 | **O(수정)** | 지시문 문안의 `123` 은 낡은 값 → 실측 **189** 로 넣고 검증기 한계도 공개 |
| 7.2 | 부록 H pooled → model-mean | **O** | §10.1 |
| 7.3 | 부록 G 글자 잘림 | **O** | Overfull 5 → 2건(2.87pt · vbox, 둘 다 쪽수 제외 구역) |
| 7.4 | 'a quarter' 가 k=4 임을 같은 문장에 | **O** | 결론이 이미 그랬다 — 확인만 |
| 8 | 부록 순서 재배치 | **O** | A 용어 → B 가설 → C 가짜신호 → D 해상도 → E 사례 → F 결함 → G 재현 → H 제출 |
| 9-1 | 새 PDF (본문 6쪽 이내) | **O** | 6쪽 · 전체 15쪽 · 오류 0 |
| 9-2 | revision_log | **O** | §10~§13 |
| 9-3 | 응답 노트 ≤5,000자 · EJxd 귀속 | **O** | 4,990자 · 머리글 항목은 C3-(5)(EJxd) |
| 9-4 | 체크리스트 | **O** | 이 표 |

**△ 하나와 X 하나만 남았다.** △(1.3)은 6쪽 제약과 맞교환이고, X(5)는 출처가 없어 문장을
만들지 않은 것이다 — 리뷰어가 그 수를 어디서 봤는지 알려주면 한 문장으로 넣는다.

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
쪽수 계산 구역 **6쪽** · 전체 PDF **15쪽** · 오류 **0** · 미정의 참조 **0** · `\TODO` **0** ·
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
| C5 | "a planted $20\sigma$ signal reaches only 0.53" → "a $20\sigma$ signal **planted in one feature dimension and recovered through our PCA pipeline**" | 초록 · 5절 |
| C6 | "treat the score as an **upper bound until it survives** a label source you did not generate" → "treat the score as **provisional until it is validated against an independent label source**" | 7절 마지막 문장 |

### D 제출 확인
* **D7 쪽수**: 쪽수 계산 구역 **6쪽** (초록 **200단어**, 기준 200). A1 문단이 길어졌지만 그 대부분이
  **쪽수 제외 부록**으로 들어가 쪽수는 안 늘었다. 초록은 낱말만 15개 줄여 200 에 맞췄다.
* **D7 재현성**: `analysis/report_repro_check.py` 신규 — 리포트가 `\texttt{}` 로 이름 댄 파일을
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
6쪽 · 전체 15쪽 · 오류 0 · 미정의 참조 0 · `\TODO` 0 · 요약 200단어 · 숫자 **191/191 확인 · 미확인 0** ·
조판 손상 0건 · Overfull 1건(부록) · 재현성 **62/62** · 응답 노트 4,998자.

## §16 최종 수정 — 셔플 민감도, 배제 표현, 그리고 **사전등록을 거꾸로 적고 있었다** (2026-11-29)

### 1. 셔플 검정 민감도 — 폴드를 순열마다 다시 만들어도 결론이 같다
`analysis/cr_meanauc_null_refit.py` 신규 · `experiments/results/cr_meanauc_null_refit.txt` ·
CPU 1000회 · GPU 0. §15 의 널은 폴드를 **참 라벨로 층화해 한 번 고정**했고, 그 조건 때문에
섞은 라벨에서 내부 훈련분이 퇴화했다(Skywork 524/1000 · DeepSeek 965/1000 · Olmo 0/1000).
이 판은 회차마다 **`yp` 자신으로 층화한 폴드**를 새로 만들고 표준화·PCA 도 그 훈련분으로
다시 적합한다 → **퇴화가 구조적으로 사라진다**(층화가 각 폴드에 두 클래스를 보장한다).

| 지표 | 관측 | 폴드 고정 95%선 | **폴드 재생성 95%선** | 단측 p |
|---|---:|---:|---:|---:|
| 모델평균 AUC | 0.850 | 0.648 | **0.674** | 0.001 (불변) |
| 길이잔차 | 0.785 | 0.632 | **0.657** | 0.002 (불변) |
모델별 재생성 널: Skywork [0.18, 0.88] ▲ · Olmo [0.23, 0.78] · DeepSeek [0.14, 0.94].

**널이 조금 넓어졌다**(내가 §15 에서 '퇴화가 널을 깎을지 모른다' 고 적은 방향과 같은 부호이고,
크기는 0.026·0.025 로 작다). **판정은 바뀌지 않는다.** 그래서 지시의 두 갈래 중 '비슷하면
Supporting detail 에 한 문장' 쪽을 택했고, 조건부 문구("under our permutation procedure with
folds held fixed")는 **붙이지 않았다** — 조건이 결과를 바꾸지 않는다는 것을 쟀기 때문이다.
**DeepSeek 정상 섞기 35회차 한계는 지시대로 그대로 적었다**: 새 문장 끝에
"That is a sensitivity check, not a replacement for the count above: DeepSeek still contributes
only 3 spurious problems, and the fixed-fold comparison it supports rests on 35 clean draws."

### 2. 배제 표현 세 곳을 초록·결론과 같은 강도로
| 위치 | 이전 | 이후 |
|---|---|---|
| §1 Claims 2 제목 | "The classifier and the label rule **are excluded as causes**." | "**Changing the classifier does not close the gap, and our decision thresholds match the organisers'.**" |
| §3 소제목 | "It is **neither** the classifier **nor** the label rule." | "**Changing the classifier does not close the gap, and the thresholds match theirs.**" |
| Limitations | "**What we do exclude, by direct measurement, is** the classifier and the decision rule." | "**What direct measurement does support is narrower**: changing the classifier does not close the gap, and our decision thresholds match the organisers' on all 82 public rows." |
이유: 다섯 분류기의 폭(0.232)이 **행 재추출 폭(0.49~0.76)보다 작다** — 그 비교로는 '원인에서
배제' 를 주장할 수 없고, 말할 수 있는 것은 '바꿔도 격차가 닫히지 않는다' 까지다.

### 3. "by construction" 두 곳을 관찰 서술로
| 위치 | 이전 | 이후 |
|---|---|---|
| §2 | "so a model×problem interaction **is absent by construction**" | "**is not observable in the public data**" |
| Limitations | "The model×problem component is **unmeasurable on the public training set by construction**, since all 11 problems appearing for more than one model carry identical labels." | "**is not observable in the public training data**: all 11 problems that appear under two or more models carry the same label." |
**Supporting detail 의 "narrower ... by construction" 은 건드리지 않았다**(지시대로 — 독립 추출
셋의 평균이 분산 1/3 이라는 것은 수학적 사실이다).

### 4. 창 2048 — **논문이 사전등록을 거꾸로 적고 있었다**
커밋 순서로 확인했다(회상이 아니다):
| 커밋 | 시각 | 내용 |
|---|---|---|
| `bb668aa` | 10-11 10:48 | **#GEN-PROBE 사전등록(생성 전)** — "풀링 = 풀이 토큰 **앞 512개** 평균" · "**민감도: 앞 256 · 앞 2048**" |
| `ca8420a` | 10-11 15:54 | 결과: **주창 512 미입증**(모델평균 0.619 < null 상단 0.73) |
| `ed32705` | 10-12 10:53 | `#SUB-GEN2048` — **창 2048** 로 제출물 작성 |
즉 **2048 은 사전등록에서 민감도였고, 주창 512 가 통과하지 못한 뒤에 간판이 됐다.**
그런데 §2 는 그 순서를 **뒤집어** 적고 있었다:
> 이전: "**$W{=}2048$ is reported here; 256 and 512 were pre-registered sensitivities.**"
> 이후: "**$W{=}512$ was the pre-registered primary window and 256 and 2048 its sensitivities;
> $W{=}512$ did not clear its null (model mean $0.619$, Table~\ref{tab:negatives}), so the
> $W{=}2048$ reported here is an exploratory choice made after seeing all three windows.**"
**이것은 사실 오류였고 표 1 의 프로브 세 행 전부가 그 창에서 나온다** — 그래서 §2 에서
한 번 밝히면 표 1·3절·Supporting detail 이 전부 그 단서 아래 읽힌다. 0.619 는 이미
부록 B(negatives) 표에 들어 있어 새 숫자가 아니다.

### 5. 응답 노트 (4,998자 / 한도 5,000)
새 문단 하나 — "**W=2048 is exploratory — my §2 had it backwards**" (사전등록 주창이 512 였고
통과하지 못했다는 사실 + 커밋 시각 셋) · A1 문단에 폴드 재생성 결과(0.648→0.674 ·
0.632→0.657 · p 불변 · 35회차 한계)를 넣었다. 머리말에 "**one mis-stated pre-registration**" 을
추가해 철회를 먼저 알린다. 자리는 수치 없는 수식어 20여 곳에서 만들었다 — **리뷰어가 요구한
수는 하나도 빼지 않았다.**

### 검증 (전부 실측)
쪽수 계산 구역 **6쪽** · 전체 PDF 16쪽 · 오류 0 · 미정의 참조 0 · `\TODO` 0 · 요약 **200단어** ·
숫자 **192/192 확인 · 미확인 0** · 조판 손상 0건 · Overfull 1건(부록) · 재현성 **62/62** ·
응답 노트 4,998자.

## §17 공식 NeurIPS 양식을 실제로 얹었다 — 7쪽 → 6쪽 (2026-11-29)

여태 쪽수는 **폴백 프리앰블**(`geometry margin=1in` + `times`, 본문 폭 **6.5in**) 기준이었다.
공식 양식은 본문 상자가 **5.5in × 9in** 이라 쪽수가 그대로일 이유가 없었고, 실제로 달랐다.

### 양식 파일 — 2026판은 아직 없다
`media.neurips.cc/Conferences/NeurIPS2026/Styles.zip` 은 **HTTP 404**, 2025·2024판은 200.
그래서 **2025판과 2024판 둘로** 쟀다. 본문 상자(5.5in × 9in)는 두 해가 같고 결과도 같았지만,
**확인된 2026 값은 아니다** — 2026판이 공개되면 `analysis/report_pagecount_neurips.py` 를 한 번
더 돌려야 한다. 제3자 파일은 집 규칙대로 **커밋하지 않았다**(스크래치패드에서만 썼다).

### 측정 — 새 스크립트 하나
`analysis/report_pagecount_neurips.py`: 원본 `.tex` 는 **건드리지 않고** 스크래치패드에
'[NEURIPS] 두 줄을 양식으로 바꾼 사본' 을 만들어 잰다. 경계 규칙을 베껴 적지 않으려고
`report_pagecount` 의 `make_cut`·`pages`·`abs_words` 를 **import** 한다.

| 단계 | 쪽수 계산 구역 | 전체 | 오류 | 미정의 참조 |
|---|---:|---:|---:|---:|
| 폴백(이전까지의 기준) | 6쪽 | 15~16쪽 | 0 | 0 |
| 공식 양식 1차 | **7쪽** | 16쪽 | **1** | **71** |
| 공식 양식 · 수정 후 | **6쪽** | 16쪽 | 0 | 0 |
2024판으로도 **6쪽**(교차 확인). 폴백도 여전히 6쪽이다.

### 양식이 드러낸 결함 둘 — 쪽수보다 이게 중요하다
1. **`natbib` 충돌로 참조 71개가 미정의였다.** 양식이 natbib 을 **저자-연도** 모드로 올리는데
   이 파일의 참고문헌은 **손으로 쓴 번호식**이라
   `! Package natbib Error: Bibliography not compatible with author-year citations.` 가 나고,
   **그 오류가 재실행을 멈춰** `\ref` 가 전부 `??` 로 남는다. 즉 조판 미관이 아니라
   **참조가 깨진 PDF가 나온다.** 양식의 공식 옵션 **`nonatbib`** 으로 해결(오류 0 · 미정의 0).
2. **2025판은 트랙 옵션을 요구한다.** `main` 같은 것을 안 주면 `\@trackname` 미정의로
   `\maketitle` 에서 죽는다. 2026판이 같은지는 모른다.
→ 둘을 `.tex` 머리 주석의 **[NEURIPS] 전환 안내에 박아 뒀다**:
   `\usepackage[final,nonatbib]{neurips_2026}` + (양식이 요구하면) 트랙 옵션.

### 7쪽 → 6쪽: 초과량을 재고 **상세만** 부록으로 옮겼다
`_cr_measure_overflow.py` 에 `--tex` 를 붙여 양식 사본도 잴 수 있게 했고,
**2,105자 → 1,137자 → 505자 → 0** 으로 세 번에 걸쳐 비웠다. 옮긴 블록 열 개는 전부
**쪽수 제외 부록**의 새 문단 `Detail moved out of the body for the official style` 에 **전문 그대로**
들어가 있다(PDF 본문 검색으로 10/10 확인):
| 옮긴 것 | 본문에 남긴 것 |
|---|---|
| 부호 반전 검정의 수치 상세(0.669 · 0.372 · 0.704 · 0.389) | 결론 + 0.017–0.035 |
| 재실행 비율의 두 주의(이항 s.e. 6–10pp · 천장 효과) | — (부록으로) |
| 하위표집 곡선(0.2–16.6% · 0.015–0.073) | "조건부 하한" 한 줄 |
| "about a quarter flip" 자기정정 | — (부록으로) |
| 아홉 번째 샘플 비대칭의 부연 | "여덟 샘플 중 하나가 아니다" + 0.757 |
| 93 vs 88 라벨 수 설명 | — (부록으로) |
| 소프트캡 분배(3300/4 = 825 · 1650) | 3300s 와 "생성 호출 수로 나눈다" |
| 길이의 방향(0.332 · 0.431 · 0.207 · 43–51 vs 64–83) | "프로브가 그래도 넘는다" |
| 길이 규칙의 교정(−log words · 20/33) | "순위가 아니라 교정에 기댄다" |
| 라벨 감사 다섯 항목 | "다섯 항목 감사를 통과했다" |

**게이트: 파일 전체의 소수 숫자 집합(194개)이 불변이어야 한다** — 옮기는 것이지 지우는 게
아니므로 하나라도 사라지면 스크립트가 멈춘다. 세 번 다 **손실 0**.
부수로 내 C5 패치가 한 문장에 "planted in one feature dimension" 을 **두 번** 넣은 것을 고쳤다.

### 부록 표 셋의 폭 — 45pt 가 여백을 침범했다
좁아진 단에서 `tab:negatives`(**45.2pt**) · 사례 단위 표(1.6pt) · 재현 표(7.7pt)가 넘쳤다.
쪽수 제외 구역이지만 0.6인치 돌출은 눈에 보인다 → **내용을 줄이지 않고**
`\resizebox{\linewidth}{!}{...}` 로 폭만 맞췄다(폴백에서는 배율이 1 이라 모양 불변).
Overfull **3건 → 1건**, 남은 하나는 `resizebox` **안쪽 셀** 경고라 바깥 상자는 단 폭에 맞는다.

### 남긴 판단 — 5쪽인가 6쪽인가
`.tex` 머리의 쪽 예산 주석이 "<= 5 pages" 였는데 이 개정이 따르는 카메라레디 지시는 **6쪽**이다.
지금 파일은 **6쪽**이고, 공개 모집 문서가 5쪽이면 한 쪽을 더 줄여야 한다. 주석에 둘을 같이
적어 두고 **제출 전에 확인할 사항으로 남긴다** — 내가 임의로 한쪽을 고르지 않았다.

### 검증 (전부 실측)
공식 양식 **6쪽** · 폴백 6쪽 · 전체 16쪽 · 오류 0 · 미정의 참조 0 · `\TODO` 0 · 요약 **200단어** ·
숫자 **192/192 확인 · 미확인 0** · 조판 손상 0건 · Overfull 1건(부록 셀) · 재현성 **62/62** ·
PDF 세 사본 바이트 동일.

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
**저자명을 보이게 하면서 줄 번호를 끈다**(neurips_2025.sty:26-29 의 `\@neuripsfinaltrue` +
`\@anonymousfalse`; 줄 번호는 :389 의 **비-final** 분기에서만 켠다). 저자명은 보여야 하므로
`final` 을 유지하고, **양식이 비-final 에서 쓰는 같은 패키지**(`lineno`)를 직접 올렸다 →
줄 번호 모양이 공식 제출본과 같다. 이 파일에 디스플레이 수식이 **0개**(align·equation·`\[` 전부
0)라 lineno 의 알려진 수식 충돌은 해당되지 않는다.

**쪽수는 안 바뀐다는 것을 쟀다**(추측하지 않았다): 켠 뒤에도 공식 양식 **6쪽** · 폴백 **6쪽** ·
오류 0 · 미정의 참조 0. 번호가 실제로 찍힌 것도 PDF 본문에서 확인했다(1~1200 정수 토큰 1,795개 ·
최대 1024 · 연속 증가 구간 12).
**12/20 최종본에서는 프리앰블의 두 줄(`\usepackage{lineno}` · `\linenumbers`)을 주석 처리한다** —
그 지시를 주석으로 그 자리에 적어 뒀다.

### 3. 줄 번호를 손으로 세지 않았다 — `\linelabel` 로 뽑는다
줄 번호는 조판이 조금만 바뀌어도 전부 틀리고, 12/20 에 2026 양식을 얹으면 반드시 바뀐다.
그래서 노트가 가리킬 **14곳에 `\linelabel{ln:*}`** 을 박고, 그 번호를 **양식 빌드의 `.aux` 에서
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
공식 양식 **6쪽**(줄 번호 켠 상태) · 폴백 6쪽 · 전체 16쪽 · 오류 0 · 미정의 참조 0 · `\TODO` 0 ·
요약 200단어 · 숫자 192/192 · 조판 손상 0건 · 재현성 62/62 · 노트 4,966자 ·
노트 줄 번호 대조 **0/12 어긋남**(공식 양식 aux).

### 12/20 최종본 체크리스트 (이 순서대로)
1. 2026 양식이 나왔으면 교체, `\usepackage[final,nonatbib]{neurips_2026}`(+ 트랙 옵션이 있으면 그것)
2. 프리앰블의 `lineno` 두 줄 **주석 처리** (줄 번호 끔)
3. `analysis/report_pagecount_neurips.py --sty <새 양식>` 으로 **6쪽 재확인**
4. 노트를 쓸 거라면 2번을 하기 **전에** `response_note_lines.py --aux` 로 번호 갱신 ·
   머리말의 "this line-numbered PDF" 문장 조정
