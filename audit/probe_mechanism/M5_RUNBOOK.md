# #M5-REVAL 런북 — 라벨 이후 단계를 **기계적으로** 실행한다

라벨이 도착한 뒤에 명령을 생각해서 만들면 실수가 난다. 그래서 미리 적는다.
각 단계는 **앞 단계의 산출물이 실제로 있는지 확인한 뒤** 다음으로 간다
("정상 종료 메시지가 아니라 산출물 기준으로 완료 판정" — 감독관).

전제: 라벨 잡 `61580046`(H100 NVL) · 선정 `audit/probe_mechanism/math5_reval_sel.json`
(sha256 `138afa03fb1ce445…`) · 사전등록 `m5_markers.json`(sha256 `5f59382b8247d2e7…`, 개정 `1b3a16e`).

---

## 0. 라벨 산출물 확인 (프로브 점수는 아직 계산하지 않는다)

```bash
ls -la experiments/results/vast/labelgen32k/61580046/out/
# 기대: *_v2_labels.json · *_v2_screen.json · *_v2_screen_texts.json · *_v2_var_texts.json
```
sha256 기록 + **라벨 분포만** 보고(robust/spurious/중간대역/미완주 · 최종 spurious 수 ·
미완주가 spurious 를 결정한 건수). 상설 규칙 ② 로 **원문 5개를 눈으로 본다.**

정지 규칙: **최종 spurious <= 3 이면 여기서 끝낸다**(추가 문제 투입 금지). 채점기도 rc=5 로 멈춘다.

## 1. greedy 문제 파일 생성 (로컬 · GPU 0)

```bash
.venv/Scripts/python.exe audit/probe_mechanism/make_val_problems.py \
  --sel math5_reval_sel.json --out experiments/runpod/m5_problems.json
```
확인: `greedy 재생성 대상 **N문제**` 가 라벨 수와 같은가. `genprobe.json files 등록 여부: 있음`.

## 2. greedy 재생성 (Vast · 약 0.25h · H100 NVL 기준 $0.76)

```bash
VAST_IMAGE="pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime" \
.venv/Scripts/python.exe experiments/vast/launch_vast.py \
  --job genprobe --max-hours 1.0 --fastest --tries 3 \
  --job-env "GP_PROBS=m5_problems.json" --job-env "GP_CAP=32768" \
  --job-env "GP_SEQS=48" --job-env "LG_VLLM=0.31.0"
```
**띄운 직후 워치독을 하나만** (iid 를 로그에서 읽어):
```bash
.venv/Scripts/python.exe experiments/vast/watchdog.py --iid <IID> --job genprobe \
  --max-usd 1.20 --cap-usd 11.0 --max-hours 1.0 &
```
PID 확인(논리 1개여야 한다):
```powershell
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -like '*watchdog*' } |
  Select-Object ProcessId, ParentProcessId
```

## 3. 로컬 forward — 특징 추출 (GPU 로컬 · **$0**)

```bash
.venv/Scripts/python.exe experiments/probe_gen.py \
  --model Skywork/Skywork-OR1-Math-7B --quant 4bit \
  --greedy experiments/results/vast/genprobe/<IID>/out/Skywork-OR1-Math-7B_greedy.json \
  --labels experiments/results/vast/labelgen32k/61580046/out/Skywork-OR1-Math-7B_v2_labels.json \
  --suffix _m5
```
**`--suffix _m5` 가 필수다.** 산출 `experiments/results/probe/Skywork-OR1-Math-7B_gen2048_m5.npz`.
교차 선택 위험 없음: m5 파일엔 `valid` 가 없고 AIME 파일엔 `m5` 가 없다
(그래도 `validate_0981.py` 에 다중 후보 중단 가드를 넣어 뒀다).
확인: `풀이 토큰(창 상한 2048 적용 후) 최소/중앙/최대` 가 2048 에 붙어 있는가(창이 채워졌는가).

## 4. 채점 — `validate_m5.py` **1회** (설정 인자 0개)

```bash
.venv/Scripts/python.exe audit/probe_mechanism/validate_m5.py
```
주 결과 셋: 동결 AUC · 문제 단위 부트스트랩 95% CI · **정확 permutation p**.
판정은 `m5_markers.json` 의 `rule` 을 읽어 자동 적용된다(내가 고를 수 없다):
* **(a) 크기 재현** = `AUC >= 0.90 AND CI 상단 >= 0.981`
  — 의미는 **'0.981 을 배제하지 못한다'** 이고 '재현됐다' 가 아니다(개정 `1b3a16e`).
* **(b) 신호 있음 · 크기 미재현** = null95 이상이나 (a) 아님
* **(c) 확인 불가** = null95 미만 — **'효과 부재' 가 아니다**
별도: `CI 상단 < 0.981` 이면 **기존 크기 기각**. spurious <= 3 이면 **rc=5 판정 불가**.

## 5. 마무리

* 원장 정산 확인: `launch_vast.py --ledger` · 떠 있는 인스턴스 0 · 워치독 0 · PID 파일 0
* 산출물 sha256 전부 기록 · 원문 텍스트는 repo 밖 백업
* CLAUDE.md 에 한 절 추가 · 커밋

---

## 실패 시 (사고 목록 — 이번 세션에서 실제로 난 것들)

| 증상 | 원인 | 대응 |
|---|---|---|
| `Permission denied (publickey)` | `VAST_IMAGE` 기본값 `vastai/base-image` 가 키 주입을 깬다 | `pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime` 를 **반드시** 넘긴다 |
| 워치독이 정상 잡을 죽인다 | `lv.spent()` 가 미정산 `worst_usd` 예약을 섞어 더한다 | 정산액만 세는 현 버전 사용 · `--hard-kill` 없이 |
| 워치독이 안 죽는다 | `pkill -f` 가 Windows 인자를 못 잡아 **거짓 음성** | `watchdog.py --stop --iid <IID>` (PID 파일 + 조회 확인) |
| 런처 죽인 뒤 원장이 과대 | `finish()` 미실행으로 예약이 남는다 | 원장 레코드를 실비로 **수동 정산** · 사유 note |
| 변형 단계 중간 종료 | `genlab_v2.py:380` 이 전 문제를 한 호출로 생성, `:447` 에서만 저장 | **전손이다.** 상한 도달 시 destroy 하지 않는다 |
| 죽은 런처가 원장을 덮어쓴다 | 좀비 런처의 `finish()` | 재실행 전 `launch_vast` 프로세스 0 확인 |
