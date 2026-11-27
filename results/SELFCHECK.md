# 자체 점검 — 주장 ↔ 숫자 ↔ 결과 파일

생성: `analysis/aaai_selfcheck.py`. 기계가 확인하는 것은 **그 숫자가 그 파일에**
있는지다(전역 검색이 아니라 지정 파일). 주장 문구는 사람이 쓴 것이다.

## 근거 파일

| 파일 | 있음 | 크기 |
|---|---|---:|
| `aaai/label_repro.txt` | O | 3.8 kB |
| `aaai/length_sign.txt` | O | 1.9 kB |
| `aaai_planted_report.txt` | O | 6.8 kB |
| `aaai_probe_report.txt` | O | 5.5 kB |
| `aaai_stability_paired.txt` | O | 2.8 kB |
| `aaai_stability_report.txt` | O | 9.2 kB |
| `org_label_rule.txt` | O | 5.0 kB |

## 주장별 확인

| 절 | 주장 | 근거 숫자 | 파일 | 결과 |
|---|---|---|---|---|
| §3(i) | 라벨 해상도는 1/k 이고 k=8 이면 md 격자가 0.125 다 | 0.125 | `aaai_stability_report.txt` | O |
| §3(i) | 주최측 라벨 격자는 0.01 = 약 100샘플 → 우리보다 12배 세밀 | 0.01 | `org_label_rule.txt` | O |
| §3(ii) | 독립 실행 두 번의 라벨 일치: k=8 94.1%(16/17) · k=4 73.7%(14/19) | 94.1, 73.7, 16/17, 14/19 | `aaai/label_repro.txt` | O |
| §3(iii) | 시험지 A 에서 길이 단독 AUC 0.671 | 0.671 | `aaai_probe_report.txt` | O |
| §3(iii) | 같은 30문제에서 길이 AUC 가 k=8 0.668 · k=4 0.394 로 부호 반전, 라벨 일치 23/30 | 0.668, 0.394, 23/30 | `aaai/length_sign.txt` | O |
| §4 | M3 계측 게이트: 잔차화 뒤 특징-길이 최대 상관 0.0000 | 0.0000 | `aaai_probe_report.txt` | O |
| §4 | M3 가 ρ(점수,길이) 를 −0.402 에서 +0.069 로 옮긴다 | -0.402, +0.069 | `aaai_probe_report.txt` | O |
| §5.1 | 전이 AUC: B0 0.6282 · M1 0.6218 · M2 0.6359 · M3 0.5449 · M5 0.5269 | 0.6282, 0.6218, 0.6359, 0.5449, 0.5269 | `aaai_probe_report.txt` | O |
| §5.1 | 자체 CV: B0 0.8364 · M2 0.8404 | 0.8364, 0.8404 | `aaai_probe_report.txt` | O |
| §5.1 | B0 모델별 부트스트랩 구간 (0.665 / 0.650 / 0.569) | 0.665, 0.650, 0.569 | `aaai_probe_report.txt` | O |
| §5.2 | 해상도를 내리면 B0 이 0.628 에서 0.606 으로 내려간다 | 0.628, 0.606 | `aaai_stability_report.txt` | O |
| §5.2 | k'=2 에서 라벨 불일치 5.3% · 16.6% · 2.2% | 5.3%, 16.6%, 2.2% | `aaai_stability_report.txt` | O |
| §5.2 | 짝 비교: M1 +0.0122 / −0.0064 · M2 +0.0078~+0.0109 · M3 −0.0751~−0.0858 | +0.0122, -0.0064, +0.0078, +0.0109, -0.0751, -0.0858 | `aaai_stability_paired.txt` | O |
| §5.3 | 심은 신호: 잠재값=길이면 M3 가 0.963 -> 0.540 | 0.963, 0.540 | `aaai_planted_report.txt` | O |
| §5.3 | 심은 신호: 잠재값 무상관이면 M3 가 0.967 -> 0.964 로 보존 | 0.967, 0.964 | `aaai_planted_report.txt` | O |
| §5.4 | 희소 방향(좌표축)은 σ=20 에서도 0.52 근처 | 0.523 | `aaai_planted_report.txt` | O |
| §5.4 | PCA 24 가 희소 방향을 남기는 비율 0.005~0.008 (= NPC/d 우연 수준) | 0.005, 0.008 | `aaai_planted_report.txt` | O |
| §5.4 | 조밀 방향은 0.646~0.728 로 남는다 | 0.646, 0.728 | `aaai_planted_report.txt` | O |
| §7 | 팔 C 가 M2 에 불리: 실제 라벨의 클래스 안 가중치 퍼짐 3.8~4.8배 | 3.8, 4.8 | `aaai_planted_report.txt` | O |
| 게이트 | 학습셋과 시험지 A 의 문제 겹침 0 · G1~G4 통과 | 겹침 0 | `aaai_probe_report.txt` | O |

## 논문 전체 숫자 (별도 검사기, 화이트리스트 없이)

* .tex 에서 뽑은 서로 다른 수: 92개
* 확인됨 92개 / 미확인 **0개**

출처 `experiments/results/aaai_paper_numbers_strict.txt`
(`analysis/report_numbers_check.py --tex paper/main.tex`)

## 판정

**전 항목 통과.** 논문의 주장마다 근거 숫자가 지정된 결과 파일 안에 있다.

이 검사가 보장하지 **않는** 것: 그 실험 설계가 그 주장에 적절한가 (사람 판단) ·
사전등록 시점이 맞는가 (`prereg/` 와 git 로그로 확인) · 숫자의 통계적 유의성.
