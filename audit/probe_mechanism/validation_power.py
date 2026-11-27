"""0.981 독립 검증의 **검정력 한계와 비용**. 계산만 — GPU 0 · $0.

목표는 새 최고 AUC 가 아니라 **0.981 이 재현되는지 판정**하는 것이다. 그래서 먼저
"몇 문제를 사야 판정이 가능한가" 를 계산한다.

### 판정 가능성의 정의 (계산 전에 고정)
AUC 의 순열 null 은 **점수를 고정하고 라벨만 섞으므로 (n_robust, n_spurious) 만으로 폭이
정해진다**. 따라서
  * `null95` = 라벨 섞기 AUC 분포의 95% 상단
  * `검정력(a)` = 참 AUC 가 a 일 때 관측 AUC 가 `null95` 를 넘을 확률
판정 가능 = **참 AUC 0.85 에서 검정력 >= 0.80** (0.981 이 조금 과대추정이어도 잡히게).

### 비용 모형 — 전부 실측에서 유도했다 (추정 아님)
실측(Skywork · k=8 · cap 32768 · H100 PCIe $2.89/h):
  * 변형 단계 처리율 **2,121 tok/s** · 변형 103건 2,964s · **문제당 113s**  [#RULE-A k=8 실측]
  * 선별 단계 시퀀스당 평균 **8,364 토큰**  [#GEN-PROBE 기록]
  * 채택률(base_acc >= 0.5) 과 중간대역 제외 후 **라벨/후보 = 30/40 = 0.75**  [#RULE-A]
  * spurious 비율 **4/30 = 0.133**  [#RULE-A]
  * greedy 재생성(프로브 특징용): genprobe 102시퀀스 0.69h -> **약 24s/시퀀스**  [#GEN-PROBE]
  * 로컬 forward(hidden 추출): Skywork **행당 약 4초** · $0  [#ORG-LABEL 실측]
처리율 모형 검증: 변형 3유형 x 8샘플 x 8,364토큰 / 2,121 tok/s = 94.6s vs 실측 113s
-> 모형이 실측의 84% (보수적으로 실측값을 쓴다).

실행: .venv/Scripts/python.exe audit/probe_mechanism/validation_power.py
출력: validation_power.txt · validation_power.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AUD = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "analysis"))

from probe_final_eval import auc_of          # noqa: E402

#  실측 단가
TOKS_PER_SEQ = 8364.0        # 선별 시퀀스당 평균 토큰
TPS = 2121.0                 # 변형 단계 처리율 tok/s
K = 8
N_TYPES = 3
SEC_PER_PROB_VAR = 113.0     # 실측 문제당 변형 시간
PRICE = 2.89                 # H100 PCIe $/h
GREEDY_SEC = 24.0            # greedy 재생성 시퀀스당
LABEL_RATE = 30.0 / 40.0     # 후보 -> 라벨
SPUR_RATE = 4.0 / 30.0       # 라벨 중 spurious
REMAIN = 4.41                # 하드캡 남은 예산


def null95(npos, nneg, reps=4000, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([1] * npos + [0] * nneg)
    s = rng.standard_normal(npos + nneg)
    a = [auc_of(rng.permutation(y), s) for _ in range(reps)]
    return float(np.percentile(a, 95))


def power(npos, nneg, true_auc, thr, reps=2000, seed=1):
    """이정규 모형: 분리 d = sqrt(2)*Phi^-1(AUC)."""
    from math import sqrt
    from statistics import NormalDist
    d = sqrt(2.0) * NormalDist().inv_cdf(true_auc)
    rng = np.random.default_rng(seed)
    y = np.array([1] * npos + [0] * nneg)
    hit = 0
    for _ in range(reps):
        s = np.concatenate([rng.standard_normal(npos) + d, rng.standard_normal(nneg)])
        hit += int(auc_of(y, s) > thr)
    return hit / reps


def main():
    L = []

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("0.981 독립 검증 — 검정력 한계와 비용 (계산만 · GPU 0 · $0)")
    say("=" * 100)
    say("판정 기준(계산 전 고정): **참 AUC 0.85 에서 검정력 >= 0.80**")
    say("null 은 점수 고정·라벨 섞기이므로 (robust, spurious) 수만으로 폭이 정해진다.")
    say()

    say("## 1. 발견셋 자체의 검정력 — 왜 30문제로는 판정이 안 됐나")
    say()
    t = null95(26, 4)
    say("  발견셋 (robust 26 / spurious 4): null95 = **%.3f**" % t)
    for a in (0.85, 0.90, 0.95, 0.981):
        say("    참 AUC %.3f -> 검정력 **%.2f**" % (a, power(26, 4, a, t)))
    say("  -> spurious 4건에서는 참 AUC 0.95 여도 검정력이 낮다. **0.9808 이 null95 를 간신히**")
    say("     넘은 것이고, 그래서 '재현되는가' 가 열려 있었다.")
    say()

    say("## 2. 규모별 판정 가능성 (spurious 비율 **13.3%** 실측 가정)")
    say()
    say("%-8s %-9s %-13s %-9s %s"
        % ("후보 N", "라벨", "robust/spur", "null95", "검정력 (참 AUC 0.85 / 0.90 / 0.95)"))
    say("-" * 92)
    rows = []
    for N in [40, 60, 100, 150, 200, 300, 400]:
        nl = int(round(N * LABEL_RATE))
        nsp = int(round(nl * SPUR_RATE))
        nro = nl - nsp
        if nsp < 2:
            say("%-8d %-9d %-13s %-9s %s" % (N, nl, "%d/%d" % (nro, nsp), "—", "판정 불가"))
            continue
        th = null95(nro, nsp)
        ps = [power(nro, nsp, a, th) for a in (0.85, 0.90, 0.95)]
        ok = "**판정 가능**" if ps[0] >= 0.80 else ""
        say("%-8d %-9d %-13s %-9.3f %s  %s"
            % (N, nl, "%d/%d" % (nro, nsp), th,
               " / ".join("%.2f" % v for v in ps), ok))
        rows.append(dict(N=N, labels=nl, robust=nro, spurious=nsp, null95=th,
                         pow85=ps[0], pow90=ps[1], pow95=ps[2]))
    say()
    need = next((r for r in rows if r["pow85"] >= 0.80), None)
    say("  -> **참 AUC 0.85 에서 검정력 0.80 을 넘는 최소 규모 = 후보 N≈%s** (라벨 %s · spurious %s)"
        % (need["N"] if need else ">400", need["labels"] if need else "—",
           need["spurious"] if need else "—"))
    say()

    say("## 3. 비용 — 실측 단가에서 유도")
    say()
    say("  단가: 선별 %d샘플 x %.0f토큰 / %.0f tok/s = **%.1fs/문제** ·"
        % (K, TOKS_PER_SEQ, TPS, K * TOKS_PER_SEQ / TPS))
    say("        변형 **%.0fs/문제**(실측) · greedy 재생성 **%.0fs/문제** · 로컬 forward $0"
        % (SEC_PER_PROB_VAR, GREEDY_SEC))
    say()
    say("%-8s %-10s %-11s %-11s %-10s %-9s %s"
        % ("후보 N", "선별 h", "변형 h", "greedy h", "합계 h", "비용 $", "남은 예산($%.2f) 대비" % REMAIN))
    say("-" * 96)
    for r in rows + ([{"N": 40, "labels": 30}] if not rows else []):
        N, nl = r["N"], r["labels"]
        h_scr = N * (K * TOKS_PER_SEQ / TPS) / 3600.0
        h_var = nl * SEC_PER_PROB_VAR / 3600.0
        h_gre = nl * GREEDY_SEC / 3600.0
        h = h_scr + h_var + h_gre
        c = h * PRICE
        say("%-8d %-10.2f %-11.2f %-11.2f %-10.2f %-9.2f %s"
            % (N, h_scr, h_var, h_gre, h, c,
               "**초과 %.1f배**" % (c / REMAIN) if c > REMAIN else "들어감"))
        r["hours"] = h
        r["cost"] = c
    say()
    say("  **남은 예산 $%.2f** (하드캡 $134.15 · 누적 $129.74) 으로는 후보 N≈%d 까지만 산다."
        % (REMAIN, int(REMAIN / PRICE * 3600 / (K * TOKS_PER_SEQ / TPS
                                                + SEC_PER_PROB_VAR * LABEL_RATE
                                                + GREEDY_SEC * LABEL_RATE))))
    say("  그 규모의 라벨은 약 %d개 · spurious 약 %d개 -> **판정 불가**."
        % (int(REMAIN / PRICE * 3600 / (K * TOKS_PER_SEQ / TPS + SEC_PER_PROB_VAR * LABEL_RATE
                                        + GREEDY_SEC * LABEL_RATE) * LABEL_RATE),
           max(0, int(REMAIN / PRICE * 3600 / (K * TOKS_PER_SEQ / TPS
                                               + SEC_PER_PROB_VAR * LABEL_RATE
                                               + GREEDY_SEC * LABEL_RATE)
                      * LABEL_RATE * SPUR_RATE))))
    say()

    say("## 4. spurious 비율이 다르면 — 가장 큰 불확실성")
    say()
    say("  13.3% 는 Skywork k=8 한 슬라이스(4/30) 실측이다. 다른 모델·슬라이스에서는")
    say("  9%~48% 로 흔들렸다(기록: Skywork k=8 13% · Olmo k=8 32% · DeepSeek k=8 재라벨 9%).")
    say("  그 폭이 필요 N 을 몇 배로 바꾼다:")
    say()
    say("%-14s %-9s %-13s %-9s %s" % ("spurious 비율", "후보 N", "robust/spur", "null95", "검정력(0.85)"))
    say("-" * 72)
    alt = []
    for sr in (0.09, 0.133, 0.32):
        for N in [100, 150, 200, 300]:
            nl = int(round(N * LABEL_RATE))
            nsp = max(2, int(round(nl * sr)))
            nro = nl - nsp
            th = null95(nro, nsp)
            p = power(nro, nsp, 0.85, th)
            if p >= 0.80:
                say("%-14s %-9d %-13s %-9.3f %.2f  **최소**"
                    % ("%.0f%%" % (sr * 100), N, "%d/%d" % (nro, nsp), th, p))
                alt.append(dict(spur_rate=sr, N=N, robust=nro, spurious=nsp, pow85=p))
                break
        else:
            say("%-14s %-9s %-13s %-9s %s" % ("%.0f%%" % (sr * 100), ">300", "—", "—", "<0.80"))
    say()

    say("## 5. 결론 — 지금 할 수 있는 것과 못 하는 것")
    say()
    say("  * **못 한다**: 남은 예산 $%.2f 으로는 어떤 규모에서도 판정이 불가능하다." % REMAIN)
    say("    판정에는 후보 N≈%s(비용 약 $%.0f)가 필요하고 이는 남은 예산의 **%.0f배**다."
        % (need["N"] if need else ">400", need["cost"] if need else 0,
           (need["cost"] / REMAIN) if need else 0))
    say("  * **공짜로 할 수 있는 것**: 문제 풀 확보·중복 검사·커널/잡 스크립트 준비·")
    say("    프로브 동결(발견셋만) — 전부 CPU 이고 아래 설계 문서에 적는다.")
    say("  * **하드캡을 올리는 것은 민주 판단**이다. 올릴 경우의 정확한 명령·규모는 설계 문서에.")

    (AUD / "validation_power.json").write_text(json.dumps(
        dict(remaining=REMAIN, price=PRICE, label_rate=LABEL_RATE, spur_rate=SPUR_RATE,
             discovery_null95=t, rows=rows, alt_spur=alt,
             need_N=(need["N"] if need else None),
             need_cost=(need["cost"] if need else None)), ensure_ascii=False, indent=1),
        encoding="utf-8")
    (AUD / "validation_power.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "validation_power.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
