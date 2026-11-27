"""벤치 **실측**으로 N=60 결정 — 예측과 맞대고 쿼터에 넣어 본다. CPU 전용 · $0.

실측 출처: 캐글 커널 `aimo-valbench-skywork-or1-math-7b` v2 로그 (COMPLETE).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

AUD = Path(__file__).resolve().parent

#  ── 벤치 실측 (로그에서 직접 읽은 값) ─────────────────────────────
T_FIX = 531.0        # [Gen] vLLM 준비 완료 시각 = pip + 가중치 + 엔진 로드
T_SCR, N_SCR = 2193.0, 3      # [선별] 3문제 × k=8 · 2193s · 81.6 tok/s
T_VAR, N_VAR = 7604.0, 9      # [변형] 9건 × k=8 · 7604s · 81.0 tok/s
RATE = 81.3                   # tok/s (선별 81.6 · 변형 81.0)
T_TOTAL = 10328.8
ADOPT_BENCH = 3 / 3
SESSION_S = 9 * 3600
QUOTA_H = 30.0
#  수율: 발견셋 실측(Skywork off40 k=8) 40문제 -> 채택 38 -> 라벨 30 (중간대역 8 제외)
YIELD = 30.0 / 40.0
SPUR_RATE = 4.0 / 30.0        # 그 셋의 spurious 비율 13%
MIN_SPUR = 5                  # #DS-REP 사전지정: 소수 클래스 5건 미만이면 판정 불가


def main():
    L, J = [], {}

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("캐글 벤치 실측 -> N=60 결정")
    say("=" * 96)
    say("커널 aimo-valbench-skywork-or1-math-7b **v2 COMPLETE** · 총 %.0fs = %.2fh" % (T_TOTAL, T_TOTAL / 3600))
    say()
    scr = T_SCR / N_SCR
    var_item = T_VAR / N_VAR
    var_prob = var_item * (N_VAR / N_SCR)
    say("## 1. 실측 단계 분리 (20배 환산 안 썼다)")
    say()
    say("  고정비 **%.0fs** — `[Gen] vLLM 준비` 시각. pip+가중치+엔진. **커널당 1회**" % T_FIX)
    say("    (내부 분해: pip·import 완료 t=242s · 엔진 추가 289s)")
    say("  선별   **%.0f s/문제** (3문제 %.0fs · %.1f tok/s)" % (scr, T_SCR, 81.6))
    say("  변형   **%.0f s/건** × 3건/문제 = **%.0f s/채택문제** (9건 %.0fs · %.1f tok/s)"
        % (var_item, var_prob, T_VAR, 81.0))
    say("  문제당 총 = 고정비 제외 **%.0fs** (채택률 100%% 가정) / **%.0fs** (채택률 83%%)"
        % (scr + var_prob, scr + 0.83 * var_prob))
    say()

    say("## 2. 예측 대조 — **동시성 보정이 맞았다**")
    say()
    say("  %-22s %-12s %-12s %s" % ("", "예측", "실측", "판정"))
    say("  " + "-" * 70)
    say("  %-22s %-12s %-12s %s" % ("처리율 tok/s", "149 (낙관)", "**%.1f**" % RATE, "낙관 **1.8배 틀림**"))
    say("  %-22s %-12s %-12s %s" % ("", "69 (보정 2.2x)", "", "**보정이 맞다** (오차 17%)"))
    say("  %-22s %-12s %-12s %s" % ("선별 s/문제", "533 / 1156", "**%.0f**" % scr, "보정 쪽"))
    say("  %-22s %-12s %-12s %s" % ("고정비 s", "600 (가정)", "**%.0f**" % T_FIX, "가정이 맞았다"))
    say()
    say("  -> 보정 근거였던 KV 계산(cap 32768 에서 동시 6시퀀스)이 실측으로 확인됐다.")
    say("     `max_model_len=34816` 로그가 그 계산의 전제(cap+프롬프트)와 일치한다.")
    say()

    say("## 3. N=60 이 캐글 주간 쿼터에 들어가나 — **안 들어간다**")
    say()
    say("  %-8s %-12s %-12s %-10s %-12s %s"
        % ("채택률", "문제당", "커널당 문제", "커널 수", "총 GPU-h", "쿼터 30h 대비"))
    say("  " + "-" * 86)
    rows = []
    for ad in (0.65, 0.83, 1.00):
        per = scr + ad * var_prob
        pk = int((SESSION_S - T_FIX) // per)
        nk = math.ceil(60 / max(1, pk))
        gh = (60 * per + nk * T_FIX) / 3600
        rows.append(dict(adopt=ad, per=per, per_kernel=pk, kernels=nk, gpu_h=gh))
        say("  %-8s %-12s %-12s %-10s %-12s %s"
            % ("%.0f%%" % (ad * 100), "%.0f s" % per, "%d개" % pk, "%d개" % nk,
               "**%.1f h**" % gh, "%.0f%% %s" % (gh / QUOTA_H * 100,
                                                 "들어감" if gh <= QUOTA_H else "**초과**")))
    say()
    used = T_TOTAL / 3600
    rem = QUOTA_H - used
    say(f"  벤치가 이미 **{used:.2f} h** 를 썼다(쿼터의 {used/QUOTA_H*100:.0f}%) -> 이번 주 남은 것 약 **{rem:.1f} h**")
    per83 = scr + 0.83 * var_prob
    n_fit = int((rem * 3600 - 3 * T_FIX) / per83)
    say(f"  그 잔여로 돌릴 수 있는 문제 수 = **약 {n_fit}개** (채택률 83% 가정)")
    say()

    say("## 4. 그래서 N 을 줄이면 되나 — **검정력이 먼저 깨진다**")
    say()
    say("  수율 실측(발견셋 Skywork off40 k=8): 40문제 -> 채택 38 -> **라벨 30** (중간대역 8 제외)")
    say(f"  = 문제당 라벨 **{YIELD:.2f}개** · 그 셋의 spurious 비율 **{SPUR_RATE*100:.0f}%**")
    say()
    say("  %-10s %-10s %-12s %s" % ("문제 N", "라벨 기대", "spurious 기대", "사전지정 기준(>=5)"))
    say("  " + "-" * 60)
    for n in (n_fit, 38, 45, 60, 80):
        lab = n * YIELD
        sp = lab * SPUR_RATE
        say("  %-10s %-10s %-12s %s"
            % ("%d%s" % (n, " (잔여)" if n == n_fit else ""), "%.0f" % lab, "%.1f" % sp,
               "**판정 불가 위험**" if sp < MIN_SPUR else "통과"))
    say()
    say("  -> **쿼터가 허용하는 N 은 사전지정 최소 spurious 5건을 못 채운다.**")
    say("     N=60 이 '판정 가능 최소 규모' 였던 이유가 그것이다(검정력 0.94 · spurious 6).")
    say()

    say("## 5. 선택지 — 숫자만 적고 결정은 민주")
    say()
    say("  (a) **RunPod 재고 대기**: N=60 이 **2.4h · 약 $7** (잔액 $39). 재고만 생기면 가장 싸고 빠르다.")
    say("      오늘 4회 시도 전부 '용량 없음'($0.08 소모). 남은 미시도 둘: public IP 완화 · DC 지정.")
    say(f"  (b) **캐글 2주 분할**: 이번 주 약 {n_fit}문제 + 다음 주 나머지. 라벨이 **두 주에 걸쳐** 생기지만")
    say("      설정(모델·k·cap·섭동·규칙)은 같으므로 합쳐 쓸 수 있다. 대가는 **달력 1주 추가**.")
    say(f"  (c) **N 축소**: 쿼터 안에 들어가지만 spurious 기대가 {n_fit*YIELD*SPUR_RATE:.1f}건으로 사전지정 최소(5)를 못 넘는다")
    say("      -> '판정 불가' 로 끝날 위험이 커서 **권하지 않는다**.")
    say("  (d) **Vast.ai** H100/A100 — 아직 조회 안 했다. 지시 4번 항목이고 (a) 가 막히면 다음이다.")
    say()
    say("  **보고용 한 줄**: 캐글은 돌지만 쿼터가 N=60 을 못 산다(48 GPU-h vs 30). RunPod 재고가")
    say("  열리면 2.4h·$7 로 끝나고, 안 열리면 2주 분할이 유일하게 검정력을 지키는 길이다.")

    J.update(fixed_s=T_FIX, scr_per_problem=scr, var_per_item=var_item,
             var_per_problem=var_prob, rate=RATE, rows=rows,
             bench_hours=used, remaining_h=rem, n_fit_this_week=n_fit,
             yield_per_problem=YIELD, spur_rate=SPUR_RATE)
    (AUD / "bench_decide.json").write_text(json.dumps(J, ensure_ascii=False, indent=1), encoding="utf-8")
    (AUD / "bench_decide.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "bench_decide.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
