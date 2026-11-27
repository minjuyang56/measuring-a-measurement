"""벤치 **전** 예측 — 캐글에서 N=60 이 몇 커널·몇 시간인가. CPU 전용 · $0.

이 숫자는 **비율 환산**이다(H100 실측 × T4 느림배수). 벤치가 끝나면 같은 공식에
**벤치 실측 단가**를 넣어 다시 내고, 두 값을 나란히 적어 **예측이 맞았는지 판정**한다.
그래서 벤치 전에 박아 둔다 — 나중에 맞춰 쓰면 측정이 아니다.

근거 (전부 커밋된 로그/기록에서 읽은 실측):
  * Skywork k=8 cap 32768 on H100 (pod pj7vh1qllei51i): 선별 1499s/40문제 · 변형 2964s/103건
  * 같은 모델 처리율: H100 **2121 tok/s**(그 로그) vs Kaggle T4x2 **149 tok/s**(cap 16384 실행)
    -> 느림배수 **14.2x**
  * 채택률 실측: 0.83 (cap16384 판별) · 0.65 (DS off80 k=8) · 0.67 (파일럿2)
  * 캐글 GPU 세션 상한 **9h** · 동시 세션 **2** · 주간 쿼터 약 **30 GPU-h**(API 미노출, 추정)
"""
from __future__ import annotations

import json
from pathlib import Path

AUD = Path(__file__).resolve().parent

H100_SCR_PER_PROB = 1499.0 / 40      # 37.5 s
H100_VAR_PER_ITEM = 2964.0 / 103     # 28.8 s
ITEMS_PER_ADOPTED = 103.0 / 38.0     # 2.71  (Skywork k=8: 라벨 30 + 중간대역 8 = 채택 38)
SLOWDOWN = 2121.0 / 149.0            # 14.24x
SESSION_S = 9 * 3600
FIXED_KAGGLE_S = 600.0               # pip install vllm + 가중치 + 엔진 로드 (벤치가 측정한다)
N_TARGET = 60


def main():
    L, J = [], {}

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("캐글 N=60 사전 예측 (벤치 전) — 비율 환산 · 벤치가 검증한다")
    say("=" * 96)
    say("느림배수 H100->T4x2 = 2121/149 = **%.2fx** (같은 모델·같은 k·같은 cap 실측 처리율 비)" % SLOWDOWN)
    say("고정비 가정 **%.0fs** (pip+가중치+엔진) — 이것만 가정이고 벤치가 실측으로 대체한다" % FIXED_KAGGLE_S)
    say()
    scr = H100_SCR_PER_PROB * SLOWDOWN
    var_item = H100_VAR_PER_ITEM * SLOWDOWN
    var_prob = var_item * ITEMS_PER_ADOPTED
    say("단가 환산:  선별 **%.0f s/문제**  ·  변형 **%.0f s/건** × %.2f건/채택문제 = **%.0f s/채택문제**"
        % (scr, var_item, ITEMS_PER_ADOPTED, var_prob))
    say()
    say("%-10s %-14s %-13s %-12s %-11s %s"
        % ("채택률", "문제당 총시간", "커널당 문제", "커널 수", "총 GPU-h", "벽시계(동시2)"))
    say("-" * 96)
    rows = []
    for ad in (0.65, 0.75, 0.83):
        per = scr + ad * var_prob
        per_kernel = int((SESSION_S - FIXED_KAGGLE_S) // per)
        import math
        nk = math.ceil(N_TARGET / max(1, per_kernel))
        gpu_h = (N_TARGET * per + nk * FIXED_KAGGLE_S) / 3600.0
        waves = math.ceil(nk / 2)
        wall = waves * (FIXED_KAGGLE_S + per_kernel * per) / 3600.0
        say("%-10s %-14s %-13s %-12s %-11s %s"
            % ("%.0f%%" % (ad * 100), "%.0f s" % per, "%d개" % per_kernel,
               "%d개" % nk, "%.1f h" % gpu_h, "%.1f h (%d파동)" % (wall, waves)))
        rows.append(dict(adopt=ad, per_problem_s=per, per_kernel=per_kernel,
                         kernels=nk, gpu_hours=gpu_h, wall_hours=wall))
    say()
    say("## 읽는 법")
    say()
    say("  * **주간 쿼터 30 GPU-h 가 실질 한계다** — 위 표의 총 GPU-h 가 24~28h 라 한 주에 한 번뿐이다.")
    say("    실패하면 다음 주까지 기다린다. RunPod 은 재고만 생기면 **2.4h · $7** 이다.")
    say("  * 벽시계는 동시 2세션 가정이고, 캐글 큐 대기는 **포함하지 않았다**(지금 벤치가 QUEUED 다).")
    say("  * 커널당 문제 수를 꽉 채우지 않는다 — 9h 상한에 걸리면 변형 단계가 날아간다.")
    say("    실제로는 **커널당 15문제 × 4커널** 로 쪼개 여유를 둔다(선별 산출물이 남아 재사용 가능).")
    say()
    say("## 벤치가 검증할 것 (이 예측의 어디가 틀릴 수 있나)")
    say()
    say("  1. **느림배수 14.2x** — Kaggle 149 tok/s 는 **cap 16384 · max_seqs 48** 실행에서 나온 값이다.")
    say("     이번 벤치는 **cap 32768 · max_seqs 6** 이라 동시성이 8배 낮다 -> 처리율이 더 떨어질 수 있다.")
    say("     그러면 위 표가 전부 낙관이다.")
    say("  2. **고정비 600s** — 캐글은 `pip install vllm` 을 매번 한다. 실측이 1,200s 면 커널당 문제가 줄어든다.")
    say("  3. **채택률** — 3문제로는 못 재지만(0/1/2/3 뿐) 분포는 본다.")

    J["rows"] = rows
    J["slowdown"] = SLOWDOWN
    J["fixed_assumed_s"] = FIXED_KAGGLE_S
    (AUD / "kaggle_project.json").write_text(json.dumps(J, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
    (AUD / "kaggle_project.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "kaggle_project.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def concurrency_note():
    """동시성 보정 — 149 tok/s 가 나온 조건과 이번 벤치 조건이 다르다."""
    import json
    import math
    L = []

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    KV_KB = 56.0                      # Skywork 토큰당 KV (CLAUDE.md 실측)
    POOL_GB = 12.2                    # T4x2 KV 풀 (CLAUDE.md #LG-32k 실측)
    say()
    say("=" * 96)
    say("## 동시성 보정 — **149 tok/s 가 나온 조건이 이번 벤치와 다르다**")
    say()
    say("  T4x2 KV 풀 **%.1f GB** · Skywork 토큰당 KV **%.0f KB** (둘 다 기록된 실측)" % (POOL_GB, KV_KB))
    for cap in (16384, 32768):
        per_seq = cap * KV_KB / 1024 / 1024
        seats = int(POOL_GB / per_seq)
        say("    cap %-6d -> 시퀀스당 KV %.2f GB -> 동시 **%d 시퀀스**" % (cap, per_seq, seats))
    s16 = int(POOL_GB / (16384 * KV_KB / 1024 / 1024))
    s32 = int(POOL_GB / (32768 * KV_KB / 1024 / 1024))
    say()
    say("  즉 **149 tok/s 는 동시 %d 시퀀스**에서 나온 값이고 이번은 **동시 %d** 다." % (s16, s32))
    say("  디코딩은 메모리 대역폭에 묶여 합산 처리율이 동시성에 거의 비례한다(CLAUDE.md probe2:")
    say("  ms ≈ 15 + 1.25·B 로 배치에 선형) -> 보정 처리율 ≈ 149 × %d/%d = **%.0f tok/s**"
        % (s32, s16, 149.0 * s32 / s16))
    adj = (s16 / s32)
    say()
    say("%-12s %-14s %-13s %-10s %-11s %s"
        % ("시나리오", "문제당", "커널당 문제", "커널 수", "총 GPU-h", "주간쿼터 30h 대비"))
    say("-" * 96)
    scr0 = (1499.0 / 40) * (2121.0 / 149.0)
    var0 = (2964.0 / 103) * (2121.0 / 149.0) * (103.0 / 38.0)
    for nm, mult in (("낙관(보정없음)", 1.0), ("**보정 %.1fx**" % adj, adj)):
        per = scr0 * mult + 0.83 * var0 * mult
        pk = int((9 * 3600 - 600) // per)
        nk = math.ceil(60 / max(1, pk))
        gh = (60 * per + nk * 600) / 3600.0
        say("%-12s %-14s %-13s %-10s %-11s %s"
            % (nm, "%.0f s" % per, "%d개" % pk, "%d개" % nk, "%.1f h" % gh,
               "%.0f%% %s" % (gh / 30 * 100, "들어감" if gh <= 30 else "**초과**")))
    say()
    say("## 그래서 지금 말할 수 있는 것")
    say()
    say("  * **cap 을 낮출 수 없다.** 독립 검증 요구사항 (2) 가 '발견셋과 같은 생성 cap' 이고")
    say("    발견셋(Skywork off40 k=8)은 cap 32768 이다. 16384 로 내리면 검증이 아니라 다른 실험이다.")
    say("  * 보정이 맞으면 **N=60 은 주간 쿼터(30 GPU-h)를 넘는다** -> 캐글로는 한 주에 못 끝낸다.")
    say("    그 경우 선택지는 (a) N 을 쿼터에 맞춰 줄인다 (b) 두 주에 걸쳐 쪼갠다")
    say("    (c) RunPod 재고를 기다린다(2.4h · $7) 뿐이다.")
    say("  * **이 보정이 맞는지가 벤치의 가장 중요한 산출물이다** — 3문제 선별 시간만 봐도 바로 갈린다")
    say("    (낙관 533 s/문제 vs 보정 %.0f s/문제)." % (scr0 * adj))
    p = Path(__file__).resolve().parent / "kaggle_project.txt"
    p.write_text(p.read_text(encoding="utf-8") + "\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    concurrency_note()
