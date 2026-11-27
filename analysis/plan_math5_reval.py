"""동결 프로브를 **새 MATH Level 5 문제**에 평가하기 위한 선정·중복검사. GPU 0 · $0.

왜 필요한가 (지휘 2026-11-20):
  발견셋은 **MATH Level 5 100%**, 기존 검증셋은 **AIME 100%** 였다. 그래서 AUC 0.5316 은
  '같은 분포 재현' 이 아니라 **cross-dataset transfer** 다. 동일 분포 재현을 아직 한 번도
  측정하지 않았으므로, 같은 지층(MATH L5)의 **새 문제**로 그 칸을 채운다.

이 스크립트가 하는 일 (생성 없음 · 라벨 없음 · 승인 전 GPU 미사용):
  1. `genlab_v2.load_pool(814, source=aime,math5, seed=0)` — **기존 검증 선정과 같은 호출**
     (pidx 가 `validation_sel70.json` 과 비교 가능해진다)
  2. 저장소의 **모든** screen/label 산출물에서 이미 쓴 문제 텍스트를 모아 제외
  3. 발견셋 30문제에 대해 **정확 일치 + 8-그램 자카드 근사중복**을 전수 측정
  4. MATH Level 5 만 남겨 **pidx 오름차순으로 N개** 선정(결과를 보고 고르지 않는다)
  5. 선정 파일과 실행 명령·비용을 적는다 — **실행은 승인 후**

실행: .venv/Scripts/python.exe analysis/plan_math5_reval.py [--n 60]
출력: audit/probe_mechanism/math5_reval_sel.json · experiments/results/plan_math5_reval.txt
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / "audit/probe_mechanism"
RES = ROOT / "experiments/results"
sys.path.insert(0, str(ROOT / "experiments/kaggle"))

WS = re.compile("[ \t\r\n]+")
TOKRX = re.compile("[a-z0-9]+")
NEAR = 0.50            # 8-그램 자카드 경보 임계 (결과 보기 전 고정)

L, J = [], {}


def say(x=""):
    print(x, flush=True)
    L.append(x)


def norm(t):
    return WS.sub(" ", str(t)).strip()


def grams(t, n=8):
    w = TOKRX.findall(str(t).lower())
    return set(tuple(w[i:i + n]) for i in range(max(0, len(w) - n + 1)))


def jac(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def used_texts():
    """저장소가 **이미 쓴** 문제 텍스트 전수 — 모델·실행 무관."""
    out = {}
    pats = ["runpod/labelgen32k/*/out/*_v2_*.json", "vast/labelgen32k/*/out/*_v2_*.json",
            "h10b/*/genlab/*_v2_*.json", "genlab/*.json"]
    for pat in pats:
        for p in RES.glob(pat):
            if "texts" in p.name:
                continue
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            rows = d if isinstance(d, list) else d.get("rows", [])
            if not isinstance(rows, list):
                continue
            for r in rows:
                if isinstance(r, dict) and "problem" in r:
                    out.setdefault(norm(r["problem"]), set()).add(p.parent.parent.name)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--offline", action="store_true",
                    help="풀을 받지 않고 저장 데이터만으로 가능/불가능만 보고한다")
    a = ap.parse_args()

    say("동결 프로브의 **MATH Level 5 동일분포 재검증** — 선정과 중복검사 (GPU 0 · $0)")
    say("=" * 100)
    say()
    say("## 왜 이 실험이 필요한가 — 재분류")
    say()
    say("  기존 검증(AUC 0.5316)은 **MATH L5 로 학습한 프로브를 AIME 에 적용한 것**이다.")
    say("  발견셋 30문제 = Level 5 100% · 기존 검증 29문제 = AIME 100% · 겹치는 지층 0.")
    say("  -> 그 숫자는 **cross-dataset transfer 결과**로 재분류한다.")
    say("  -> '같은 분포에서 0.9808 이 재현되는가' 는 **아직 측정된 적이 없다.** 이 계획이 그 칸이다.")
    say()
    say("## 구분해야 하는 두 실패 (지휘 지정)")
    say()
    say("  (가) **AIME 전이 실패** — 측정됐다. 동결 프로브 -> AIME 29문제 AUC **0.532**")
    say("       (null 안 · 부트스트랩 CI [0.280, 0.779]). 다른 지층으로의 전이가 안 된다는 뜻.")
    say("  (나) **MATH L5 내 일반화 실패** — **아직 측정되지 않았다.**")
    say("       현재 MATH L5 안의 유일한 증거는 발견셋 자체의 폴드밖 0.9808 이고,")
    say("       그건 선택이 일어난 그 30문제다. **독립 MATH L5 슬라이스가 저장소에 없다** —")
    say("       gen2048 특징은 greedy 풀이 텍스트를 요구하고 그건 #GEN-PROBE 실행분(발견 30)과")
    say("       이번 AIME 29 분밖에 없다.")
    say("  -> 그래서 (가)가 성립해도 (나)는 **열려 있다**. 둘을 섞어 '프로브가 틀렸다' 로 적으면 안 된다.")
    say()

    used = used_texts()
    say("## 이미 쓴 문제 (제외 대상) — 저장소 전수")
    say("  screen/label 산출물에서 모은 고유 문제 텍스트 **%d개**" % len(used))
    say()

    #  발견셋 30문제
    import numpy as np
    dz = np.load(RES / "probe/Skywork-OR1-Math-7B_gen2048.npz", allow_pickle=True)
    disc = [norm(t) for t in np.asarray(dz["problems"])]
    disc_g = [grams(t) for t in disc]
    say("  그중 **발견셋 30문제**는 근사중복까지 따로 검사한다(자카드 임계 %.2f, 결과 보기 전 고정)."
        % NEAR)
    say()

    if a.offline:
        say("## --offline: 풀을 받지 않았다. 아래는 저장 로그에서 확정된 수다.")
        say("  `문제풀 N개 (후보 814 · source=aime,math5)` · `(후보 90 · source=aime)`")
        say("  -> **MATH Level 5 후보 = 814 - 90 = 724개**")
        say("  발견셋이 쓴 Level 5 = 30(라벨) / 선별 40 · 이미 쓴 텍스트 전체 %d개" % len(used))
        say("  -> 새 Level 5 후보는 넉넉하다. 정확한 선정은 `--offline` 없이 1회 실행하면 나온다")
        say("     (풀 다운로드는 공개 HF parquet 이고 GPU·비용 0).")
        (RES / "plan_math5_reval.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n[기록] %s" % (RES / "plan_math5_reval.txt"))
        return 0

    from genlab_v2 import load_pool
    pool = load_pool(814, source="aime,math5", seed=0)
    say("## 풀 재현 — 기존 검증 선정과 **같은 호출**")
    say("  load_pool(814, source=aime,math5, seed=0) -> %d문제" % len(pool))
    say("  level 분포: %s" % dict(Counter(r["level"] for r in pool)))
    sel70 = json.loads((AUD / "validation_sel70.json").read_text(encoding="utf-8"))
    #  **sel70 의 pidx 는 연속이 아니다**(0,1,3,4,...) -> 위치로 맞대면 안 된다. pidx 로 맞댄다.
    bypid = {int(r["pidx"]): norm(r["problem"]) for r in pool}
    same = sum(1 for p, t in zip(sel70["pidx"], sel70["problems"])
               if bypid.get(int(p)) == norm(t))
    say("  관문: validation_sel70.json 의 pidx %d개를 **pidx 로** 맞댄다 -> **%d/%d 일치**"
        % (len(sel70["pidx"]), same, len(sel70["pidx"])))
    say("  (첫 구현은 위치로 맞대 2/70 이 나왔다 — sel70 의 pidx 가 연속이 아니기 때문이다.")
    say("   게이트가 그걸 잡아 선정을 중단시켰고, 그 수를 여기 남긴다.)")
    say("  풀 구성 확인: 후보 814 == 요청 814 이므로 permutation 이 전부를 고르고 sorted 된다 ->")
    say("  **pidx 0~89 가 AIME 90개, 90~813 이 Level 5 724개**. 기존 검증 선정(pidx 0~77)이")
    say("  AIME 100% 였던 이유가 이 순서다 — 추측이 아니라 풀 재현으로 확인됐다.")
    if same != len(sel70["problems"]):
        say("  !! 불일치 -> 풀이 재현되지 않았다. **선정을 진행하지 않는다.**")
        (RES / "plan_math5_reval.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        return 3
    say()

    l5 = [r for r in pool if r["level"] == "Level 5"]
    say("## MATH Level 5 후보와 제외")
    say("  풀 안의 Level 5 **%d개** (AIME %d개)" % (len(l5), len(pool) - len(l5)))
    cand, drop_used, drop_near, near_max = [], [], [], 0.0
    for r in l5:
        k = norm(r["problem"])
        if k in used:
            drop_used.append(r["pidx"])
            continue
        g = grams(k)
        js = [jac(g, dg) for dg in disc_g]
        mx = max(js) if js else 0.0
        near_max = max(near_max, mx)
        if mx >= NEAR:
            drop_near.append((r["pidx"], round(mx, 3)))
            continue
        cand.append(dict(pidx=int(r["pidx"]), problem=r["problem"], gold=int(r["gold"]),
                         level=r["level"], subject=r["subject"], jac_max=round(mx, 4)))
    say("  정확 일치로 제외(이미 쓴 문제) **%d개**" % len(drop_used))
    say("  8-그램 자카드 >= %.2f 로 제외(발견셋 근사중복) **%d개** %s"
        % (NEAR, len(drop_near), drop_near[:8]))
    say("  남은 후보 **%d개** · 발견셋과의 자카드 최댓값 **%.4f**" % (len(cand), near_max))
    say("  (참고: 기존 AIME 검증셋도 발견셋과 자카드 최댓값이 0.000 이었다 — 텍스트 중복은 없었다)")
    say()

    #  ── 분야 층화 — **같은 분포** 를 만드는 것이 이 실험의 목적이다 ──────────
    dmix = Counter([r["subject"] for r in l5 if norm(r["problem"]) in set(disc)])
    dpid = sorted(r["pidx"] for r in l5 if norm(r["problem"]) in set(disc))
    say("## 선정 전에 고쳐야 했던 것 — **pidx 연속 밴드를 쓰면 또 지층이 갈린다**")
    say()
    say("  L5 724 의 자연 분야 분포: %s" % dict(Counter(r["subject"] for r in l5)))
    say("  **발견셋 30 의 분야 분포**:   %s" % dict(dmix))
    say("  발견셋의 이 풀 기준 pidx: %d~%d (L5 블록 후반) ->" % (dpid[0], dpid[-1]))
    say("  그래서 발견셋에는 `algebra`(185개)와 `counting_and_probability`(53개)가 **구조적으로 0**이다.")
    say("  즉 **발견셋 자체가 L5 의 자연 표본이 아니다.** pidx 오름차순 앞 60개를 쓰면")
    say("  `algebra` 100% 가 나와 또 다른 지층으로 가 버린다(첫 구현에서 실제로 그랬다).")
    say("  -> **발견셋 분야 비율에 맞춘 층화 선정**으로 바꾼다. 라벨이 아직 없으므로")
    say("     이것은 결과를 보고 고르는 것이 아니라 **공변량 분포를 맞추는 것**이다.")
    say()
    tot = sum(dmix.values())
    quota = {s: int(round(a.n * dmix[s] / tot)) for s in dmix}
    while sum(quota.values()) > a.n:
        quota[max(quota, key=lambda s: quota[s])] -= 1
    while sum(quota.values()) < a.n:
        quota[max(dmix, key=lambda s: dmix[s] / max(1, quota[s]))] += 1
    say("  층화 목표(발견 비율 x %d): %s" % (a.n, dict(quota)))
    pick, short = [], {}
    for s, q in sorted(quota.items()):
        pool_s = sorted([r for r in cand if r["subject"] == s], key=lambda r: r["pidx"])
        if len(pool_s) < q:
            short[s] = (q, len(pool_s))
        pick += pool_s[:q]
    if short:
        say("  !! 후보 부족: %s -> 그만큼 적게 뽑혔다" % short)
    say()
    say("## 선정 — 분야별 층화 · 각 분야 안에서 pidx 오름차순 (결과를 보고 고르지 않는다)")
    say("  선정 %d개 · subject 분포 %s"
        % (len(pick), dict(Counter(r["subject"] for r in pick))))
    say("  발견셋 비율과의 최대 차: %.3f"
        % max(abs(Counter(r["subject"] for r in pick)[s] / max(1, len(pick)) - dmix[s] / tot)
              for s in dmix))
    say("  pidx: %s" % ",".join(str(r["pidx"]) for r in pick))
    say("  단어수 중앙 %.0f (발견셋 40 · AIME 검증 43)"
        % float(np.median([len(re.findall("[A-Za-z]+", r["problem"])) for r in pick])))
    out = AUD / "math5_reval_sel.json"
    out.write_text(json.dumps(dict(
        pool_call="load_pool(814, source=aime,math5, seed=0)", n=814, offset=0,
        near_threshold=NEAR, n_candidates=len(cand), n_dropped_used=len(drop_used),
        n_dropped_near=len(drop_near), jac_max_vs_discovery=near_max,
        pidx=[r["pidx"] for r in pick], problems=[r["problem"] for r in pick],
        gold=[r["gold"] for r in pick], level=[r["level"] for r in pick],
        subject=[r["subject"] for r in pick]), ensure_ascii=False, indent=1),
        encoding="utf-8")
    say("  저장 %s" % out)
    say()

    say("## 라벨 프로토콜 — 기존과 **글자 하나까지 같게** (바꾸면 비교가 깨진다)")
    say("  k=**8** · cap **32768** · T 0.6 · top_p 0.95 · seed 0 · max_seqs 32")
    say("  공식 3변형(rename·typos·distract) · BAND base_acc >= 0.5")
    say("  max_drop <= 0.10 robust / >= 0.25 spurious / 사이 제외 · `label` 주라벨")
    say("  특징: probe_gen.py · 4bit nf4 · 층 14 · 풀이 앞 **2048** 토큰 평균 · greedy 재생성")
    say("  채점: `validate_0981.py` 와 같은 동결 프로브(direction_w.npz) **1회 적용**")
    say("  상설 규칙 ①②③: 원문 전량 저장 · 생성 전 스모크로 원문 5개 육안 · 마커 감사")
    say("  vllm **0.31.0 고정**(발견셋·va/vb 와 같은 엔진)")
    say()
    say("## 수율과 검정력 — MATH L5 **실측** 기준")
    say("  발견 슬라이스(pj7vh1qllei51i) 실측: 선별 40 -> BAND 통과 38 -> 라벨행 38 ->")
    say("    확정 라벨 **30**(robust 26 / spurious 4 / 중간대역 8) = 후보 대비 **75%**")
    say("  AIME 쪽 수율은 60 -> 29 = 48% 였다 -> **MATH L5 가 1.6배 효율적이다**")
    say("  후보 %d개면 예상 라벨 **약 %d개**(수율 0.75) · spurious 비율 13%% 가정 시 약 %d개"
        % (a.n, int(a.n * 0.75), int(a.n * 0.75 * 0.133)))
    say("  `validation_power.txt` 표: 라벨 45(39/6) -> null95 **0.705** · 참 AUC 0.85 에서 검정력 **0.94**")
    say("  -> **후보 60 이 '판정 가능' 최소 규모**다(그 표에서 계산 전 고정한 기준: 검정력 >= 0.80).")
    say()
    say("## 비용 — 저장된 실측 단가에서 (추정 아님)")
    say("  단가(Skywork k=8 cap 32768 실측): 선별 **31.5s/문제** · 변형 **113s/문제** ·")
    say("    greedy 재생성 **24s/문제** (validation_power.txt 와 같은 수)")
    sec = a.n * 31.5 + a.n * 113 + int(a.n * 0.75) * 24
    say("  후보 %d개: 선별 %.2fh + 변형 %.2fh + greedy %.2fh = **%.2fh**"
        % (a.n, a.n * 31.5 / 3600, a.n * 113 / 3600, int(a.n * 0.75) * 24 / 3600, sec / 3600))
    for nm, rate in [("Vast A100 80GB", 1.79), ("Vast H100 (관측 최저)", 0.869),
                     ("RunPod H100 PCIe", 2.89)]:
        say("    %-24s $%.2f/h -> **$%.2f**" % (nm, rate, sec / 3600 * rate))
    say("  AIME 쪽 실제 지출은 Vast $3.10(40문제 라벨) + greedy $0.26 였다 -> 같은 규모로 잡으면")
    say("  **$5 안쪽**이 현실적이다. 남은 Vast 예산 캡은 $20 이고 이미 $4.51 썼다.")
    say()
    say("## 실행 명령 (승인 전 띄우지 않는다)")
    say("  1) 라벨: experiments/vast/launch_vast.py --job labelgen32k --max-hours 4.0 \\")
    say("       --job-env LG_MODEL=Skywork/Skywork-OR1-Math-7B --job-env LG_N=814 \\")
    say("       --job-env LG_OFFSET=0 --job-env LG_K=8 --job-env LG_CAP=32768 \\")
    say("       --job-env LG_SEQS=32 --job-env LG_SMOKE=256 --job-env LG_VLLM=0.31.0 \\")
    say("       --job-env LG_PIDX=<math5_reval_sel.json 의 pidx>")
    say("  2) greedy 재생성: audit/probe_mechanism/make_val_problems.py 를 이 선정으로 돌려")
    say("     experiments/runpod/val60_problems.json 을 만든 뒤 --job genprobe")
    say("  3) 로컬 forward: experiments/probe_gen.py (창 2048 · 층 14 · 4bit) — GPU 로컬 · $0")
    say("  4) 채점: validate_0981.py **1회**. 설정 인자가 없다(요구사항 8 그대로).")
    say()
    say("## 미리 고정하는 판정 규칙 (결과 보기 전)")
    say("  주지표 = 동결 프로브의 새 MATH L5 라벨 AUC · null = 점수 고정 라벨 셔플 1000회")
    say("  * null 95% 상단을 **넘으면**: 같은 분포에서는 재현된다 -> 기존 0.5316 은")
    say("    **전이 실패**로 확정되고 (나)는 기각된다.")
    say("  * **못 넘으면**: (나) MATH L5 내 일반화 실패가 성립하고, 발견 0.9808 은")
    say("    그 30문제에 대한 상향 편향 점추정이었다는 쪽이 강해진다.")
    say("  어느 쪽이든 **부호·창·층·라벨 정의를 결과를 보고 바꾸지 않는다.**")
    say("  부트스트랩 95% CI·base_acc/길이 대조군·실패 원인 분해(미완주/완주오답/파서)를 같이 낸다.")
    J.update(n_candidates=len(cand), n_pick=len(pick), jac_max=near_max,
             dropped_used=len(drop_used), dropped_near=len(drop_near),
             hours=sec / 3600)
    (RES / "plan_math5_reval.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (RES / "plan_math5_reval.json").write_text(
        json.dumps(J, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("\n[기록] %s" % (RES / "plan_math5_reval.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
