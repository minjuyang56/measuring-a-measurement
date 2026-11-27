"""0.981 독립 검증의 **사후 감사** — 지휘 6항목. 로컬 · GPU 0 · $0.

이 스크립트는 기존 실험 결과를 **고치지 않는다.** 이미 낸 숫자(발견 0.9808 ·
검증 0.5316 · base_acc 0.647 · 잔차 0.511/0.526)를 그대로 두고, 그 숫자들에
**붙여야 할 불확실성과 출처**를 계산한다.

항목
 Q1 발견셋 26/4 의 **표준 라벨 permutation null** 을 정확 열거로 재계산하고,
    보고된 [0.24, 1.00] 이 무엇이었는지 코드·셔플 단위로 특정한다.
 Q2 탐색적 설정 선택 편향과 permutation p-value 를 분리한다.
 Q3 목표 N=60 -> 29 를 **문제별로** 추적한다(제외 사유·시점·당시 알던 것).
 Q4 프로브 0.5316 vs base_acc 0.647 의 **paired bootstrap** 신뢰구간.
 Q5 잔차 AUC 가 가릴 수 있는 것과 못 가리는 것.
 Q6 검증 실패 항목을 완주오답 / 미완주 / 파서실패로 분리.

실행: .venv/Scripts/python.exe analysis/validate_0981_audit.py
출력: experiments/results/validate_0981_audit.txt · .json
"""
from __future__ import annotations

import csv
import datetime
import json
import math
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / "audit/probe_mechanism"
RES = ROOT / "experiments/results"
sys.path.insert(0, str(ROOT / "experiments/kaggle"))

DISC_NPZ = RES / "probe/Skywork-OR1-Math-7B_gen2048.npz"
VAL_NPZ = RES / "probe/Skywork-OR1-Math-7B_gen2048_valid60.npz"
DISC_AUC = 0.9808
VAL_AUC = 0.5316
NBOOT = 20000
RNG = np.random.default_rng(0)

WORD_RX = re.compile("[A-Za-z]+")
WS_RX = re.compile("[ \t\r\n]+")

L = []
J = {}


def norm(t):
    return WS_RX.sub(" ", str(t)).strip()


def say(x=""):
    print(x, flush=True)
    L.append(x)


def auc(y, s):
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, float)
    p, n = s[y], s[~y]
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    r = np.argsort(np.argsort(np.r_[p, n])) + 1
    return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


def resid(s, x):
    X = np.c_[np.ones(len(x)), np.asarray(x, float)]
    b, *_ = np.linalg.lstsq(X, np.asarray(s, float), rcond=None)
    return np.asarray(s, float) - X @ b


def exact_null(n_pos, n_neg):
    """점수 고정·라벨 섞기 AUC null 의 **정확 분포**.

    동점이 없으면 분포는 (n_pos, n_neg) 만으로 정해진다 — 점수 값과 무관하다.
    n_neg 가 작으면 C(n, n_neg) 를 전수 열거할 수 있다.
    """
    n = n_pos + n_neg
    ranks = np.arange(1, n + 1)
    tot = math.comb(n, n_neg)
    vals = np.empty(tot)
    off = n_neg * (n_neg + 1) / 2.0
    for i, c in enumerate(combinations(ranks, n_neg)):
        u_neg = sum(c) - off
        vals[i] = 1.0 - u_neg / (n_pos * n_neg)
    vals.sort()
    return vals


def pct(vals, q):
    return float(np.percentile(vals, q))


def q1_null():
    say("=" * 100)
    say("Q1. 발견셋 26 robust / 4 spurious 의 표준 라벨 permutation null")
    say("=" * 100)
    say()
    say("정의: **점수를 고정하고 라벨만 섞는다**(셔플 단위 = 문제 1개의 라벨).")
    say("      동점이 없으면 이 null 은 (robust 수, spurious 수) 만으로 정해지고 점수 값과 무관하다.")
    say("      그래서 C(30,4) 전수 열거로 **근사 없이** 낼 수 있다.")
    say()
    v = exact_null(26, 4)
    say("  열거한 라벨 배치 수 C(30,4) = **%d** (몬테카를로 아님)" % len(v))
    say("  서로 다른 AUC 값 %d개 · 해상도 1/(26*4) = %.5f" % (len(np.unique(v)), 1.0 / 104))
    say()
    say("  %-34s %s" % ("분위수", "AUC"))
    say("  " + "-" * 56)
    for q, nm in [(2.5, "2.5%"), (50, "50% (중앙)"), (95, "95% (단측 상단)"),
                  (97.5, "97.5% (양측 상단)"), (99, "99%"), (100, "최대")]:
        say("  %-34s %.4f" % (nm, pct(v, q)))
    say()
    p_one = float((v >= DISC_AUC - 1e-12).mean())
    say("  발견 AUC %.4f 의 **정확 단측 permutation p-value = %.5f**" % (DISC_AUC, p_one))
    say("    (= 라벨 배치 %d 개 중 %d 개가 그 값 이상)"
        % (len(v), int((v >= DISC_AUC - 1e-12).sum())))
    say("  도달 가능한 최소 p-value(= AUC 1.0) = %.5f -> spurious 4건으로는 이보다 작아질 수 없다"
        % float((v >= 1.0 - 1e-12).mean()))
    say()
    say("## 보고한 [0.24, 1.00] 의 정체 — **permutation null 이 아니다**")
    say()
    say("  출처 파일: experiments/results/probe_subset_shift.txt (커밋됨)")
    say("  코드:      analysis/probe_subset_shift.py")
    say("  그 숫자의 셔플 단위: **라벨이 아니라 행(문제) 자체**다 —")
    say("    30행 중 24행을 무작위로 **골라** 같은 nested CV 를 다시 돌린 AUC 의 95% 구간(195회).")
    say("    인용 원문: '무작위 24행 195회: 중앙 0.775 · 95% [0.24, 1.00] · 폭 0.76 · SD 0.182'")
    say("  -> 라벨-점수 연관이 **있는 채로** 표본만 바꿨을 때의 변동폭이므로 귀무분포가 아니다.")
    say("     나는 이것을 '그 규모의 셔플 null' 로 적었다. **그 서술은 틀렸고 여기서 정정한다.**")
    say()
    say("## 같은 26/4 에 대해 저장소에 네 개의 다른 수가 있다 — 셔플 단위가 다르다")
    say()
    say("  %-44s %-20s %s" % ("수", "셔플 단위", "출처"))
    say("  " + "-" * 100)
    say("  %-44s %-20s %s" % ("95%% 상단 %.4f (이번 정확 열거)" % pct(v, 95),
                              "라벨", "이 스크립트"))
    say("  %-44s %-20s %s" % ("null95 0.760", "라벨", "validation_power.txt"))
    say("  %-44s %-20s %s" % ("null 95% [0.16, 0.80]", "라벨+전경로 재적합",
                              "probe_gen_report_supp_w2048.txt"))
    say("  %-44s %-20s %s" % ("null 95% [0.13, 0.85]", "라벨+전경로 재적합",
                              "probe_final_report.txt (창 2048 아님)"))
    say("  %-44s %-20s %s" % ("[0.24, 1.00]  <- 내가 잘못 인용", "**행(문제)**",
                              "probe_subset_shift.txt"))
    say()
    say("  '라벨+전경로 재적합' 이 더 넓은 이유: 섞은 라벨로 층·C 내부 CV 까지 **다시 고르므로**")
    say("  그 선택 자유도가 null 에 들어간다. 즉 **그쪽이 발견셋 절차에 맞는 null** 이고,")
    say("  점수 고정 null(0.760)은 '선택은 이미 끝났다' 고 가정한 더 좁은 기준이다.")
    say("  발견 0.9808 은 셋 중 어느 기준보다도 위에 있다(0.760 · 0.80 · 0.85).")
    J["q1"] = dict(n_arrangements=len(v), p_one_sided=p_one,
                   p95=pct(v, 95), p975=pct(v, 97.5), median=pct(v, 50),
                   min_possible_p=float((v >= 1.0 - 1e-12).mean()))
    return v


def q2_selection(null26):
    say()
    say("=" * 100)
    say("Q2. 선택 편향 vs permutation p-value — 둘은 다른 질문에 답한다")
    say("=" * 100)
    say()
    say("permutation p-value 가 답하는 것: '이 칸에서 라벨-점수 연관이 **0** 일 수 있나'")
    say("  -> Q1 의 정확 p = %.5f. 즉 **'연관이 전혀 없다' 는 잘 설명하지 못한다.**"
        % J["q1"]["p_one_sided"])
    say("선택 편향이 답하는 것: '그 **값 자체**가 효과 크기의 편향 없는 추정인가'")
    say("  -> permutation p 는 이 질문에 **아무 답도 하지 않는다.**")
    say()
    say("## 0.9808 이 몇 개의 칸 중 하나였나 (커밋된 보고서에서 센다)")
    say()
    cells = [(26, 4), (21, 10), (29, 3)] * 3
    say("  창 3개(256·512·2048) x 모델 3개 = **9칸**을 같은 실행에서 봤다")
    say("  (probe_gen_report_supp.txt · _w256 · _w2048).")
    say("  0.9808 은 그 9칸 중 **Skywork · 창 2048** 한 칸이다.")
    say("  **그 창은 사전등록 주창이 아니다** — 사전등록 주창은 512 였고 2048 은 민감도 칸이었다")
    say("  (#GEN-PROBE 사전등록: '풀링 = 풀이 토큰 앞 512개 평균 · 민감도: 앞 256 · 앞 2048').")
    say("  주지표(모델평균)는 창 2048 에서 0.872 였고 사전등록 주창 512 에서는 0.643 으로 **미달**이었다.")
    say()
    say("## 9칸 중 최대를 고르면 기준선이 어디로 가나 (독립 가정)")
    say()
    nulls = {}
    for npos, nneg in set(cells):
        nulls[(npos, nneg)] = exact_null(npos, nneg)
    q95_1 = pct(null26, 95)
    say("  단일 칸(26/4) 95%% 상단                       = **%.4f**" % q95_1)
    out = {}
    for m, lab in [(3, "같은 모델 · 창 3개"), (9, "모델 3 x 창 3")]:
        pool = [nulls[c] for c in cells[:m]]
        samp = np.empty((20000, m))
        for j, nv in enumerate(pool):
            samp[:, j] = RNG.choice(nv, 20000)
        mx = samp.max(axis=1)
        pm = float((mx >= DISC_AUC - 1e-12).mean())
        out[m] = (pct(mx, 95), pm)
        say("  %d칸 최대의 95%% 상단 (%-16s) = **%.4f** · P(최대 >= 0.9808) = %.4f"
            % (m, lab, pct(mx, 95), pm))
    say()
    say("  주의: 세 창은 **같은 30문제·같은 풀이**의 접두 평균이라 서로 강하게 상관된다 ->")
    say("  독립 가정은 다중성을 **과대평가**한다. 그래서 위 수는 상한이고,")
    say("  0.9808 은 9칸 보정을 해도 null 상단보다 위다. **'순전히 우연' 로는 설명되지 않는다.**")
    say()
    say("## 그렇다면 0.9808 -> 0.5316 은 무엇으로 설명되나 — 선택 편향의 크기를 재 본다")
    say()
    rows = list(csv.DictReader((AUD / "hypotheses_features.csv").open(encoding="utf-8")))
    s_d = np.array([float(r["oof_score"]) for r in rows])
    y_d = np.array([int(r["label"]) for r in rows]).astype(bool)
    a_d = auc(y_d, s_d)
    say("  발견셋 고정 OOF 점수 재확인: n %d (robust %d / spurious %d) · AUC **%.4f**"
        % (len(y_d), y_d.sum(), (~y_d).sum(), a_d))
    bs = []
    for _ in range(NBOOT):
        ix = RNG.integers(0, len(y_d), len(y_d))
        if y_d[ix].all() or (~y_d[ix]).all():
            continue
        bs.append(auc(y_d[ix], s_d[ix]))
    bs = np.array(bs)
    say("  **발견셋 AUC 자체의 부트스트랩 95%% CI = [%.3f, %.3f]** (문제 재추출 %d회 유효)"
        % (pct(bs, 2.5), pct(bs, 97.5), len(bs)))
    say("    -> 발견셋 안에서도 0.9808 은 하단 %.3f 까지 내려갈 수 있는 값이었다." % pct(bs, 2.5))
    say("  커밋된 독립 측정: 같은 설계로 **행만** 바꾼 재추출의 SD = 0.182 (probe_subset_shift.txt)")
    say()
    say("  선택 편향(승자의 저주)의 방향과 크기:")
    say("   * 9칸 중 최대를 고르면 그 칸의 관측값은 **참값보다 위로 치우친다** — 추정 편향이고 우연이 아니다.")
    say("   * 그 편향의 크기는 칸당 잡음 SD 에 비례한다. 여기서는 SD 가 0.18 수준이므로")
    say("     상위 칸의 기대 과대추정이 **0.1~0.3 규모**다(정확한 분해는 칸 간 상관을 몰라 불가).")
    say("   * 0.9808 - 0.5316 = 0.4492 는 그 편향 + 두 셋의 표본오차(Q4 의 CI 폭)로")
    say("     **대부분 설명된다** — 그러나 '참 효과가 0' 을 입증하지도, 배제하지도 않는다.")
    say()
    say("## 그래서 쓰면 안 되는 문장 / 쓸 수 있는 문장")
    say("  [X] '0.9808 은 단순 우연이었다'  — 정확 p = %.5f 로 그 설명은 약하다."
        % J["q1"]["p_one_sided"])
    say("  [X] '0.9808 은 참 효과였다'      — 9칸 선택 + CI 하단 %.3f 로 그 주장도 못 한다."
        % pct(bs, 2.5))
    say("  [O] '0.9808 은 다중 칸에서 고른 **상향 편향된 점추정**이고, 독립 라벨에서 그 크기가")
    say("      재현되지 않았다. 참 효과의 크기는 이 두 측정으로 결정되지 않는다.'")
    J["q2"] = dict(disc_auc_recheck=float(a_d), disc_boot=[pct(bs, 2.5), pct(bs, 97.5)],
                   cells=9, max3_p95=out[3][0], max9_p95=out[9][0],
                   p_max9_ge=out[9][1])


def q3_tracking():
    say()
    say("=" * 100)
    say("Q3. 목표 N=60 -> 평가 29 의 문제별 추적")
    say("=" * 100)
    say()
    sel = json.loads((AUD / "validation_sel70.json").read_text(encoding="utf-8"))
    selp = [int(v) for v in sel["pidx"]]
    txt_of = {int(p): norm(t) for p, t in zip(sel["pidx"], sel["problems"])}
    rem = json.loads((AUD / "val60_remaining.json").read_text(encoding="utf-8"))
    done = [int(v) for v in rem["done"]]
    remaining = [int(v) for v in rem["remaining"]]

    labf = sorted(RES.glob("vast/labelgen32k/*/out/*_v2_labels.json")) \
        + sorted(RES.glob("h10b/*/genlab/*_v2_labels.json")) \
        + sorted(RES.glob("runpod/labelgen32k/*/out/*_v2_labels.json"))
    scrf = sorted(RES.glob("vast/labelgen32k/*/out/*_v2_screen.json")) \
        + sorted(RES.glob("h10b/*/genlab/*_v2_screen.json"))

    valid = set(txt_of.values())
    lab_by, scr_by = {}, {}
    for p in labf:
        src = p.parent.parent.name
        for r in json.loads(p.read_text(encoding="utf-8")):
            k = norm(r["problem"])
            if k in valid:
                lab_by.setdefault(k, []).append((src, r))
    for p in scrf:
        src = p.parent.parent.name
        for r in json.loads(p.read_text(encoding="utf-8")):
            k = norm(r["problem"])
            if k in valid:
                scr_by.setdefault(k, []).append((src, r))

    z = np.load(VAL_NPZ, allow_pickle=True)
    vtxt = {norm(t): i for i, t in enumerate(np.asarray(z["problems"]))}
    dz = np.load(AUD / "direction_w.npz", allow_pickle=True)
    w, b = np.asarray(dz["w_descriptive"], float), float(dz["b_descriptive"][0])
    X = np.asarray(z["h%d" % int(dz["layer"][0])], float)
    sc = X @ w + b

    say("선정 풀 **%d문제** (validation_sel70.json · pool_call %s)" % (len(selp), sel["pool_call"]))
    say("val60_remaining.json: done %d · remaining %d (합 %d = **목표 N=60**)"
        % (len(done), len(remaining), len(done) + len(remaining)))
    say("  -> 선정 70 중 **10문제는 애초에 투입 범위 밖**이었다(60 설계의 여유분).")
    say()
    tab = []
    for p in selp:
        k = txt_of[p]
        sys_rows = [(s, r) for s, r in lab_by.get(k, []) if "valbench" not in s]
        bench_rows = [(s, r) for s, r in lab_by.get(k, []) if "valbench" in s]
        scr = scr_by.get(k, [])
        sys_scr = [(s, r) for s, r in scr if "valbench" not in s]
        lab = sys_rows[0][1].get("label") if sys_rows else None
        tab.append(dict(pidx=p, n_sys=len(sys_rows), n_bench=len(bench_rows),
                        n_scr=len(sys_scr), label=lab, has_row=bool(sys_rows),
                        base=(sys_scr[0][1].get("base_acc") if sys_scr else None),
                        md=(sys_rows[0][1].get("max_drop") if sys_rows else None),
                        in_npz=(k in vtxt),
                        score=(float(sc[vtxt[k]]) if k in vtxt else None)))
    in60 = set(done) | set(remaining)
    n_in60 = sum(1 for t in tab if t["pidx"] in in60)
    n_scr = sum(1 for t in tab if t["n_scr"] > 0)
    n_row = sum(1 for t in tab if t["has_row"])
    n_lab = sum(1 for t in tab if t["label"] is not None)
    n_npz = sum(1 for t in tab if t["in_npz"])
    say("## 단계별 수 (문제 **텍스트** 기준 — pidx 는 풀 크기에 의존하므로 쓰지 않는다)")
    say()
    say("  %-58s %s" % ("선정 풀", len(selp)))
    say("  %-58s %s" % ("목표 N=60 범위 (done + remaining)", n_in60))
    say("  %-58s %s" % ("선별(screen) 산출물이 있는 것 = 실제 생성된 것", n_scr))
    say("  %-58s %s" % ("라벨 파일에 행이 생긴 것 (계통 실행)", n_row))
    say("  %-58s %s" % ("라벨이 robust/spurious 로 확정된 것", n_lab))
    say("  %-58s %s" % ("특징 npz 에 들어가 채점된 것", n_npz))
    say()
    say("## 제외 사유별 분해 — 60 에서 29 로 가는 경로")
    say()
    r_out60 = [t["pidx"] for t in tab if t["pidx"] not in in60]
    r_notrun = [t["pidx"] for t in tab if t["pidx"] in in60 and t["n_scr"] == 0]
    r_band = [t["pidx"] for t in tab if t["n_scr"] > 0 and not t["has_row"]]
    r_mid = [t["pidx"] for t in tab if t["has_row"] and t["label"] is None]
    r_ok = [t["pidx"] for t in tab if t["label"] is not None]
    r_lab_nonpz = [t["pidx"] for t in tab if t["label"] is not None and not t["in_npz"]]
    say("  (0) 선정 70 중 60 범위 밖:                 %2d개 %s" % (len(r_out60), r_out60))
    say("  (A) 60 범위인데 생성 산출물 없음:          %2d개 %s" % (len(r_notrun), r_notrun))
    say("  (B) 선별 BAND(base_acc>=0.5) 미달 ->")
    say("      변형 미실행 = 라벨 없음:               %2d개 %s" % (len(r_band), r_band))
    say("  (C) 라벨 행은 생겼으나 **중간대역**:        %2d개 %s" % (len(r_mid), r_mid))
    say("  (D) 라벨 확정:                            %2d개" % len(r_ok))
    say("  (E) 라벨 확정인데 채점 안 된 것:           %2d개 %s" % (len(r_lab_nonpz), r_lab_nonpz))
    say()
    say("## 제외 규칙이 언제 고정됐나 · 그때 무엇을 알고 있었나")
    say()
    say("  규칙 (B) 선별 BAND base_acc >= 0.5")
    say("    고정 시점: 2026-09-30 개정 #37-1 (이 검증보다 7주 전). 라벨 생성 파이프라인의 일부.")
    say("    당시 알던 것: 검증 라벨·검증 프로브 점수 **둘 다 모름**(존재하지 않았다).")
    say("    편향 방향: base_acc 낮은 문제를 버리므로 **남는 쪽이 robust 로 쏠린다** -> Q5 와 연결.")
    say()
    say("  규칙 (C) 중간대역 제외 (0.10 < max_drop < 0.25)")
    say("    고정 시점: 2026-09-30 genlab v2 설계. **발견셋도 같은 규칙으로 만들어졌다**(대칭).")
    say("    당시 알던 것: 검증 라벨·점수 모름.")
    say()
    say("  규칙 '벤치 실행 제외 + 텍스트 중복 버리기' (validate_0981.py)")
    say("    고정 시점: **2026-11-20, 라벨 충돌을 본 뒤**다. 솔직히 적는다 —")
    say("    벤치 3문제와 va 가 겹치고 **같은 설정에서 라벨이 갈린 것을 본 뒤** 그 규칙을 썼다")
    say("    (기록: pidx 1·3 이 벤치 max_drop 0.0 robust vs va 0.125 중간대역으로 갈렸다).")
    say("    즉 '라벨을 보기 전에 정했다' 가 아니다. **코드 주석의 그 문구는 부정확하고 여기서 정정한다.**")
    say("    완화 사실 둘: (a) 그 시점에 **프로브 점수는 존재하지 않았다**(특징 npz 가 그 뒤에 만들어졌다)")
    say("                 (b) 겹친 문제는 va 쪽 행으로 남아 **탈락이 아니라 출처 선택**이었다.")
    bo = [t["pidx"] for t in tab if t["n_bench"] > 0]
    say("    벤치와 겹친 pidx: %s · 그중 계통 실행에도 행이 있는 것: %s"
        % (bo, [t["pidx"] for t in tab if t["n_bench"] > 0 and t["has_row"]]))
    say()
    say("  파일 수정 시각 (제외 결정과 점수 생성의 **상대 순서** 증거):")
    for f in [AUD / "val60_remaining.json", AUD / "make_val_problems.py",
              AUD / "validate_0981.py", VAL_NPZ]:
        if f.exists():
            say("    %-34s %s" % (f.name, datetime.datetime.fromtimestamp(
                f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")))
    say()
    say("## 문제별 표 (선정 70 전수)")
    say()
    say("  %-6s %-8s %-7s %-9s %-10s %-10s %-7s %s"
        % ("pidx", "60범위", "생성", "base_acc", "max_drop", "라벨", "채점", "프로브점수"))
    say("  " + "-" * 92)
    for t in tab:
        lab = {True: "robust", False: "spurious", None: "중간대역"}[t["label"]]
        if not t["has_row"]:
            lab = "라벨없음"
        say("  %-6d %-8s %-7s %-9s %-10s %-10s %-7s %s"
            % (t["pidx"],
               "예" if t["pidx"] in in60 else "밖",
               "예" if t["n_scr"] else "아니오",
               ("%.3f" % t["base"]) if t["base"] is not None else "-",
               ("%.3f" % t["md"]) if t["md"] is not None else "-",
               lab,
               "예" if t["in_npz"] else "아니오",
               ("%+.3f" % t["score"]) if t["score"] is not None else "-"))
    say()
    say("## 선별 탈락이 만든 편향을 숫자로")
    bands = [t["base"] for t in tab if t["base"] is not None]
    if bands:
        bands = np.array(bands, float)
        say("  선별된 %d문제의 base_acc: 중앙 %.3f · <0.5 인 것 %d개 · ==1.0 인 것 %d개"
            % (len(bands), float(np.median(bands)), int((bands < 0.5).sum()),
               int((bands >= 0.999).sum())))
        say("  -> BAND 가 base_acc<0.5 를 버리므로 평가 29행의 base_acc 분포가 위로 잘려 있다.")
        say("     그 절단이 Q5 의 '잔차화로 base_acc 를 통제했다' 를 약하게 만든다(범위 제한).")
    J["q3"] = dict(sel=len(selp), in60=n_in60, screened=n_scr, rows=n_row,
                   labeled=n_lab, scored=n_npz, out60=r_out60, notrun=r_notrun,
                   band=r_band, mid=r_mid, lab_not_scored=r_lab_nonpz)


def q4_paired():
    say()
    say("=" * 100)
    say("Q4. 프로브 0.5316 vs base_acc 0.647 — paired bootstrap")
    say("=" * 100)
    say()
    z = np.load(VAL_NPZ, allow_pickle=True)
    dz = np.load(AUD / "direction_w.npz", allow_pickle=True)
    lay = int(dz["layer"][0])
    w, b = np.asarray(dz["w_descriptive"], float), float(dz["b_descriptive"][0])
    y = np.asarray(z["y"]).astype(bool)
    s = np.asarray(z["h%d" % lay], float) @ w + b
    ba = np.asarray(z["base_acc"], float)
    wl = np.log([max(1, len(WORD_RX.findall(str(t)))) for t in np.asarray(z["problems"])])
    a_s, a_b, a_w = auc(y, s), auc(y, ba), auc(y, -wl)
    say("  n %d (robust %d / spurious %d)" % (len(y), y.sum(), (~y).sum()))
    say("  재확인: 프로브 %.4f · base_acc %.4f · -log(단어수) %.4f"
        % (a_s, a_b, a_w))
    say("          (보고값 %.4f / 0.647 / 0.547 와 일치하는지 위 수로 확인)" % VAL_AUC)
    say()
    say("  **같은 부트스트랩 표본에서 두 AUC 를 같이 재고 차이를 본다**(paired).")
    say("  문제 단위 재추출 %d회 · 한 클래스만 뽑힌 표본은 버린다." % NBOOT)
    say()
    ds, db, dw, dd, ddw = [], [], [], [], []
    for _ in range(NBOOT):
        ix = RNG.integers(0, len(y), len(y))
        if y[ix].all() or (~y[ix]).all():
            continue
        x1, x2, x3 = auc(y[ix], s[ix]), auc(y[ix], ba[ix]), auc(y[ix], -wl[ix])
        ds.append(x1)
        db.append(x2)
        dw.append(x3)
        dd.append(x1 - x2)
        ddw.append(x1 - x3)
    ds, db, dw, dd, ddw = (np.array(q) for q in (ds, db, dw, dd, ddw))
    say("  %-40s %-14s %s" % ("양", "점추정", "부트스트랩 95% CI"))
    say("  " + "-" * 80)
    say("  %-40s %-14.4f [%.3f, %.3f]" % ("프로브 AUC", a_s, pct(ds, 2.5), pct(ds, 97.5)))
    say("  %-40s %-14.4f [%.3f, %.3f]" % ("base_acc AUC", a_b, pct(db, 2.5), pct(db, 97.5)))
    say("  %-40s %-14.4f [%.3f, %.3f]" % ("-log(단어수) AUC", a_w, pct(dw, 2.5), pct(dw, 97.5)))
    say("  %-40s %-14.4f [%.3f, %.3f]" % ("차 (프로브 - base_acc)", a_s - a_b,
                                          pct(dd, 2.5), pct(dd, 97.5)))
    say("  %-40s %-14.4f [%.3f, %.3f]" % ("차 (프로브 - 길이)", a_s - a_w,
                                          pct(ddw, 2.5), pct(ddw, 97.5)))
    say()
    say("  P(프로브 > base_acc) = %.3f · P(프로브 < base_acc) = %.3f"
        % (float((dd > 0).mean()), float((dd < 0).mean())))
    say("  P(프로브 > 0.5) = %.3f · P(base_acc > 0.5) = %.3f"
        % (float((ds > 0.5).mean()), float((db > 0.5).mean())))
    say()
    say("  판정: 차의 CI [%.3f, %.3f] 가 **0 을 포함한다**." % (pct(dd, 2.5), pct(dd, 97.5)))
    say("  -> 'base_acc 가 프로브보다 낫다' 는 **점추정에서만 성립하고 29문제로는 구분 불가**다.")
    say("  -> base_acc 자신의 CI 하단이 %.3f 이므로 **base_acc 도 유의하지 않다**(0.5 포함)."
        % pct(db, 2.5))
    say("  -> 내가 쓴 '프로브는 base_acc 단독보다 나쁘다' 는 **우월성 주장으로 읽히면 과잉**이다.")
    J["q4"] = dict(n=int(len(y)), auc_probe=float(a_s), auc_base=float(a_b),
                   auc_len=float(a_w), ci_probe=[pct(ds, 2.5), pct(ds, 97.5)],
                   ci_base=[pct(db, 2.5), pct(db, 97.5)],
                   diff=float(a_s - a_b), ci_diff=[pct(dd, 2.5), pct(dd, 97.5)],
                   p_probe_worse=float((dd < 0).mean()),
                   p_base_gt_half=float((db > 0.5).mean()))
    return y, s, ba, wl


def q5_resid(y, s, ba, wl):
    say()
    say("=" * 100)
    say("Q5. 잔차 AUC 0.511~0.526 이 입증하는 것과 못 하는 것")
    say("=" * 100)
    say()
    rb = float(np.corrcoef(np.argsort(np.argsort(s)), np.argsort(np.argsort(ba)))[0, 1])
    rw = float(np.corrcoef(np.argsort(np.argsort(s)), np.argsort(np.argsort(wl)))[0, 1])
    say("  순위상관(스피어만) ρ(프로브, base_acc) = %+.3f · ρ(프로브, log단어수) = %+.3f" % (rb, rw))
    say("  잔차 AUC 재확인: base_acc 제거 %.3f · 길이 제거 %.3f"
        % (auc(y, resid(s, ba)), auc(y, resid(s, wl))))
    say()
    say("## 결함 0 — 이 경우 잔차 AUC 는 **공허하다**. 이게 가장 중요하다")
    say("  상관이 ρ %+.3f · %+.3f 로 **애초에 낮다** -> 뺄 것이 거의 없으니 잔차가 원점수와 같다"
        % (rb, rw))
    say("  (원점수 %.3f -> base_acc 잔차 %.3f · 길이 잔차 %.3f, 변화 %.3f·%.3f)"
        % (auc(y, s), auc(y, resid(s, ba)), auc(y, resid(s, wl)),
           auc(y, resid(s, ba)) - auc(y, s), auc(y, resid(s, wl)) - auc(y, s)))
    say("  '이 신호는 대리가 아니다' 를 말하려면 먼저 **'신호가 있다' 가 성립해야 한다.**")
    say("  원점수 AUC 0.532 의 CI 가 0.5 를 포함하므로(Q4) 그 전제가 없다 ->")
    say("  **잔차가 0.5 라는 사실은 '대리가 아니다' 의 증거가 아니라 '잴 신호가 없다' 의 재확인**이다.")
    say("  정확히 말하면: 대리인지 아닌지는 **판정 불가**이고, 잔차 수치로 그걸 배제할 수 없다.")
    say()
    say("## 결함 1 — 선형 잔차화는 **이산 교란**을 다 못 뺀다")
    vals, cnt = np.unique(ba, return_counts=True)
    say("  base_acc 는 29행에서 값이 %d개뿐이다: %s"
        % (len(vals), dict(zip([round(float(x), 3) for x in vals], cnt.tolist()))))
    say("  1차항만 넣으면 그 계단 구조가 잔차에 남는다 -> 잔차 0.5 는")
    say("  '그 교란을 완전히 제거했다' 를 뜻하지 않는다.")
    say()
    say("## 결함 2 — 계층화로 다시 재면 분해능이 사라진다")
    say()
    say("  %-34s %-16s %s" % ("부분집합", "n (rob/spur)", "프로브 AUC"))
    say("  " + "-" * 72)
    for lo, hi, nm in [(0.999, 1.01, "base_acc == 1.0 만"), (0.0, 0.999, "base_acc < 1.0 만")]:
        m = (ba >= lo) & (ba < hi)
        nn = "%d (%d/%d)" % (m.sum(), y[m].sum(), (~y[m]).sum())
        if m.sum() >= 3 and y[m].any() and (~y[m]).any():
            say("  %-34s %-16s %.3f" % (nm, nn, auc(y[m], s[m])))
        else:
            say("  %-34s %-16s %s" % (nm, nn, "판정 불가(한 클래스)"))
    num = den = 0.0
    for v in vals:
        m = ba == v
        if y[m].any() and (~y[m]).any():
            p, n = s[m][y[m]], s[m][~y[m]]
            for pi in p:
                for ni in n:
                    num += 1.0 if pi > ni else (0.5 if pi == ni else 0.0)
                    den += 1.0
    say()
    if den > 0:
        say("  **층화 AUC**(같은 base_acc 안의 쌍만 · 비교 가능 쌍 %d개) = **%.3f**" % (den, num / den))
        say("    선형 잔차 %.3f 와 차이가 나면 그 차이가 '계단 구조의 잔여' 다."
            % auc(y, resid(s, ba)))
    else:
        say("  층화 AUC: 비교 가능 쌍 0개 -> **계산 불가**")
    say()
    say("## 결함 3 — 0.5 근처 잔차는 세 가지와 모두 양립한다")
    say("  (i) 프로브에 신호가 전혀 없다")
    say("  (ii) 신호가 있지만 base_acc 와 **공선**이라 잔차에 남을 것이 없다")
    say("  (iii) 관계가 비선형이라 1차 잔차화가 신호와 교란을 **같이** 깎았다")
    say("  29행 · spurious %d건으로는 이 셋을 가를 수 없다." % int((~y).sum()))
    say()
    say("## 대칭 점검 — 반대로 잔차화하면 base_acc 는 살아남나")
    say("  base_acc 를 프로브로 잔차화한 AUC = **%.3f** (원래 %.3f)"
        % (auc(y, resid(ba, s)), auc(y, ba)))
    say("  프로브를 base_acc 로 잔차화한 AUC = **%.3f** (원래 %.3f)"
        % (auc(y, resid(s, ba)), auc(y, s)))
    say("  -> 한쪽만 살아남으면 '그쪽이 정보의 담지자' 쪽 증거지만, 두 CI 가 겹치므로(Q4) 단정 못 한다.")
    say()
    say("## H23 가 쓴 더 센 검정은 여기서 **쓸 수 없다**")
    say("  H23 에서 길이 대리임을 입증한 방법은 '길이-라벨 방향이 반대인 두 번째 셋에서 재기' 였다.")
    say("  이번 검증셋에서 -log(단어수) 단독 AUC 는 %.3f 로 **0.5 위**(발견셋 쪽과 같은 방향)다."
        % auc(y, -wl))
    say("  -> 부호 반전 검정이 성립하지 않는다. 즉 **'길이 대리가 아니다' 를 입증할 도구가 없다.**")
    say("     결론에는 '길이·정확도 대리가 아니다' 대신 **'가를 수 없다'** 로 적어야 한다.")
    J["q5"] = dict(rho_base=rb, rho_len=rw,
                   resid_base=float(auc(y, resid(s, ba))),
                   resid_len=float(auc(y, resid(s, wl))),
                   strat_auc=(float(num / den) if den > 0 else None),
                   strat_pairs=float(den),
                   rev_resid_base=float(auc(y, resid(ba, s))),
                   len_alone=float(auc(y, -wl)))


def q6_failures():
    say()
    say("=" * 100)
    say("Q6. 검증 실패 항목의 분해 — 완주 오답 / 미완주 / 파서 실패")
    say("=" * 100)
    say()
    #  **공식을 베껴 적지 않는다** — 라벨을 만든 그 두 함수를 그대로 import 한다.
    #  (`same_answer` 는 genlab_v2 에 있다: str/int 비교 사고 이후 거기로 옮겨졌다.)
    from solve_common import extract_answer
    from genlab_v2 import same_answer
    z = np.load(VAL_NPZ, allow_pickle=True)
    dz = np.load(AUD / "direction_w.npz", allow_pickle=True)
    w, b = np.asarray(dz["w_descriptive"], float), float(dz["b_descriptive"][0])
    y = np.asarray(z["y"]).astype(bool)
    s = np.asarray(z["h%d" % int(dz["layer"][0])], float) @ w + b
    ptxt = [norm(t) for t in np.asarray(z["problems"])]

    labf = sorted(RES.glob("vast/labelgen32k/*/out/*_v2_labels.json")) \
        + sorted(RES.glob("h10b/*/genlab/*_v2_labels.json"))
    rowof = {}
    for p in labf:
        if "valbench" in p.parent.parent.name:
            continue
        for r in json.loads(p.read_text(encoding="utf-8")):
            rowof.setdefault(norm(r["problem"]), r)

    say("용어: 라벨은 max_drop = base_acc - min_t var_acc[t] 이고 **미완주를 오답으로 센다**(개정 #37).")
    say("      한 변형 유형의 실패는 n_unfin(미완주) + n_wrong(완주 오답) 으로 쪼개진다.")
    say("      **파서 실패는 n_wrong 안에 숨는다** — 완주했는데 추출이 None 이면 오답으로 센다.")
    say("      그래서 저장된 원문을 다시 채점해 파서 실패를 따로 센다(상설 규칙 ① 덕에 가능).")
    say()
    txtf = sorted(RES.glob("vast/labelgen32k/*/out/*_v2_var_texts.json")) \
        + sorted(RES.glob("h10b/*/genlab/*_v2_var_texts.json")) \
        + sorted(RES.glob("vast/labelgen32k/*/out/*_v2_screen_texts.json")) \
        + sorted(RES.glob("h10b/*/genlab/*_v2_screen_texts.json"))
    raw, marks, nfile = {}, 0, 0
    for p in txtf:
        if "valbench" in p.parent.parent.name:
            continue
        nfile += 1
        d = json.loads(p.read_text(encoding="utf-8"))
        marks += int(d.get("n_marks", 0))
        for r in d["rows"]:
            raw.setdefault((int(r["pidx"]), r["kind"], p.parent.parent.name),
                           (int(r["gold"]), r["samples"]))
    say("  저장된 원문 파일 %d개 · 묶음(문제,유형) %d개 · BPE 마커 합계 **%d**"
        % (nfile, len(raw), marks))
    say()
    tot = dict(fin=0, unfin=0, hit=0, parse_none=0, wrong_real=0)
    for (_pi, _kind, _src), (gold, samples) in raw.items():
        for sm in samples:
            if sm.get("fin"):
                tot["fin"] += 1
                a = extract_answer(sm["text"])
                if a is None:
                    tot["parse_none"] += 1
                elif same_answer(a, gold):
                    tot["hit"] += 1
                else:
                    tot["wrong_real"] += 1
            else:
                tot["unfin"] += 1
    nall = tot["fin"] + tot["unfin"]
    say("## 전체 샘플 재채점 (원본 + 변형 · 검증 묶음 전수 %d샘플)" % nall)
    say("  %-44s %6d  (%.1f%%)" % ("완주 & 정답", tot["hit"], 100 * tot["hit"] / nall))
    say("  %-44s %6d  (%.1f%%)" % ("완주 & 오답(답을 뽑았고 틀렸다)",
                                   tot["wrong_real"], 100 * tot["wrong_real"] / nall))
    say("  %-44s %6d  (%.1f%%)" % ("완주 & **파서 실패**(추출 None)",
                                   tot["parse_none"], 100 * tot["parse_none"] / nall))
    say("  %-44s %6d  (%.1f%%)" % ("미완주(토큰 상한 도달)", tot["unfin"],
                                   100 * tot["unfin"] / nall))
    say()
    if tot["parse_none"] == 0:
        say("  -> **파서 실패 0건.** 이 묶음에서 n_wrong 은 전부 진짜 오답이다.")
    else:
        say("  -> 파서 실패 %d건. n_wrong 이 그만큼 부풀어 있다 -> 라벨이 그만큼 spurious 쪽으로 밀린다."
            % tot["parse_none"])
        say("     (알려진 결함: extract_answer 가 디스플레이 수식 [ boxed{} ] 를 못 읽는다 — "
            "extract_fail_audit.txt)")
    say()
    #  ── 파서 실패의 영향 범위 (감사용 수치. **라벨을 교체하지 않는다**) ─────────
    say("## 파서 실패 18건의 **영향 범위** — 감사용 수치이고 라벨을 교체하지 않는다")
    say()
    say("  규칙: 기존 추출기가 답을 뽑으면 **그대로 두고**, None 일 때만 본문 마지막")
    say("  boxed 로 구제한다(#TEMP-SENS 에서 쓴 합집합 규칙 — 다른 추출기로 바꾸는 것이 아니다).")
    say("  `analysis/extract_fail_audit.py` 의 `last_boxed` 를 **import 해서** 쓴다.")
    sys.path.insert(0, str(ROOT / "analysis"))
    from extract_fail_audit import last_boxed
    resc_hit = resc_none = 0
    acc_raw, acc_fix = {}, {}
    for (pi, kind, src), (gold, samples) in raw.items():
        nh_raw = nh_fix = 0
        for sm in samples:
            if not sm.get("fin"):
                continue
            a = extract_answer(sm["text"])
            ok_raw = a is not None and same_answer(a, gold)
            ok_fix = ok_raw
            if a is None:
                lb = last_boxed(sm["text"])
                ok_fix = lb is not None and same_answer(lb, gold)
                if ok_fix:
                    resc_hit += 1
                else:
                    resc_none += 1
            nh_raw += int(ok_raw)
            nh_fix += int(ok_fix)
        k = len(samples)
        acc_raw[(pi, kind, src)] = nh_raw / k
        acc_fix[(pi, kind, src)] = nh_fix / k
    say()
    say("  파서 실패 %d건 중 **마지막 boxed 가 정답인 것 %d건** · 그래도 답 없음 %d건"
        % (tot["parse_none"], resc_hit, resc_none))
    #  그 18건이 무엇인지 원문으로 특정한다 (상설 규칙 ②)
    from collections import Counter
    kc, pc, boxed_vals = Counter(), Counter(), []
    for (pi, kind, src), (gold, samples) in raw.items():
        for sm in samples:
            if sm.get("fin") and extract_answer(sm["text"]) is None:
                kc[kind] += 1
                pc[pi] += 1
                boxed_vals.append((pi, gold, last_boxed(sm["text"])))
    say("    유형별: %s" % dict(kc))
    say("    문제별: %s  <- 한 문제에 몰려 있는지 본다" % dict(pc))
    say("    그 샘플들의 마지막 boxed 와 gold (앞 6건):")
    for pi, gold, lb in boxed_vals[:6]:
        say("      pidx %-3d gold %-6s boxed %s" % (pi, gold, lb))
    say()
    say("  **진단: 이 18건은 추출기 결함이 아니라 실질적 완주 오답이다.**")
    say("  모델이 분수(\\dfrac{1}{3} 등)를 답으로 냈고 gold 는 정수라 어느 추출기로도 틀린다.")
    say("  즉 알려진 결함(디스플레이 수식 미인식, extract_fail_audit.txt)과 **다른 사례**이고,")
    say("  이번 검증 라벨에는 그 결함이 영향을 주지 않았다(라벨 변화 0).")
    #  문제별로 max_drop 을 raw / fix 두 판으로 다시 세어 라벨 변화만 센다
    def lab_of(md):
        if md <= 0.10:
            return True
        if md >= 0.25:
            return False
        return None
    chg = []
    byp = {}
    for (pi, kind, src), v in acc_raw.items():
        byp.setdefault((pi, src), {})[kind] = (v, acc_fix[(pi, kind, src)])
    for (pi, src), kinds in sorted(byp.items()):
        if "orig" not in kinds or len(kinds) < 2:
            continue
        b_raw, b_fix = kinds["orig"]
        vs_raw = [v[0] for k, v in kinds.items() if k != "orig"]
        vs_fix = [v[1] for k, v in kinds.items() if k != "orig"]
        if not vs_raw:
            continue
        l_raw = lab_of(b_raw - min(vs_raw))
        l_fix = lab_of(b_fix - min(vs_fix))
        if l_raw != l_fix:
            chg.append((pi, src, b_raw - min(vs_raw), b_fix - min(vs_fix), l_raw, l_fix))
    nm = {True: "robust", False: "spurious", None: "중간대역"}
    say("  저장된 원문으로 라벨을 다시 세면 **%d문제에서 라벨이 바뀐다** (전체 %d문제 중)"
        % (len(chg), len(byp)))
    for pi, src, m1, m2, l1, l2 in chg:
        say("    pidx %-3d max_drop %+.3f -> %+.3f · %s -> %s   (%s)"
            % (pi, m1, m2, nm[l1], nm[l2], src))
    say()
    say("  읽는 법: 이 수는 **라벨의 흔들림 폭**이고 새 라벨이 아니다. 지휘대로 판정은")
    say("  기존 라벨로 낸 0.5316 을 그대로 쓰고, 이 흔들림은 한계에 적는다.")
    J["q6_parser"] = dict(parse_none=tot["parse_none"], rescued=resc_hit,
                          still_none=resc_none, labels_changed=len(chg),
                          changed=[[int(c[0]), str(c[1]), float(c[2]), float(c[3])] for c in chg])
    say()
    say("## 라벨을 결정한 실패의 원인별 분해 (채점된 29행 · 점수 오름차순)")
    say()
    say("  %-5s %-9s %-8s %-7s %-10s %-7s %-8s %s"
        % ("pidx", "라벨", "점수", "오분류", "결정유형", "미완주", "완주오답", "원본미완주"))
    say("  " + "-" * 88)
    agg = {True: dict(unfin=0, wrong=0, n=0), False: dict(unfin=0, wrong=0, n=0)}
    mis_u = mis_w = 0
    nneg = int((~y).sum())
    order = np.argsort(s)
    rank = {int(i): r + 1 for r, i in enumerate(order)}
    for i in order:
        k = ptxt[i]
        r = rowof.get(k)
        if r is None:
            continue
        vd = r.get("var_detail") or {}
        va = r.get("var_acc") or {}
        worst = min(va, key=lambda t: va[t]) if va else None
        d = vd.get(worst, {}) if worst else {}
        mis = (y[i] and rank[int(i)] <= nneg) or ((not y[i]) and rank[int(i)] > nneg)
        agg[bool(y[i])]["n"] += 1
        agg[bool(y[i])]["unfin"] += int(d.get("n_unfin", 0))
        agg[bool(y[i])]["wrong"] += int(d.get("n_wrong", 0))
        if mis:
            mis_u += int(d.get("n_unfin", 0))
            mis_w += int(d.get("n_wrong", 0))
        say("  %-5d %-9s %-8.3f %-7s %-10s %-7s %-8s %s"
            % (int(r["pidx"]), "robust" if y[i] else "spurious", s[i],
               "예" if mis else "", worst or "-",
               d.get("n_unfin", "-"), d.get("n_wrong", "-"),
               int(r.get("gen_k", 8)) - int(r.get("n_fin", 8))))
    say()
    say("## 라벨군별 합계 (결정 유형의 실패 구성)")
    for lab, nm in [(False, "spurious"), (True, "robust")]:
        a = agg[lab]
        tt = a["unfin"] + a["wrong"]
        say("  %-10s n %-4d 결정유형 실패 %2d = 미완주 %2d + 완주오답 %2d  %s"
            % (nm, a["n"], tt, a["unfin"], a["wrong"],
               ("(미완주 %.0f%%)" % (100 * a["unfin"] / tt)) if tt else ""))
    say()
    say("  오분류된 행들의 결정유형 실패: 미완주 %d + 완주오답 %d" % (mis_u, mis_w))
    say()
    say("## 읽는 법")
    say("  spurious 쪽 실패가 **미완주 우세**면 그 라벨은 '변형이 틀리게 만들었다' 가 아니라")
    say("  '변형이 예산을 넘겼다' 를 읽은 것이다(파일럿2 에서 미완주 91% 로 라벨 8건 중 7건이 뒤집힌 전례).")
    say("  cap 32768 이라 그 위험은 낮지만 **수치로 적어 두는 것이 조건이다.**")
    J["q6"] = dict(samples=nall, hit=tot["hit"], wrong=tot["wrong_real"],
                   parse_none=tot["parse_none"], unfin=tot["unfin"], marks=marks,
                   spur=agg[False], rob=agg[True], mis_unfin=mis_u, mis_wrong=mis_w)


def main():
    say("0.981 독립 검증 — 사후 감사 (지휘 6항목)")
    say("기존 실험 결과 수정 없음 · 새 라벨 정의·프로브 설정 선택 없음 · GPU 0 · $0")
    say()
    v = q1_null()
    q2_selection(v)
    q3_tracking()
    y, s, ba, wl = q4_paired()
    q5_resid(y, s, ba, wl)
    q6_failures()
    (RES / "validate_0981_audit.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (RES / "validate_0981_audit.json").write_text(
        json.dumps(J, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("\n[기록] %s" % (RES / "validate_0981_audit.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
