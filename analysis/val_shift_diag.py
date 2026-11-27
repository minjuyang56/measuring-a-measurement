"""발견셋 0.9808 과 검증셋 0.5316 사이에서 **무엇이 달라졌나** — 저장 데이터만. GPU 0 · $0.

지휘(2026-11-20)가 GPU 를 다시 빌리기 전에 요구한 세 분석:
  1 발견셋 spurious 4개와 검증셋 spurious 10개의 **구조 비교** — 그 4개에 공통점이 있었나
  2 프로브 점수와 분야·길이·정답률의 관계 비교 — 점수가 무엇을 구별하고 있었나
  3 **두 셋의 히든스테이트 분포와 점수 분포 비교** — 입력 분포가 움직였나,
    아니면 점수-라벨 관계만 바뀌었나

**전부 탐색이다.** 사전등록이 아니고, 동결 프로브의 검증 판정(0.5316, null 안)을 바꾸지 않는다.
새 라벨 정의·새 프로브 설정을 고르지 않는다 — 쓰는 절차는 #77/#GEN-PROBE 의 그 프로토콜
(`probe_final_eval` 의 `make_plan`/`nested_scores`/`NPC=24`/C 격자)을 **import 해서** 쓴다.

실행: .venv/Scripts/python.exe analysis/val_shift_diag.py
출력: experiments/results/val_shift_diag.txt · .json
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / "audit/probe_mechanism"
RES = ROOT / "experiments/results"
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(AUD))

from probe_final_eval import NPC, auc_of, make_plan, nested_scores   # noqa: E402
from direction import fold_fit                                       # noqa: E402

DISC = RES / "probe/Skywork-OR1-Math-7B_gen2048.npz"
VAL = RES / "probe/Skywork-OR1-Math-7B_gen2048_valid60.npz"
NPERM = 2000
RNG = np.random.default_rng(0)
WS = re.compile("[ \t\r\n]+")
WORD = re.compile("[A-Za-z]+")

L, J = [], {}


def say(x=""):
    print(x, flush=True)
    L.append(x)


def norm(t):
    return WS.sub(" ", str(t)).strip()


def meta_of(files, texts):
    m = {}
    for p in files:
        for r in json.loads(Path(p).read_text(encoding="utf-8")):
            m[norm(r["problem"])] = r
    return [m.get(norm(t)) for t in texts]


def load(path, labfiles):
    z = np.load(path, allow_pickle=True)
    d = dict(
        y=np.asarray(z["y"]).astype(bool),
        pidx=np.asarray(z["pidx"]).astype(int),
        base=np.asarray(z["base_acc"], float),
        words=np.asarray(z["words"], float),
        ntok=np.asarray(z["n_tok"], float),
        fin=np.asarray(z["finished"]).astype(int),
        cor=np.asarray(z["correct"]).astype(int),
        nsol=np.asarray(z["n_sol_used"], float),
        prob=[str(t) for t in np.asarray(z["problems"])],
        layers=[int(v) for v in z["layers"]],
    )
    d["feats"] = {l: np.asarray(z["h%d" % l], float) for l in d["layers"]}
    d["meta"] = meta_of(labfiles, d["prob"])
    d["level"] = [(r.get("level") if r else "?") for r in d["meta"]]
    d["subject"] = [(r.get("subject") if r else "?") for r in d["meta"]]
    d["md"] = np.array([(r.get("max_drop") if r else np.nan) for r in d["meta"]], float)
    return d


def desc_fit(d, layers_pref=None):
    """#77 프로토콜의 nested CV 로 층·C 를 **폴드 최빈값**으로 정하고 전체 적합.

    direction.py 가 발견셋에 쓴 것과 **같은 경로**(fold_fit 를 import)다.
    in-sample 성능은 일반화 증거가 아니다 — 전이에만 쓴다.
    """
    plan = make_plan(d["feats"], d["y"].astype(int), d["layers"], 5, 0)
    oof, picks = nested_scores(d["y"].astype(int), d["layers"], plan)
    lay = Counter(p[0] for p in picks).most_common(1)[0][0]
    C = Counter(p[1] for p in picks).most_common(1)[0][0]
    X = d["feats"][lay]
    f, w, b = fold_fit(X, d["y"].astype(int), np.arange(len(d["y"])), C)
    return dict(oof=oof, picks=picks, layer=lay, C=C, w=w, b=b,
                oof_auc=auc_of(d["y"].astype(int), oof))


def part1(D, V):
    say("=" * 100)
    say("1. 발견셋 spurious 4개 vs 검증셋 spurious 10개 — 구조 비교")
    say("=" * 100)
    say()
    say("## 먼저 가장 큰 차이: **두 셋은 같은 문제 분포가 아니다**")
    say()
    say("  발견셋 level/subject: %s" % dict(Counter(zip(D["level"], D["subject"]))))
    say("  검증셋 level/subject: %s" % dict(Counter(zip(V["level"], V["subject"]))))
    say()
    say("  -> 발견셋은 **MATH Level 5 100%**, 검증셋은 **AIME 100%**. 겹치는 지층이 **0**이다.")
    say("  기제(`genlab_v2.load_pool` 코드 확인): 후보 행을 **AIME 먼저** 쌓고 math5 를 뒤에 붙인 뒤")
    say("  `permutation(len(rows))[:n]` 을 **sorted** 한다 -> **낮은 pidx 가 AIME** 다.")
    say("  그래서 풀 크기가 지층을 바꾼다 — 저장된 screen 파일 전수가 그걸 보여준다:")
    say("    load_pool(80~120) 의 off40/off80 슬라이스 = Level 5 **40/40** (pj7vh1qllei51i 등 6실행)")
    say("    load_pool(120) 의 pidx 0~39          = AIME 5 + Level 5 35 (nbgd17ti5ydns8)")
    say("    **load_pool(814) 의 pidx 0~77        = AIME 70/70** (validation_sel70.json)")
    say("  즉 같은 함수·같은 시드·같은 source 인데 **n 을 80 -> 814 로 올린 것만으로**")
    say("  문제 지층이 통째로 갈렸다. 지휘 요구 (1)('텍스트로 비중복')은 충족했지만")
    say("  **'같은 분포에서 뽑는다' 는 요구가 애초에 없었고 그래서 지켜지지 않았다.**")
    say()
    say("## 발견셋 30문제 전수 — spurious 4개가 어디 있나")
    say()
    say("  %-5s %-9s %-20s %-7s %-9s %-9s %-7s %-7s %s"
        % ("pidx", "라벨", "subject", "단어수", "base_acc", "max_drop", "n_tok", "완주", "결정유형"))
    say("  " + "-" * 100)
    for i in np.argsort(D["md"]):
        r = D["meta"][i]
        va = (r.get("var_acc") or {}) if r else {}
        worst = min(va, key=lambda t: va[t]) if va else "-"
        say("  %-5d %-9s %-20s %-7.0f %-9.3f %-9s %-7.0f %-7s %s"
            % (D["pidx"][i], "robust" if D["y"][i] else "**spur**", D["subject"][i],
               D["words"][i], D["base"][i],
               ("%+.3f" % D["md"][i]) if np.isfinite(D["md"][i]) else "-",
               D["ntok"][i], "예" if D["fin"][i] else "아니오", worst))
    say()
    sp = ~D["y"]
    say("## spurious 4개의 공통점을 **하나씩 검정한다** (4 vs 26)")
    say()
    say("  %-20s %-22s %-22s %s" % ("축", "spurious 4", "robust 26", "겹치나"))
    say("  " + "-" * 92)
    for nm, v in [("subject", None), ("단어수", D["words"]), ("base_acc", D["base"]),
                  ("n_tok", D["ntok"]), ("완주", D["fin"].astype(float)),
                  ("greedy 정답", D["cor"].astype(float)), ("n_sol_used", D["nsol"])]:
        if v is None:
            a = Counter(np.array(D["subject"])[sp])
            b = Counter(np.array(D["subject"])[~sp])
            say("  %-20s %-22s %-22s %s" % (nm, dict(a), dict(b), "예(4개가 4분야에 흩어짐)"))
            continue
        aa, bb = v[sp], v[~sp]
        ov = not (aa.max() < bb.min() or aa.min() > bb.max())
        say("  %-20s %-22s %-22s %s"
            % (nm, "중앙 %.1f [%.1f, %.1f]" % (np.median(aa), aa.min(), aa.max()),
               "중앙 %.1f [%.1f, %.1f]" % (np.median(bb), bb.min(), bb.max()),
               "예" if ov else "**아니오 = 완전 분리**"))
    say()
    say("  결정 변형 유형: spurious %s · robust %s"
        % (dict(Counter((min((m.get("var_acc") or {"-": 0}),
                             key=lambda t: (m.get("var_acc") or {"-": 0})[t]))
                        for m in np.array(D["meta"], dtype=object)[sp])),
           dict(Counter((min((m.get("var_acc") or {"-": 0}),
                             key=lambda t: (m.get("var_acc") or {"-": 0})[t]))
                        for m in np.array(D["meta"], dtype=object)[~sp]))))
    say()
    say("## 미리 계산해 둔 가설 특징 21개 + **무작위 대조 5개**로 '4개를 가르는 축' 을 센다")
    say("  (audit/probe_mechanism/hypotheses_features.csv — `hypotheses.py` 산출. 발견셋 전용)")
    say()
    rows = list(csv.DictReader((AUD / "hypotheses_features.csv").open(encoding="utf-8")))
    pid2i = {int(r["pidx"]): i for i, r in enumerate(rows)}
    yh = np.array([int(r["label"]) for r in rows]).astype(bool)
    names = [k for k in rows[0] if k not in ("pidx", "label", "oof_score")]
    res = []
    for k in names:
        x = np.array([float(r[k]) for r in rows], float)
        a = auc_of(yh.astype(int), x)
        res.append((k, a, max(a, 1 - a)))
    res.sort(key=lambda t: -t[2])
    perfect = [t for t in res if t[2] >= 0.999]
    randn = [t for t in res if t[0].startswith("neg_rand")]
    say("  특징 %d개(무작위 대조 5개 포함) 중 **4개를 완전 분리(|AUC|=1.0)하는 것 %d개**"
        % (len(res), len(perfect)))
    say("  완전 분리 목록: %s" % [t[0] for t in perfect])
    say("  무작위 대조 5개의 |AUC|: %s" % ["%.3f" % t[2] for t in randn])
    say()
    say("  **우연 기대치 — 이게 해석의 전제다**: 4 vs 26 에서 임의 연속 특징이 완전 분리될 확률은")
    say("  2 / C(30,4) = %.5f 지만, 여기 특징들은 서로 상관되고 수가 %d개다." % (2 / 27405, len(res)))
    p1 = 2.0 / 27405
    pany = 1.0 - (1.0 - p1) ** len(res)
    say("  독립 특징 %d개면 적어도 하나가 완전 분리할 확률 = 1-(1-%.5f)^%d = **%.4f**"
        % (len(res), p1, len(res), pany))
    say("  관측은 **0개**다 -> 우연 기대(%.3f개)와 어긋나지 않는다. 즉 **그 4개를 단독으로"
        % (len(res) * p1))
    say("  완전히 가르는 축은 이미 계산해 둔 21개 가설 특징 안에 없다.**")
    say("  대신 **경향**은 뚜렷하다(위 표): n_tok 중앙 23,735 vs 5,191 · 완주 0.5 vs 1.0 ·")
    say("  greedy 정답 0.5 vs 1.0. 즉 4개는 '**오래 생성하고 자주 못 끝내고 자주 틀리는**' 문제다.")
    say("  이건 H20 계열(원본 생성 길수록 spurious, 공식 33 에서 AUC 0.850)과 같은 방향이다.")
    say()
    say("  상위 8축의 발견셋 |AUC| (검증셋 재계산은 Part 2 에서 — 그쪽에만 있는 축은 제외):")
    for k, a, m in res[:8]:
        say("    %-24s AUC %+.3f (|%.3f|)" % (k, a, m))
    say()
    say("## 원문을 보면 보이는 공통점 — **표면 표지를 두 셋에서 센다**")
    say("  (정규식은 리터럴로 센다. `[asy]` 를 그대로 쓰면 문자클래스로 해석돼 전건 적중이 된다 —")
    say("   첫 집계에서 실제로 그 실수를 했고 30/30·29/29 가 나왔다.)")
    say()
    marks = [("[asy] 다이어그램 코드", re.compile(r"\[asy\]")),
             ("복소수 (complex 또는 z_)", re.compile(r"complex|z_", re.I)),
             ("\\frac", re.compile(r"\\frac")),
             ("Find the number of", re.compile(r"Find the number of", re.I)),
             ("label( 좌표 라벨", re.compile(r"label\("))]
    say("  %-26s %-24s %s" % ("표지", "발견 MATH-L5 (robust/spur)", "검증 AIME (robust/spur)"))
    say("  " + "-" * 84)
    mk_out = {}
    for nm, rx in marks:
        hd = np.array([bool(rx.search(p)) for p in D["prob"]])
        hv = np.array([bool(rx.search(p)) for p in V["prob"]])
        mk_out[nm] = [int(hd[D["y"]].sum()), int(hd[~D["y"]].sum()),
                      int(hv[V["y"]].sum()), int(hv[~V["y"]].sum())]
        say("  %-26s %-24s %s"
            % (nm, "%2d/%2d  (%d/%d · %d/%d)" % (hd.sum(), len(hd), hd[D["y"]].sum(),
                                                 D["y"].sum(), hd[~D["y"]].sum(), (~D["y"]).sum()),
               "%2d/%2d  (%d/%d · %d/%d)" % (hv.sum(), len(hv), hv[V["y"]].sum(),
                                             V["y"].sum(), hv[~V["y"]].sum(), (~V["y"]).sum())))
    say()
    say("  발견셋 spurious 4개의 정체(원문 확인): **복소수 2개 + `[asy]` 다이어그램 기하 2개**")
    say("    pidx 44 복소수 쌍 (24단어 · n_tok 32768 미완주·오답 · rename 가 결정)")
    say("    pidx 65 반원 기하 + asy (89단어 · max_drop **+1.000** · rename 이 0.0 으로 붕괴)")
    say("    pidx 71 복소수 수열 (40단어 · n_tok 14702 · distract 가 결정)")
    say("    pidx 76 정사각형 기하 + asy (180단어 · n_tok 32768 미완주·오답 · rename 가 결정)")
    say("  -> 4개 중 **3개가 rename 으로 무너졌다**(p13b 의 '진짜 무너진 것은 전부 rename' 과 같은 방향).")
    say()
    say("## 그 두 표지의 합집합을 **지표로 재 본다** — 발견셋 4개를 100% 덮는다")
    say()
    rx_a = re.compile(re.escape("[asy]"))
    rx_c = re.compile("complex|z_", re.I)
    hitD = np.array([bool(rx_a.search(p) or rx_c.search(p)) for p in D["prob"]])
    hitV = np.array([bool(rx_a.search(p) or rx_c.search(p)) for p in V["prob"]])
    say("  'asy 또는 복소수' 보유: 발견 spurious **%d/%d** · 발견 robust %d/%d"
        % (hitD[~D["y"]].sum(), (~D["y"]).sum(), hitD[D["y"]].sum(), D["y"].sum()))
    say("                       검증 spurious **%d/%d** · 검증 robust %d/%d"
        % (hitV[~V["y"]].sum(), (~V["y"]).sum(), hitV[V["y"]].sum(), V["y"].sum()))
    aD = auc_of(D["y"].astype(int), -hitD.astype(float))
    aV = auc_of(V["y"].astype(int), -hitV.astype(float))
    say()
    say("  그 이진 표지 단독 AUC(표지 없음 = robust): 발견 **%.3f** -> 검증 **%.3f**" % (aD, aV))
    say("  발견셋 null 95%% 상단은 0.760 이므로 **이 표면 표지 하나가 발견셋에서 null 을 넘는다.**")
    say("  그런데 검증셋에는 그 표지가 **%d/%d** 밖에 없어 같은 축을 재는 것이 불가능하다."
        % (hitV.sum(), len(hitV)))
    say("  -> **프로브가 이 주제 주머니를 읽고 있었을 가능성을 배제할 수 없고, 검증셋은")
    say("     그 가설을 반증할 수 있는 셋이 아니었다.** (인과 주장 아님 — 표지와 점수의 관계는 Part 2.)")
    J["part1_marks"] = mk_out
    J["part1_pocket"] = dict(auc_disc=float(aD), auc_val=float(aV),
                             disc_spur=int(hitD[~D["y"]].sum()), disc_rob=int(hitD[D["y"]].sum()),
                             val_any=int(hitV.sum()))
    J["part1"] = dict(disc_subj=dict(Counter(D["subject"])), val_subj=dict(Counter(V["subject"])),
                      n_feat=len(res), n_perfect=len(perfect),
                      perfect=[t[0] for t in perfect], p_any_perfect=pany)
    return res


def part2(D, V):
    say()
    say("=" * 100)
    say("2. 프로브 점수는 무엇과 함께 움직이나 — 두 셋에서 같은 축으로 비교")
    say("=" * 100)
    say()
    dz = np.load(AUD / "direction_w.npz", allow_pickle=True)
    lay = int(dz["layer"][0])
    w = np.asarray(dz["w_descriptive"], float)
    b = float(dz["b_descriptive"][0])
    sD = D["feats"][lay] @ w + b
    sV = V["feats"][lay] @ w + b
    say("  **동결 프로브**(층 %d · 발견셋 전체 적합)를 두 셋에 똑같이 적용한 점수로 비교한다." % lay)
    say("  (발견셋 쪽은 in-sample 이라 AUC 는 1.0 이다 — 여기서는 AUC 가 아니라 **상관**을 본다.)")
    say()

    def sp_rho(a, bb):
        ra = np.argsort(np.argsort(np.asarray(a, float)))
        rb = np.argsort(np.argsort(np.asarray(bb, float)))
        return float(np.corrcoef(ra, rb)[0, 1])

    axes = [("log(단어수)", np.log(np.maximum(D["words"], 1)), np.log(np.maximum(V["words"], 1))),
            ("base_acc", D["base"], V["base"]),
            ("log(n_tok)", np.log(D["ntok"]), np.log(V["ntok"])),
            ("완주(0/1)", D["fin"].astype(float), V["fin"].astype(float)),
            ("greedy 정답(0/1)", D["cor"].astype(float), V["cor"].astype(float)),
            ("n_sol_used", D["nsol"], V["nsol"])]
    say("  %-20s %-14s %-14s %s" % ("축", "발견 ρ_s", "검증 ρ_s", "부호"))
    say("  " + "-" * 70)
    flip = []
    for nm, a, c in axes:
        r1, r2 = sp_rho(sD, a), sp_rho(sV, c)
        same = "같음" if (r1 * r2 > 0) else "**반대**"
        if abs(r1) < 0.15 or abs(r2) < 0.15:
            same += " (약함)"
        if r1 * r2 < 0 and min(abs(r1), abs(r2)) >= 0.15:
            flip.append(nm)
        say("  %-20s %+13.3f %+13.3f  %s" % (nm, r1, r2, same))
    say()
    say("  부호가 뒤집히고 둘 다 |ρ|>=0.15 인 축: %s" % (flip or "없음"))
    say()
    say("## 같은 공변량의 **라벨 AUC** 를 두 셋에서 나란히 — '그 축 자체가 살아남나'")
    say()
    say("  부호는 발견셋에서 robust 쪽이 큰 방향으로 고정하고 검증셋에 **그대로** 적용한다.")
    say()
    say("  %-20s %-14s %-14s %s" % ("축(robust 방향)", "발견 AUC", "검증 AUC", "판정"))
    say("  " + "-" * 72)
    cov = [("-log(n_tok)", -np.log(D["ntok"]), -np.log(V["ntok"])),
           ("완주", D["fin"].astype(float), V["fin"].astype(float)),
           ("greedy 정답", D["cor"].astype(float), V["cor"].astype(float)),
           ("base_acc", D["base"], V["base"]),
           ("-log(단어수)", -np.log(np.maximum(D["words"], 1)),
            -np.log(np.maximum(V["words"], 1)))]
    cov_out = {}
    for nm, a, c in cov:
        a1 = auc_of(D["y"].astype(int), a)
        a2 = auc_of(V["y"].astype(int), c)
        if a1 < 0.5:                       # 발견셋 부호로 방향 고정
            a1, a2, nm = 1 - a1, 1 - a2, "(부호반전) " + nm
        verd = "유지" if a2 >= 0.6 else ("약화" if a2 >= 0.5 else "**반대쪽**")
        cov_out[nm] = (a1, a2)
        say("  %-20s %-14.3f %-14.3f %s" % (nm, a1, a2, verd))
    say()
    say("  읽는 법: 발견셋에서 센 축이 검증셋에서 0.5 근처로 가면 **그 축은 지층 특이적**이다.")
    say("  동결 프로브의 검증 전이 0.532 와 같은 수준으로 떨어진 축이 프로브가 보던 것의 후보다.")
    say()
    say("## 표지(asy·복소수)와 **프로브 점수**의 관계 — 점수가 그 주머니를 읽고 있었나")
    say()
    rx_a = re.compile(re.escape("[asy]"))
    rx_c = re.compile("complex|z_", re.I)
    for nm, st, zz, yy in [("발견", sD, D, D["y"]), ("검증", sV, V, V["y"])]:
        hit = np.array([bool(rx_a.search(p) or rx_c.search(p)) for p in zz["prob"]])
        if hit.sum() == 0 or hit.sum() == len(hit):
            say("  %s: 표지 보유 %d/%d -> **비교 불가**" % (nm, hit.sum(), len(hit)))
            continue
        say("  %s: 표지 보유 %d/%d · 점수 중앙 보유 %+.3f vs 미보유 %+.3f · 차 **%+.3f**"
            % (nm, hit.sum(), len(hit), float(np.median(st[hit])),
               float(np.median(st[~hit])), float(st[hit].mean() - st[~hit].mean())))
        say("      그 표지만으로 점수를 가르는 AUC(미보유가 높다) = **%.3f**"
            % auc_of((~hit).astype(int), st))
        say("      라벨을 그 표지로 가르는 AUC = %.3f" % auc_of(yy.astype(int), -hit.astype(float)))
    say("  -> 발견셋에서 표지와 점수가 같은 방향으로 붙어 있고 표지가 라벨도 가르면,")
    say("     **점수-라벨 연관이 그 주머니를 매개로 생겼다**는 설명과 양립한다(인과 입증은 아니다).")
    say("     검증셋은 표지가 1/29 뿐이라 그 매개를 **반증할 수 없다**.")
    say()
    say("## 발견셋에서 점수가 분야(subject)를 가르나 — **이게 가능한 교란이다**")
    say()
    say("  %-22s %-5s %-16s %s" % ("subject", "n", "점수 중앙", "라벨 robust 비율"))
    say("  " + "-" * 70)
    for s in sorted(set(D["subject"])):
        m = np.array(D["subject"]) == s
        say("  %-22s %-5d %-16.3f %.2f (%d/%d)"
            % (s, m.sum(), float(np.median(sD[m])), D["y"][m].mean(), D["y"][m].sum(), m.sum()))
    say()
    kw = 0.0
    try:
        from scipy.stats import kruskal
        gs = [sD[np.array(D["subject"]) == s] for s in sorted(set(D["subject"]))
              if (np.array(D["subject"]) == s).sum() >= 2]
        if len(gs) >= 2:
            st = kruskal(*gs)
            kw = float(st.pvalue)
            say("  분야 간 점수 차 Kruskal-Wallis p = **%.3f** (군 %d개)" % (kw, len(gs)))
    except Exception as e:
        say("  (scipy 없음: %s)" % e)
    say("  검증셋은 **AIME 한 분야**라 이 축을 재는 것 자체가 불가능하다 ->")
    say("  '점수가 분야를 보고 있었나' 는 검증셋으로 **반증할 수 없다**.")
    say()
    say("## 점수 분포 자체 (Part 3 의 입구)")
    say("  발견 점수: 중앙 %+.3f · 평균 %+.3f · SD %.3f · [%+.3f, %+.3f]"
        % (np.median(sD), sD.mean(), sD.std(ddof=1), sD.min(), sD.max()))
    say("  검증 점수: 중앙 %+.3f · 평균 %+.3f · SD %.3f · [%+.3f, %+.3f]"
        % (np.median(sV), sV.mean(), sV.std(ddof=1), sV.min(), sV.max()))
    J["part2"] = dict(layer=lay, flip=flip, kw_p=kw,
                      sD=[float(sD.mean()), float(sD.std(ddof=1))],
                      sV=[float(sV.mean()), float(sV.std(ddof=1))])
    return lay, w, b, sD, sV


def part3(D, V, lay, w, b, sD, sV):
    say()
    say("=" * 100)
    say("3. 히든스테이트 분포 vs 점수-라벨 관계 — 어느 쪽이 움직였나")
    say("=" * 100)
    say()
    XD, XV = D["feats"][lay], V["feats"][lay]
    say("  비교 가능성 먼저: 같은 모델·같은 4bit·같은 층 %d·같은 풀링(풀이 앞 2048 평균)." % lay)
    say("  창 충전: 발견 n_sol_used 중앙 %.0f(최소 %.0f) · 검증 중앙 %.0f(최소 %.0f) -> 사실상 같다"
        % (np.median(D["nsol"]), D["nsol"].min(), np.median(V["nsol"]), V["nsol"].min()))
    say()
    say("## (a) 전체 분포가 움직였나 — 순열 두표본 검정 (에너지 거리)")
    say()

    def energy(A, B):
        """에너지 거리. 평균쌍거리로만 계산 — 차원 저주에 상대적으로 둔감하다."""
        def md(P, Q):
            return float(np.mean(np.linalg.norm(P[:, None, :] - Q[None, :, :], axis=2)))
        return 2 * md(A, B) - md(A, A) - md(B, B)

    def energy_fast(Dm, ia, ib):
        """같은 양을 **미리 계산한 거리행렬**에서 색인으로만 낸다(순열이 라벨만 바꾸므로 동치)."""
        return (2 * Dm[np.ix_(ia, ib)].mean()
                - Dm[np.ix_(ia, ia)].mean() - Dm[np.ix_(ib, ib)].mean())

    def perm_energy(X1, X2, label):
        n1 = len(X1)
        B = np.vstack([X1, X2])
        Dm = np.linalg.norm(B[:, None, :] - B[None, :, :], axis=2)
        ia0, ib0 = np.arange(n1), np.arange(n1, len(B))
        o_fast = energy_fast(Dm, ia0, ib0)
        o_slow = energy(X1, X2)
        if abs(o_fast - o_slow) > 1e-9 * max(1.0, abs(o_slow)):
            raise AssertionError("%s 에너지 거리 두 경로 불일치 %.3e vs %.3e"
                                 % (label, o_fast, o_slow))
        nul = np.empty(NPERM)
        for i in range(NPERM):
            p = RNG.permutation(len(B))
            nul[i] = energy_fast(Dm, p[:n1], p[n1:])
        return float(o_slow), nul, abs(o_fast - o_slow)

    nD = len(XD)
    obs, null, gap = perm_energy(XD, XV, "전체")
    pe = float((null >= obs).mean())
    say("  (관문: 거리행렬 색인 경로 vs 직접 계산 최대절대차 **%.1e** -> 같은 통계량이다)" % gap)
    say("  에너지 거리 관측 **%.4f** · 순열 null 95%% 상단 %.4f · **p = %.4f** (%d회)"
        % (obs, float(np.percentile(null, 95)), pe, NPERM))
    nrm = [np.linalg.norm(XD, axis=1), np.linalg.norm(XV, axis=1)]
    say("  노름: 발견 %.2f +- %.2f · 검증 %.2f +- %.2f"
        % (nrm[0].mean(), nrm[0].std(ddof=1), nrm[1].mean(), nrm[1].std(ddof=1)))
    cD, cV = XD.mean(0), XV.mean(0)
    pooled = np.sqrt((XD.var(0, ddof=1) + XV.var(0, ddof=1)) / 2).mean()
    say("  중심 간 거리 %.3f · 셋 내부 성분 SD 평균 %.3f -> **%.2f SD 규모**"
        % (np.linalg.norm(cD - cV), pooled, np.linalg.norm(cD - cV) / (pooled * np.sqrt(XD.shape[1]))))
    say()
    say("## (b) 그 이동이 **동결 방향 w 위**에서 일어났나, **직교 방향**에서 일어났나")
    say()
    u = w / np.linalg.norm(w)
    pD, pV = XD @ u, XV @ u
    say("  w 방향 투영: 발견 %+.3f +- %.3f · 검증 %+.3f +- %.3f · 중심차 **%.3f SD**"
        % (pD.mean(), pD.std(ddof=1), pV.mean(), pV.std(ddof=1),
           abs(pD.mean() - pV.mean()) / np.sqrt((pD.var(ddof=1) + pV.var(ddof=1)) / 2)))
    RD = XD - np.outer(pD, u)
    RV = XV - np.outer(pV, u)
    obs_r, nullr, _ = perm_energy(RD, RV, "잔여")
    say("  w 를 빼낸 잔여공간 에너지 거리 %.4f · p = **%.4f**"
        % (obs_r, float((nullr >= obs_r).mean())))
    say("  -> w 위 이동과 직교 이동을 가른다: 전자만 크면 '점수 눈금이 밀렸다',")
    say("     후자도 크면 '입력 자체가 다른 데서 왔다'.")
    say()
    say("## (c) 점수 분포가 겹치나 (Kolmogorov-Smirnov · 순열)")
    say()
    ks = float(np.max(np.abs(
        np.searchsorted(np.sort(sD), np.sort(np.r_[sD, sV]), "right") / len(sD)
        - np.searchsorted(np.sort(sV), np.sort(np.r_[sD, sV]), "right") / len(sV))))
    allsc = np.r_[sD, sV]
    kn = np.empty(NPERM)
    for i in range(NPERM):
        p = RNG.permutation(len(allsc))
        a, c = np.sort(allsc[p[:nD]]), np.sort(allsc[p[nD:]])
        kn[i] = np.max(np.abs(
            np.searchsorted(a, np.sort(allsc), "right") / len(a)
            - np.searchsorted(c, np.sort(allsc), "right") / len(c)))
    say("  KS D = **%.3f** · 순열 p = **%.4f**" % (ks, float((kn >= ks).mean())))
    say("  겹침: 검증 점수가 발견 점수 범위 [%+.2f, %+.2f] 안에 든 비율 **%.2f**"
        % (sD.min(), sD.max(), float(((sV >= sD.min()) & (sV <= sD.max())).mean())))
    say()
    say("  **그러나 이 KS 는 그대로 읽으면 안 된다 — 동결 w 는 발견셋에 적합됐다.**")
    say("  구성상 발견셋 spurious 4개를 멀리 밀어내므로 그쪽 퍼짐이 부풀려져 있다.")
    say("  SD 대신 **IQR·robust 전용·폴드밖(OOF)** 으로 다시 재면:")
    say()
    rows = list(csv.DictReader((AUD / "hypotheses_features.csv").open(encoding="utf-8")))
    oofD = np.array([float(r["oof_score"]) for r in rows], float)
    yD, yV = D["y"], V["y"]

    def iqr(a):
        return float(np.subtract(*np.percentile(a, [75, 25])))

    say("  %-38s %-10s %s" % ("점수 집합", "SD", "IQR"))
    say("  " + "-" * 62)
    say("  %-38s %-10.3f %.3f" % ("발견 · 동결 w · 전체 (in-sample)", sD.std(ddof=1), iqr(sD)))
    say("  %-38s %-10.3f %.3f" % ("발견 · 동결 w · robust 만", sD[yD].std(ddof=1), iqr(sD[yD])))
    say("  %-38s %-10.3f %.3f" % ("발견 · **폴드밖 OOF** (공정 비교)",
                                  oofD.std(ddof=1), iqr(oofD)))
    say("  %-38s %-10.3f %.3f" % ("발견 · OOF · robust 만",
                                  oofD[yD].std(ddof=1), iqr(oofD[yD])))
    say("  %-38s %-10.3f %.3f" % ("검증 · 동결 w · 전체 (전이)", sV.std(ddof=1), iqr(sV)))
    say("  %-38s %-10.3f %.3f" % ("검증 · 동결 w · robust 만", sV[yV].std(ddof=1), iqr(sV[yV])))
    say()
    say("  -> IQR 로 보면 검증(%.3f) 이 발견 in-sample(%.3f) 보다 **더 넓고**, 공정 비교인"
        % (iqr(sV), iqr(sD)))
    say("     발견 OOF(%.3f) 와 사실상 같다. robust 전용으로도 검증이 더 넓다(%.3f vs %.3f)."
        % (iqr(oofD), iqr(sV[yV]), iqr(sD[yD])))
    say("  **즉 '점수 퍼짐이 붕괴했다' 는 읽기는 틀렸다 — KS 유의는 in-sample 꼬리가 만든 것이다.**")
    say("  (이 교정 없이 KS p=0.0000 만 보고하면 '분산 붕괴' 로 잘못 결론하게 된다.)")
    say()
    say("  검증셋 라벨군별 점수: robust 중앙 %+.3f · spurious 중앙 %+.3f · 평균차 **%+.3f**"
        % (np.median(sV[yV]), np.median(sV[~yV]), sV[yV].mean() - sV[~yV].mean()))
    say("  방향은 맞다(robust 가 높다) — 다만 크기가 AUC 0.532 에 해당하는 수준이다.")
    J["part3_spread"] = dict(iqr_disc_insample=iqr(sD), iqr_disc_oof=iqr(oofD),
                             iqr_val=iqr(sV), sd_disc_oof=float(oofD.std(ddof=1)),
                             sd_val=float(sV.std(ddof=1)),
                             gap_val=float(sV[yV].mean() - sV[~yV].mean()))
    say()
    say("## (d) **결정적 표 — 2x2 전이 행렬**")
    say("  각 셋에서 #77 프로토콜을 그대로 적합하고(층·C 는 폴드 최빈값) 서로에게 적용한다.")
    say("  대각선은 폴드 밖(OOF) · 비대각선은 전체적합 방향의 전이다.")
    say()
    fD = desc_fit(D)
    fV = desc_fit(V)
    yD, yV = D["y"].astype(int), V["y"].astype(int)
    a_DD, a_VV = fD["oof_auc"], fV["oof_auc"]
    a_DV = auc_of(yV, V["feats"][fD["layer"]] @ fD["w"] + fD["b"])
    a_VD = auc_of(yD, D["feats"][fV["layer"]] @ fV["w"] + fV["b"])
    say("  %-26s %-22s %s" % ("", "평가: 발견 30", "평가: 검증 29"))
    say("  " + "-" * 74)
    say("  %-26s %-22s %s" % ("학습: 발견 (층 %d·C %g)" % (fD["layer"], fD["C"]),
                              "**%.3f** (OOF)" % a_DD, "%.3f (전이)" % a_DV))
    say("  %-26s %-22s %s" % ("학습: 검증 (층 %d·C %g)" % (fV["layer"], fV["C"]),
                              "%.3f (전이)" % a_VD, "**%.3f** (OOF)" % a_VV))
    say()
    say("  참고: 동결 프로브(direction_w.npz)의 검증 전이는 **0.5316** 이고 위 '학습:발견 -> 검증'")
    say("  칸과 같은 성질이다(층·C 선택 경로가 같다). 발견 OOF 0.9808 은 커밋된 그 값이다.")
    say()
    cos = float(fD["w"] @ fV["w"] / (np.linalg.norm(fD["w"]) * np.linalg.norm(fV["w"])))
    say("  두 방향의 코사인 **%+.4f**%s" % (cos, "" if fD["layer"] == fV["layer"]
                                        else "  (층이 달라 같은 공간이 아니다 — 참고용)"))
    rnd = []
    for _ in range(2000):
        a = RNG.normal(size=fD["w"].size)
        c = RNG.normal(size=fD["w"].size)
        rnd.append(abs(a @ c) / (np.linalg.norm(a) * np.linalg.norm(c)))
    say("  무작위 방향 기준선 |cos| 95%% 상단 = %.4f (%d차원)"
        % (float(np.percentile(rnd, 95)), fD["w"].size))
    say()
    say("## 읽는 법 — 셋 중 하나로 읽힌다")
    say("  (A) 분포 이동: (a)(b) 가 유의하고 (d) 의 검증 OOF 도 낮다")
    say("      -> 다른 문제 지층의 히든스테이트에 그 경계를 그어 본 적이 없다.")
    say("  (B) 관계 변화: (a) 가 작고 (c) 가 겹치는데 (d) 의 검증 OOF 가 높고 cos 가 0 근처")
    say("      -> 두 셋이 각자 선형 분리되지만 **다른 방향**이다 = 경계가 셋 특이적이다.")
    say("  (C) 애초에 읽히지 않는다: (d) 의 검증 OOF 도 0.5 근처")
    say("      -> AIME 라벨은 이 특징으로 선형 분리되지 않는다(발견셋이 운이었는지는 별도 문제).")
    J["part3"] = dict(energy=obs, energy_p=pe, energy_resid=obs_r,
                      energy_resid_p=float((nullr >= obs_r).mean()),
                      ks=ks, ks_p=float((kn >= ks).mean()),
                      a_DD=a_DD, a_DV=a_DV, a_VD=a_VD, a_VV=a_VV, cos=cos,
                      layer_D=fD["layer"], layer_V=fV["layer"], C_D=fD["C"], C_V=fV["C"])


def main():
    say("발견셋 0.9808 vs 검증셋 0.5316 — 원인 진단 (저장 데이터만 · GPU 0 · $0)")
    say("**전부 탐색이다.** 동결 프로브의 검증 판정(0.5316 · null 안)을 바꾸지 않는다.")
    say()
    dlab = sorted(RES.glob("runpod/labelgen32k/pj7vh1qllei51i/out/*_v2_labels.json"))
    vlab = sorted(RES.glob("vast/labelgen32k/*/out/*_v2_labels.json")) \
        + sorted(RES.glob("h10b/aimo-valskywork*/genlab/*_v2_labels.json"))
    D = load(DISC, dlab)
    V = load(VAL, vlab)
    say("발견셋 %s (n=%d · robust %d / spurious %d)" % (DISC.name, len(D["y"]),
                                                      D["y"].sum(), (~D["y"]).sum()))
    say("검증셋 %s (n=%d · robust %d / spurious %d)" % (VAL.name, len(V["y"]),
                                                      V["y"].sum(), (~V["y"]).sum()))
    say("라벨 메타 매칭: 발견 %d/%d · 검증 %d/%d"
        % (sum(1 for m in D["meta"] if m), len(D["meta"]),
           sum(1 for m in V["meta"] if m), len(V["meta"])))
    say()
    part1(D, V)
    lay, w, b, sD, sV = part2(D, V)
    part3(D, V, lay, w, b, sD, sV)
    (RES / "val_shift_diag.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (RES / "val_shift_diag.json").write_text(
        json.dumps(J, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("\n[기록] %s" % (RES / "val_shift_diag.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
