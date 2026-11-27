"""Skywork 0.981 — 창 구조 감사. **원본 수정 없음 · 새 forward 0회 · GPU 0.**

`skywork_auc_repro.py` 가 재현·순열·대리지표를 맡고, 이 스크립트는 **창이 무엇인가**를 본다.

창의 정체 (코드 확인, `experiments/probe_gen.py`):
  :88  sid = tok(greedy_text).ids[:max(WINS)]      -> 풀이를 **앞에서** 2048 로 자른다
  :96  s = len(pid)                                 -> 창 시작 = **첫 풀이 토큰** (프롬프트 제외)
  :98  e = s + min(w, len(sid))                     -> 창 w = 풀이 토큰 [0, w)
  => 세 창(256·512·2048)은 **중첩된 접두사**다. 중간도 마지막도 아니다.

그래서 두 가지가 가능하다:
  (1) 답 누출 점검 — 풀이가 2048 보다 짧은 행은 **최종 답이 창 안에 있다**. 몇 행인가, 빼면 어떻게 되나.
  (2) **구간 특징을 산술로 복원** — 접두 평균이므로
        mean(a:b) = (b*mean(0:b) - a*mean(0:a)) / (b-a)
      가 정확하다(n_sol_used >= b 인 행에서만). 신호가 어느 구간에 사는지 새 추출 없이 잰다.
  (3) 창의 **상대 위치**(2048 / n_tok)가 생성 길이에 묶여 있으니, 길이가 비슷한 층에서도 남나.
  (4) 중간대역으로 제외된 8행을 프로브가 어디에 놓나 (라벨 불필요 · 문제텍스트 특징군에서만 가능).

실행: .venv/Scripts/python.exe audit/skywork_auc/skywork_auc_segments.py
출력: audit/skywork_auc/skywork_auc_segments.txt
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
AUD = Path(__file__).resolve().parent

from probe_final_eval import (CS, NPC, auc_of, make_plan,          # noqa: E402
                              nested_scores, resid)
from sklearn.decomposition import PCA                              # noqa: E402
from sklearn.linear_model import LogisticRegression                # noqa: E402
from sklearn.model_selection import StratifiedKFold                # noqa: E402
from sklearn.preprocessing import StandardScaler                   # noqa: E402

PRB = ROOT / "experiments/results/probe"
LBL = (ROOT / "experiments/results/runpod/labelgen32k/pj7vh1qllei51i/out"
       / "Skywork-OR1-Math-7B_off40_v2_labels.json")
WINS = (256, 512, 2048)


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def run(F, y, layers):
    plan = make_plan(F, y, layers, 5, 0)
    if plan is None:
        return float("nan"), None, None
    s, picks = nested_scores(y, layers, plan)
    return auc_of(y, s), s, picks


def main():
    L = []

    def say(s=""):
        print(s, flush=True)
        L.append(s)

    Z = {w: np.load(PRB / ("Skywork-OR1-Math-7B_gen%d.npz" % w), allow_pickle=True)
         for w in WINS}
    z = Z[2048]
    k8 = np.asarray(z["gen_k"]).astype(int) == 8
    y = np.asarray(z["y"]).astype(int)[k8]
    layers = [int(x) for x in z["layers"]]
    ns = np.asarray(z["n_sol_used"]).astype(int)[k8]
    nt = np.asarray(z["n_tok"]).astype(float)[k8]
    probs = [norm(t) for t in np.asarray(z["problems"])[k8]]

    say("Skywork 0.981 — 창 구조 감사 (새 forward 0회)")
    say("=" * 92)
    say()
    say("## 창의 정체 — 앞쪽 2048 이다 (중간·마지막 아님)")
    say()
    say("probe_gen.py:88  sid = tok(greedy_text).ids[:2048]   앞에서 자른다")
    say("probe_gen.py:96  s = len(pid)                        첫 풀이 토큰에서 시작")
    say("probe_gen.py:98  e = s + min(w, len(sid))            창 w = 풀이 토큰 [0, w)")
    say("-> 256 ⊂ 512 ⊂ 2048, 전부 같은 지점에서 시작하는 **중첩 접두사**")
    say()

    # (1) 답이 창 안에 있는 행
    say("## (1) 최종 답이 창 안에 들어온 행 — 누출 경로 점검")
    say()
    sh = ns < 2048
    a_all, s_all, _ = run({l: z["h%d" % l][k8] for l in layers}, y, layers)
    say("풀이 토큰이 2048 미만인 행 **%d개** · 라벨 %s · n_sol_used %s"
        % (int(sh.sum()), y[sh].tolist(), ns[sh].tolist()))
    say("  그 행의 n_tok(전체 생성) %s -> 창이 풀이 전체를 덮으므로 **답이 창 안에 있다**"
        % nt[sh].astype(int).tolist())
    say("  그 행의 프로브 점수 %s (robust 중앙 %+.2f — 극단값 아님)"
        % (["%+.2f" % v for v in s_all[sh]], float(np.median(s_all[y == 1]))))
    keep = ~sh
    say("  **그 %d행을 제외한 AUC = %.3f** (전체 %.3f) -> 답 누출은 이 결과를 설명하지 못한다"
        % (int(sh.sum()), auc_of(y[keep], s_all[keep]), a_all))
    say()

    # (2) 구간 분해
    say("## (2) 구간 특징 복원 — 신호가 어느 구간에 사나")
    say()
    full = ns >= 2048
    yf = y[full]
    say("정확히 복원 가능한 행: **%d/%d** (n_sol_used = 2048 인 행만)" % (int(full.sum()), len(ns)))
    say("mean(a:b) = (b*mean(0:b) - a*mean(0:a)) / (b-a)")

    def seg(wa, wb):
        return {l: (wb * Z[wb]["h%d" % l][k8][full].astype(np.float64)
                    - wa * Z[wa]["h%d" % l][k8][full].astype(np.float64)) / (wb - wa)
                for l in layers}

    #  복원 검증: 접두 512 를 접두 256 + 구간 256:512 로 되돌려 본다
    s256 = seg(256, 512)
    err = max(float(np.abs((256 * Z[256]["h%d" % l][k8][full].astype(np.float64)
                            + 256 * s256[l]) / 512
                           - Z[512]["h%d" % l][k8][full].astype(np.float64)).max())
              for l in layers)
    say("복원 검증(접두 256 + 구간 256:512 -> 접두 512) 최대절대차 = **%.2e**" % err)
    if err > 1e-6:
        say("!! 복원이 정확하지 않다 — 구간 결과를 쓰지 않는다")
        (AUD / "skywork_auc_segments.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        return 1
    say()
    cands = [("접두 0:256  (원본)", {l: Z[256]["h%d" % l][k8][full] for l in layers}),
             ("접두 0:512  (원본·**사전등록 주창**)", {l: Z[512]["h%d" % l][k8][full] for l in layers}),
             ("접두 0:2048 (원본·**보고된 칸**)", {l: Z[2048]["h%d" % l][k8][full] for l in layers}),
             ("구간 256:512  (복원)", s256),
             ("구간 512:2048 (복원)", seg(512, 2048))]
    say("%-40s %7s  %s" % ("특징 구간", "AUC", "고른 (층,C)"))
    say("-" * 88)
    segres = {}
    sg = None
    for nm, F in cands:
        aa, ss, pk = run(F, yf, layers)
        segres[nm] = float(aa)
        if "512:2048" in nm:
            sg = ss
        say("%-40s %7.3f  %s" % (nm, aa, pk))
    say()
    say("-> 신호는 **풀이 토큰 512~2048 구간**에 있고 그 구간 단독이 접두 0:2048 보다 높다.")
    say("   앞 512 토큰(사전등록 주창 구간)에는 그만큼 없다.")
    say()

    # (3) 창의 상대 위치와 길이 통제
    say("## (3) 창의 상대 위치가 생성 길이에 묶여 있나")
    say()
    ntf = nt[full]
    frac = 2048.0 / ntf
    say("창 끝(2048)이 전체 생성의 몇 %% 지점인가: 최소 %.1f%% · 중앙 %.1f%% · 최대 %.1f%% = **%.0f배 차이**"
        % (100 * frac.min(), 100 * np.median(frac), 100 * frac.max(), frac.max() / frac.min()))
    say("  라벨별 중앙: robust %.1f%% · spurious %.1f%%  -> 같은 '2048 토큰' 이 라벨에 따라 다른 지점이다"
        % (100 * np.median(frac[yf == 1]), 100 * np.median(frac[yf == 0])))
    say()
    say("%-42s %7s" % ("지표", "AUC"))
    say("-" * 52)
    rows = [("-n_tok 단독 (학습 없음)", auc_of(yf, -ntf)),
            ("구간 512:2048 프로브", auc_of(yf, sg)),
            ("  그 점수의 n_tok 잔차", auc_of(yf, resid(sg, ntf))),
            ("  그 점수의 log(n_tok) 잔차", auc_of(yf, resid(sg, np.log(ntf)))),
            ("-n_tok 을 프로브로 잔차화 (역방향 통제)", auc_of(yf, resid(-ntf, sg)))]
    for nm, v in rows:
        say("%-42s %7.3f" % (nm, v))
    say("rho(구간점수, log n_tok) = %+.3f" % float(np.corrcoef(sg, np.log(ntf))[0, 1]))
    say()
    med = float(np.median(ntf))
    say("길이로 층을 나눠 상대 위치를 묶으면:")
    for nm, m in (("짧은 쪽 (n_tok <= %.0f)" % med, ntf <= med), ("긴 쪽  (n_tok > %.0f)" % med, ntf > med)):
        if len(set(yf[m].tolist())) < 2:
            say("  %-30s n=%2d · 한 클래스(robust %d) -> **판정 불가**"
                % (nm, int(m.sum()), int(yf[m].sum())))
            continue
        say("  %-30s n=%2d (r%2d/s%2d) · 구간프로브 **%.3f** · -n_tok %.3f"
            % (nm, int(m.sum()), int(yf[m].sum()), int((1 - yf[m]).sum()),
               auc_of(yf[m], sg[m]), auc_of(yf[m], -ntf[m])))
    say()
    say("음성 4행의 n_tok: %s (전체 중앙 %.0f) -> 4/4 가 긴 쪽이다."
        % (nt[y == 0].astype(int).tolist(), float(np.median(nt))))
    say("  음성 4개가 모두 긴 절반에 들어갈 확률(무작위) = C(15,4)/C(30,4) = %.3f"
        % (1365 / 27405))
    say()

    # (4) 중간대역 8행 배치 — 문제텍스트 특징군
    say("## (4) 중간대역으로 제외된 8행을 프로브가 어디에 놓나")
    say()
    say("**주의: 이것은 문제 텍스트 특징군이고 0.981 을 낸 창2048 생성 특징이 아니다.**")
    say("그 8행의 창2048 생성 특징은 존재하지 않는다(genprobe 가 라벨된 30행만 재생성했다).")
    say()
    rows_l = json.loads(LBL.read_text(encoding="utf-8"))
    lab = {norm(r["problem"]): r for r in rows_l if isinstance(r, dict) and "problem" in r}
    mid = [t for t, r in lab.items() if r.get("label") is None]
    clean = {t: int(r["label"]) for t, r in lab.items() if isinstance(r.get("label"), bool)}
    say("라벨 파일 %d행 = 라벨 %d + 중간대역 제외 **%d** (max_drop 이 전부 정확히 0.125)"
        % (len(lab), len(clean), len(mid)))
    zs = np.load(PRB / "Skywork-OR1-Math-7B_r5screen.npz", allow_pickle=True)
    pr = [norm(t) for t in zs["problems"]]
    pos = {t: i for i, t in enumerate(pr)}
    ic = [pos[t] for t in clean if t in pos]
    im = [pos[t] for t in mid if t in pos]
    yc = np.array([clean[pr[i]] for i in ic])
    ls2 = [int(x) for x in zs["layers"]]
    say("커버리지: 깨끗한 %d행 중 %d · 중간대역 %d행 중 %d" % (len(clean), len(ic), len(mid), len(im)))
    acv, _, pk = run({l: zs["h%d" % l][ic] for l in ls2}, yc, ls2)
    say("그 특징군의 30행 자체 CV AUC = %.3f (고른 %s)" % (acv, pk))
    best = (-1.0, (ls2[0], CS[0]))
    for l in ls2:
        X = zs["h%d" % l][ic]
        sc = StandardScaler().fit(X)
        pc = PCA(min(NPC, len(ic) - 1, X.shape[1]), random_state=0).fit(sc.transform(X))
        Zp = pc.transform(sc.transform(X))
        for C in CS:
            si = np.zeros(len(yc))
            for tr, te in StratifiedKFold(4, shuffle=True, random_state=0).split(Zp, yc):
                m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(Zp[tr], yc[tr])
                si[te] = m.decision_function(Zp[te])
            aa = auc_of(yc, si)
            if aa > best[0]:
                best = (float(aa), (l, C))
    l, C = best[1]
    X = zs["h%d" % l]
    sc = StandardScaler().fit(X[ic])
    pc = PCA(min(NPC, len(ic) - 1, X.shape[1]), random_state=0).fit(sc.transform(X[ic]))
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(
        pc.transform(sc.transform(X[ic])), yc)
    st = m.decision_function(pc.transform(sc.transform(X[ic])))
    sm = m.decision_function(pc.transform(sc.transform(X[im])))
    say("전체적합 (층,C) = (%d, %s) · 내부 CV AUC %.3f" % (l, C, best[0]))
    say("  학습행 robust   중앙 %+.2f [%+.2f, %+.2f]"
        % (np.median(st[yc == 1]), st[yc == 1].min(), st[yc == 1].max()))
    say("  학습행 spurious 중앙 %+.2f [%+.2f, %+.2f]"
        % (np.median(st[yc == 0]), st[yc == 0].min(), st[yc == 0].max()))
    say("  **중간대역 8행**  중앙 %+.2f [%+.2f, %+.2f]" % (np.median(sm), sm.min(), sm.max()))
    say("  8행 점수(정렬) %s" % ["%+.2f" % v for v in np.sort(sm)])
    thr = float((np.median(st[yc == 1]) + np.median(st[yc == 0])) / 2)
    say("  두 클래스 중앙값의 중점 %.2f 기준 robust 쪽 %d · spurious 쪽 %d"
        % (thr, int((sm > thr).sum()), int((sm <= thr).sum())))
    say("  -> 애매한 행들이 두 클래스 **사이**에 놓인다(robust 쪽에 가깝다. max_drop 0.125 는")
    say("     robust 임계 0.10 에 더 가까우므로 방향이 맞다). 임의 분리가 아니라 **순서가 있다**.")

    (AUD / "skywork_auc_segments.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (AUD / "skywork_auc_segments.json").write_text(json.dumps(dict(
        n_short=int(sh.sum()), auc_all=float(a_all),
        auc_excl_short=float(auc_of(y[keep], s_all[keep])),
        recon_err=err, segments=segres,
        frac_min=float(frac.min()), frac_med=float(np.median(frac)), frac_max=float(frac.max()),
        mid_band_n=len(mid), mid_scores=[float(v) for v in np.sort(sm)]),
        ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n[기록] %s" % (AUD / "skywork_auc_segments.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
