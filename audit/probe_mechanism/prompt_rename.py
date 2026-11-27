"""섹션 0~4 — 프롬프트 표현 · PCA 성분 · rename 대조 · 반복 완성. **CPU 전용 · GPU 0 · $0.**

### 섹션 0 에서 검증한 정의 (코드로 확인, 추측 아님 — `experiments/probe_variants.py`)
    h{l}   원본 문제 프롬프트, **본문 토큰 평균**      hs[s:, :].mean(0)
    hl{l}  원본 문제 프롬프트, **마지막 입력 토큰**     hs[-1, :]
    v{l}   rename 판, 본문 토큰 평균
    vl{l}  rename 판, 마지막 입력 토큰
    has_var  rename 생성 가능 여부 (0/1)
  rename = `official_variants(problem, seed=pidx)` — **라벨 생성과 같은 함수·같은 시드**
  정밀도 4bit · 층 인덱스 {7, 14, 21, 28} (gen2048 과 동일)

**섞으면 안 되는 것**: 이 벡터들은 **프롬프트만** 넣은 forward 다. 고정 프로브(0.9808)는
**풀이 창 2048 평균** 공간에 산다. 같은 층·같은 모델이지만 **표현 종류가 다르다** →
고정 방향을 프롬프트 벡터에 투영하는 것은 **종류 불일치**이고, 그렇게 쓰는 칸은 전부 표시한다.
섹션 2 는 그래서 프롬프트 공간에서 **따로 적합한 프로브**를 쓴다.

멈춤 조건: pidx·라벨·단어수가 두 파일에서 일치하지 않으면 숫자를 내지 않고 멈춘다.

실행: .venv/Scripts/python.exe audit/probe_mechanism/prompt_rename.py
출력: prompt_rename.txt · prompt_rename.json
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
AUD = Path(__file__).resolve().parent
RES = ROOT / "experiments/results"
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "solutions" / "h15A"))

from probe_final_eval import CS, NPC, auc_of, make_plan, nested_scores, resid   # noqa: E402
from h15_lib import n_sym                                                        # noqa: E402

NPZ = RES / "probe/Skywork-OR1-Math-7B_gen2048.npz"
VAR = RES / "probe/Skywork-OR1-Math-7B_own_k8_var.npz"
SAMP = RES / "probe/Skywork-OR1-Math-7B_gen2048_samp.npz"
PRED = ROOT / "audit/skywork_auc/skywork_auc_predictions.csv"
LAB = (RES / "runpod/labelgen32k/pj7vh1qllei51i/out"
       / "Skywork-OR1-Math-7B_off40_v2_labels.json")
WVEC = AUD / "direction_w.npz"
LAYER = 14
MODEL = "Skywork/Skywork-OR1-Math-7B"


def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 4 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(np.argsort(np.argsort(a)).astype(float),
                             np.argsort(np.argsort(b)).astype(float))[0, 1])


def oof(X, y, plan, Cfix=None):
    s = np.zeros(len(y))
    picks = []
    for fi, (tr, te) in enumerate(plan["outer"]):
        inner = plan["inner"][fi]
        sc = StandardScaler().fit(X[tr])
        Ztr, Zte = sc.transform(X[tr]), sc.transform(X[te])
        if X.shape[1] > NPC:
            p = PCA(n_components=min(NPC, len(tr) - 1, X.shape[1]), random_state=0).fit(Ztr)
            Ztr, Zte = p.transform(Ztr), p.transform(Zte)
        bC = Cfix
        if bC is None:
            best, bC = -1.0, CS[0]
            if inner and len(set(y[tr].tolist())) > 1:
                for Cc in CS:
                    si, ok = np.zeros(len(tr)), True
                    for itr, ite in inner:
                        if len(set(y[tr][itr].tolist())) < 2:
                            ok = False
                            break
                        m = LogisticRegression(C=Cc, class_weight="balanced", max_iter=5000)
                        m.fit(Ztr[itr], y[tr][itr])
                        si[ite] = m.decision_function(Ztr[ite])
                    if ok:
                        a = auc_of(y[tr], si)
                        if a > best:
                            best, bC = a, Cc
        picks.append(float(bC))
        m = LogisticRegression(C=bC, class_weight="balanced", max_iter=5000).fit(Ztr, y[tr])
        s[te] = m.decision_function(Zte)
    return s, picks


def main():
    L, J = [], {}

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("섹션 0~4 — 프롬프트 표현 · PCA 성분 · rename 대조 · 반복 완성 (Skywork 30문제)")
    say("=" * 102)
    say("CPU 전용 · GPU 0 · $0 · **같은 30문제 재사용이므로 전부 탐색(exploratory)**")
    say()

    # ───────── 섹션 0 ─────────
    say("## 0. 데이터 무결성 — 안 맞으면 멈춘다")
    say()
    z = np.load(NPZ, allow_pickle=True)
    k8 = np.asarray(z["gen_k"]).astype(int) == 8
    y = np.asarray(z["y"]).astype(int)[k8]
    pid = np.asarray(z["pidx"]).astype(int)[k8]
    words = np.asarray(z["words"], float)[k8]
    probs = [str(t) for t in np.asarray(z["problems"])[k8]]
    layers = [int(v) for v in z["layers"]]
    feats = {l: z["h%d" % l][k8] for l in layers}
    zv = np.load(VAR, allow_pickle=True)
    ok = []
    ok.append(("pidx 일치", np.array_equal(np.asarray(zv["pidx"]).astype(int), pid)))
    ok.append(("라벨 y 일치", np.array_equal(np.asarray(zv["y"]).astype(int), y)))
    ok.append(("단어수 일치", np.allclose(np.asarray(zv["words"], float), words)))
    ok.append(("층 인덱스 일치", np.array_equal(np.asarray(zv["layers"]).astype(int),
                                            np.asarray(layers))))
    for nm, v in ok:
        say("  %-16s %s" % (nm, "OK" if v else "**불일치**"))
    if not all(v for _, v in ok):
        say("매핑을 검증할 수 없다. 숫자를 내지 않고 멈춘다.")
        (AUD / "prompt_rename.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        return 1
    hv = np.asarray(zv["has_var"]).astype(int)
    say("  rename 생성 가능 **%d/%d** (불가 %d)" % (hv.sum(), len(hv), (1 - hv).sum()))
    say("  `own_k8_var.npz` 에 `problems` 키가 **없다** -> 매핑은 pidx·y·words 세 축의 일치로만")
    say("  확인했다. 텍스트 대조는 불가하다(그 한계를 적어 둔다).")
    say()
    rows = list(csv.DictReader(PRED.open(encoding="utf-8")))
    frozen = np.array([float(r["oof_score"]) for r in rows])
    plan = make_plan(feats, y, layers, 5, 0)
    mine, picks = nested_scores(y, layers, plan)
    say("  고정 프로브 재현 최대절대차 %.2e · AUC %.4f · 폴드별 (층,C) %s"
        % (float(np.max(np.abs(mine - frozen))), auc_of(y, frozen), picks))
    lab = {int(r["pidx"]): r for r in json.loads(LAB.read_text(encoding="utf-8"))
           if isinstance(r, dict) and "pidx" in r}
    vr = np.array([float((lab[int(p)].get("var_acc") or {}).get("rename", np.nan)) for p in pid])
    ba = np.array([float(lab[int(p)]["base_acc"]) for p in pid])
    drop = ba - vr
    say("  rename 행동 결과: var_acc[rename] 가용 %d/30 · 무너진 행(drop>=0.25) %d"
        % (int(np.sum(~np.isnan(drop))), int(np.nansum(drop >= 0.25))))
    say("  기호 충돌: `rename_collision_k8.txt` 에서 **0건**(이미 측정) · 정답 보존은")
    say("  `official_variants` 가 수식 안 기호만 치환하므로 설계상 보장(지수·첨자 가드는 없다)")
    say()

    # ───────── 섹션 1 ─────────
    say("## 1. PCA 성분 해석 — 분산이 큰 방향 vs 예측하는 방향")
    say()
    ctrl = dict(log_words=np.log(np.maximum(1.0, words)),
                n_tok=np.asarray(z["n_tok"], float)[k8],
                base_acc=ba, n_sol=np.asarray(z["n_sol_used"], float)[k8])
    say("%-5s %-7s %-6s %9s %10s %11s %s"
        % ("폴드", "(층,C)", "성분", "설명분산", "LR 계수", "|기여| 비중", "최강 상관 통제항"))
    say("-" * 102)
    comp_rec, comp_vecs = [], {}
    for fi, (tr, te) in enumerate(plan["outer"]):
        l, C = picks[fi]
        X = feats[l]
        sc = StandardScaler().fit(X[tr])
        Ztr = sc.transform(X[tr])
        p = PCA(n_components=min(NPC, len(tr) - 1, X.shape[1]), random_state=0).fit(Ztr)
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
        m.fit(p.transform(Ztr), y[tr])
        Zall = p.transform(sc.transform(X))
        contrib = np.abs(m.coef_[0]) * Zall.std(0)
        tot = contrib.sum()
        for j in range(4):
            cs = {k: sp(Zall[:, j], v) for k, v in ctrl.items()}
            bk = max(cs, key=lambda k: abs(cs[k]))
            say("%-5d %-7s %-6d %9.4f %10.3f %11.3f %s"
                % (fi, "(%d,%g)" % (l, C), j, float(p.explained_variance_ratio_[j]),
                   float(m.coef_[0][j]), float(contrib[j] / tot), "%s %+.3f" % (bk, cs[bk])))
            comp_rec.append(dict(fold=fi, layer=int(l), comp=j,
                                 evr=float(p.explained_variance_ratio_[j]),
                                 coef=float(m.coef_[0][j]),
                                 contrib_share=float(contrib[j] / tot),
                                 ctrl={k: (None if np.isnan(v) else float(v))
                                       for k, v in cs.items()},
                                 auc_comp=float(auc_of(y, Zall[:, j]))))
        #  원 공간 성분 방향 (스케일 되돌림) — 폴드 간 비교용
        comp_vecs[fi] = (int(l), np.stack([p.components_[j] / sc.scale_ for j in range(4)]))
    say()
    say("상위 4성분이 결정 점수에 기여하는 비중 합: %s"
        % ["%.3f" % sum(r["contrib_share"] for r in comp_rec if r["fold"] == f)
           for f in range(len(plan["outer"]))])
    say("성분별 단독 AUC(라벨) — 분산 1위가 예측 1위가 아님을 보려고:")
    for f in range(len(plan["outer"])):
        rr = [r for r in comp_rec if r["fold"] == f]
        say("  폴드 %d: %s" % (f, " ".join("c%d %.3f" % (r["comp"], r["auc_comp"]) for r in rr)))
    say()
    say("폴드 간 성분 방향 안정성 (**같은 층만** 비교):")
    fl = [fi for fi in comp_vecs if comp_vecs[fi][0] == LAYER]
    for a in range(len(fl)):
        for b2 in range(a + 1, len(fl)):
            A, B = comp_vecs[fl[a]][1], comp_vecs[fl[b2]][1]
            cc = [abs(float(np.dot(A[j], B[j]) / (np.linalg.norm(A[j]) * np.linalg.norm(B[j]))))
                  for j in range(4)]
            say("  폴드 %d vs %d: |cos| c0 %.3f · c1 %.3f · c2 %.3f · c3 %.3f"
                % (fl[a], fl[b2], *cc))
    say()
    say("-> 설명분산이 큰 성분이 LR 기여도 1위가 아니면 '분산 큰 방향 != 예측 방향' 이다.")
    say("   성분 몇 개의 상위/하위 문제로 의미를 만들지 않는다(그건 n=30 에서 이야기 짓기다).")
    say()

    # ───────── 섹션 2 ─────────
    say("## 2. 프롬프트만으로 가르나 — **따로 적합한** 프로브 (같은 외부 폴드)")
    say()
    Hp = zv["hl%d" % LAYER].astype(np.float64)      # 마지막 입력 토큰
    Hm = zv["h%d" % LAYER].astype(np.float64)       # 본문 평균
    s_last, pk1 = oof(Hp, y, plan)
    s_mean, pk2 = oof(Hm, y, plan)
    s_last_f, _ = oof(Hp, y, plan, Cfix=0.03)
    say("%-34s %9s %9s %s" % ("표현 (층 14, 프롬프트만)", "AUC", "순위상관", "폴드별 C"))
    say("-" * 84)
    say("%-34s %9.4f %9s %s" % ("마지막 입력 토큰 (hl14)", auc_of(y, s_last),
                                "%+.3f" % sp(s_last, frozen), pk1))
    say("%-34s %9.4f %9s %s" % ("본문 토큰 평균 (h14)", auc_of(y, s_mean),
                                "%+.3f" % sp(s_mean, frozen), pk2))
    say("%-34s %9.4f %9s %s" % ("마지막 토큰 · C=0.03 고정(민감도)", auc_of(y, s_last_f),
                                "%+.3f" % sp(s_last_f, frozen), "고정"))
    say("%-34s %9.4f %9s %s" % ("**풀이 창 2048 (고정 프로브)**", auc_of(y, frozen), "—", picks))
    say()
    say("음성 사례 4건의 순위 변화 (1=가장 spurious 쪽):")
    def rank(s):
        return {int(pid[i]): int(np.where(np.argsort(s) == i)[0][0]) + 1
                for i in range(len(y))}
    r_fr, r_pr = rank(frozen), rank(s_last)
    say("  %-8s %-14s %-14s %s" % ("pidx", "풀이 창 순위", "프롬프트 순위", "이동"))
    for i in np.where(y == 0)[0]:
        p = int(pid[i])
        say("  %-8d %-14d %-14d %+d" % (p, r_fr[p], r_pr[p], r_pr[p] - r_fr[p]))
    say()
    say("-> **점수 크기를 서로 비교하지 않는다**(독립 적합이므로). 비교하는 것은 AUC·순위다.")
    say()

    # ───────── 섹션 3 ─────────
    say("## 3. 원본 vs rename 대조 (has_var==1 행만)")
    say()
    msk = hv == 1
    Vp = zv["vl%d" % LAYER].astype(np.float64)
    Vm = zv["v%d" % LAYER].astype(np.float64)
    dl = np.linalg.norm(Vp - Hp, axis=1)
    dm = np.linalg.norm(Vm - Hm, axis=1)
    cosl = np.array([float(np.dot(Hp[i], Vp[i])
                           / (np.linalg.norm(Hp[i]) * np.linalg.norm(Vp[i])))
                     for i in range(len(y))])
    nsym = np.array([float(n_sym(t)) for t in probs])
    from transformers import AutoTokenizer
    from variants_official import official_variants
    tok = AutoTokenizer.from_pretrained(MODEL)
    dtok = np.full(len(y), np.nan)
    for i, t in enumerate(probs):
        rn = dict(official_variants(t, seed=int(pid[i]))).get("rename")
        if rn:
            dtok[i] = (len(tok(rn, add_special_tokens=False)["input_ids"])
                       - len(tok(t, add_special_tokens=False)["input_ids"]))
    say("  rename 가능 %d행 · 토큰수 변화 |Δtok| 중앙 %.1f (0 이면 토큰화가 안 바뀜)"
        % (int(msk.sum()), float(np.nanmedian(np.abs(dtok[msk])))))
    say("  표현 이동: 마지막토큰 ||Δ|| 중앙 %.2f · cos 중앙 %.4f · 본문평균 ||Δ|| 중앙 %.2f"
        % (float(np.median(dl[msk])), float(np.median(cosl[msk])), float(np.median(dm[msk]))))
    say()
    broke = msk & (drop >= 0.25)
    held = msk & (drop <= 0.10)
    say("  무너진 rename %d행 vs 버틴 rename %d행 (중간대역 %d행 제외)"
        % (int(broke.sum()), int(held.sum()), int(msk.sum() - broke.sum() - held.sum())))
    say()
    say("%-28s %12s %12s %10s" % ("지표", "무너짐 중앙", "버팀 중앙", "AUC(무너짐)"))
    say("-" * 70)
    for nm, v in [("마지막토큰 ||Δ||", dl), ("본문평균 ||Δ||", dm),
                  ("1−cos(마지막토큰)", 1 - cosl), ("n_sym (바뀐 문자수)", nsym),
                  ("|Δ 토큰수|", np.abs(dtok))]:
        if broke.sum() < 2 or held.sum() < 2:
            continue
        yy = np.concatenate([np.zeros(int(broke.sum())), np.ones(int(held.sum()))])
        ss = np.concatenate([v[broke], v[held]])
        a = auc_of(yy.astype(int), -ss) if not np.any(np.isnan(ss)) else float("nan")
        say("%-28s %12.3f %12.3f %10s"
            % (nm, float(np.nanmedian(v[broke])), float(np.nanmedian(v[held])),
               "%.3f" % a if not np.isnan(a) else "-"))
    say()
    #  프롬프트 공간 프로브 방향 투영 변화 (종류 일치) + 고정 방향 (종류 불일치, 표시)
    wz = np.load(WVEC, allow_pickle=True)
    wf = wz["w_descriptive"].astype(np.float64)
    say("투영 변화:")
    say("  (a) **종류 일치** — 프롬프트 공간에서 폴드별로 적합한 방향에 투영한 Δ")
    dproj = np.zeros(len(y))
    for fi, (tr, te) in enumerate(plan["outer"]):
        sc = StandardScaler().fit(Hp[tr])
        Ztr = sc.transform(Hp[tr])
        p = PCA(n_components=min(NPC, len(tr) - 1, Hp.shape[1]), random_state=0).fit(Ztr)
        m = LogisticRegression(C=pk1[fi], class_weight="balanced",
                               max_iter=5000).fit(p.transform(Ztr), y[tr])
        f = lambda V: m.decision_function(p.transform(sc.transform(V)))
        dproj[te] = f(Vp[te]) - f(Hp[te])
    say("      Δ 중앙 무너짐 %+.3f vs 버팀 %+.3f · |Δ| AUC(무너짐) %s"
        % (float(np.median(dproj[broke])) if broke.sum() else float("nan"),
           float(np.median(dproj[held])) if held.sum() else float("nan"),
           "%.3f" % auc_of(np.concatenate([np.zeros(int(broke.sum())),
                                           np.ones(int(held.sum()))]).astype(int),
                           -np.concatenate([np.abs(dproj[broke]), np.abs(dproj[held])]))
           if broke.sum() >= 2 and held.sum() >= 2 else "-"))
    pf0 = Hp @ wf
    pf1 = Vp @ wf
    say("  (b) **종류 불일치(표시)** — 풀이 창 고정 방향을 프롬프트 벡터에 투영")
    say("      Δ 중앙 무너짐 %+.3f vs 버팀 %+.3f  <- 공간이 달라 해석에 쓰지 않는다"
        % (float(np.median((pf1 - pf0)[broke])) if broke.sum() else float("nan"),
           float(np.median((pf1 - pf0)[held])) if held.sum() else float("nan")))
    say()
    say("-> 큰 임베딩 이동을 robustness 기제로 읽지 않는다. 읽는 것은 **무너짐과의 연관**이다.")
    say()

    # ───────── 섹션 4 ─────────
    say("## 4. 반복 완성 — `_samp.npz` 로 무엇을 가를 수 있나")
    say()
    zs = np.load(SAMP, allow_pickle=True)
    say("  키: %s" % sorted(zs.keys()))
    stok = np.asarray(zs["samp_tok"]).astype(float)
    nok = np.asarray(zs["n_ok"]).astype(int)
    say("  `h{l}` = 4샘플 **평균** · `v{l}` = **성분별 분산** · `vmean{l}` = 분산 평균(스칼라)")
    say("  `samp_tok` (30,4) = 샘플별 토큰 수 · `n_ok` = 쓸 수 있던 샘플 수 (중앙 %d)"
        % int(np.median(nok)))
    say()
    say("**추론할 수 없는 것을 먼저 적는다**: 샘플**별** 벡터가 없다. 따라서")
    say("  * 완성별 프로브 점수를 계산할 수 없다")
    say("  * 투영 방향의 참 분산 w^T Σ w 를 계산할 수 없다(성분별 분산은 Σ 의 **대각만**)")
    say("  -> 아래 `대각 근사` 는 **참 분산이 아니다**. 오프대각이 양이면 과소, 음이면 과대다.")
    say()
    vdiag = zs["v%d" % LAYER].astype(np.float64)
    pv = vdiag @ (wf ** 2)                       # 대각 근사: Σ_j w_j² var_j
    say("  대각 근사 투영분산 AUC(라벨) = **%.4f** · robust 중앙 %.3g vs spurious %.3g"
        % (auc_of(y, -pv), float(np.median(pv[y == 1])), float(np.median(pv[y == 0]))))
    say("  샘플 토큰수 퍼짐(최대−최소) AUC(라벨) = %.4f · ρ(퍼짐, 대각근사) = %+.3f"
        % (auc_of(y, -(stok.max(1) - stok.min(1))),
           sp(stok.max(1) - stok.min(1), pv)))
    say("  ρ(대각 근사, log 단어수) = %+.3f · 길이잔차 AUC = %.4f"
        % (sp(pv, ctrl["log_words"]), auc_of(y, -resid(pv, ctrl["log_words"]))))
    say()
    say("  **문제 간 vs 궤적 간 분해**: 궤적 **하나하나**로는 엄밀한 분해가 불가능하다")
    say("  (대각 근사뿐). 그러나 **궤적 집합 둘**은 비교할 수 있다 — 아래.")
    say()
    say("## 4b. 궤적 집합 둘 — greedy(T=0) 1개 vs 샘플(T=1.0) 4개 평균")
    say()
    say("같은 30문제·같은 층 14·같은 창 2048·같은 풀링인데 **궤적이 다르다**.")
    say("`_samp.npz` 는 T=1.0 · top_k 40 · 4샘플 평균(#SAMP-FEAT), `gen2048` 은 greedy 1개.")
    Hs = zs["h%d" % LAYER].astype(np.float64)
    Hg = feats[LAYER].astype(np.float64)
    s_samp, pk3 = oof(Hs, y, plan)
    say("  고정 폴드에서 다시 적합: greedy AUC **%.4f** vs 샘플평균 AUC **%.4f**"
        % (auc_of(y, oof(Hg, y, plan)[0]), auc_of(y, s_samp)))
    #  같은 방향(기술용 w)에 둘을 투영해 **같은 좌표**에서 비교한다
    pg, ps = Hg @ wf, Hs @ wf
    say("  같은 기술용 방향 w 에 투영: ρ(greedy, 샘플평균) = **%+.4f** · 피어슨 %+.4f"
        % (sp(pg, ps), float(np.corrcoef(pg, ps)[0, 1])))
    say("  두 벡터 차이의 크기: ||Δ|| 중앙 %.2f vs 문제 간 ||·|| 퍼짐(표준편차) %.2f"
        % (float(np.median(np.linalg.norm(Hs - Hg, axis=1))),
           float(np.std(np.linalg.norm(Hg - Hg.mean(0), axis=1)))))
    vb = float(np.var((pg + ps) / 2.0))
    vw = float(np.mean(((pg - ps) / 2.0) ** 2))
    say("  투영값의 **집합 간**(궤적) 분산 %.3f vs **문제 간** 분산 %.3f -> 문제 간이 **%.1f배**"
        % (vw, vb, vb / max(1e-12, vw)))
    say()
    say("-> ρ 가 1 에 가깝고 문제 간 분산이 압도하면 점수는 **문제가 정한다**(궤적이 아니라).")
    say("   한계: '궤적 집합' 단위 비교다. 궤적 **하나하나**의 분산은 샘플별 벡터가 없어 못 잰다.")
    say("   또 두 집합은 **디코딩 설정도 다르다**(T=0 vs T=1.0) — 궤적 차이와 설정 차이가 섞인다.")

    J = dict(integrity=dict(ok=[[n, bool(v)] for n, v in ok], has_var=int(hv.sum())),
             components=comp_rec,
             prompt=dict(auc_last=float(auc_of(y, s_last)), auc_mean=float(auc_of(y, s_mean)),
                         auc_last_fixedC=float(auc_of(y, s_last_f)),
                         rho_last_frozen=sp(s_last, frozen), auc_frozen=float(auc_of(y, frozen)),
                         picks_last=pk1, picks_mean=pk2),
             rename=dict(n=int(msk.sum()), n_broke=int(broke.sum()), n_held=int(held.sum()),
                         d_last_med=float(np.median(dl[msk])),
                         cos_last_med=float(np.median(cosl[msk]))),
             samp=dict(auc_diag=float(auc_of(y, -pv)),
                       auc_tok_spread=float(auc_of(y, -(stok.max(1) - stok.min(1))))))
    (AUD / "prompt_rename.json").write_text(json.dumps(J, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    (AUD / "prompt_rename.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "prompt_rename.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
