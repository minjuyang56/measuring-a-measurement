"""HDC binding/bundling vs PCA — **평균 풀링이 버린 정보가 있나**를 센다. CPU 전용 · GPU 0 · $0.

목표는 AUC 최대화가 **아니다**. 표현 방식이 정보를 보존하는지다.

### 설계 전에 못 박는 수학 (이 실험의 해석이 여기서 정해진다)
role 을 ±1 벡터 r_s 로 두고 bind 를 원소곱, bundle 을 합으로 하면

    bundle(x) = Σ_s r_s ⊙ x_s

이것은 **연결 벡터 (x_1,…,x_16) ∈ R^(16·3584) 의 고정 선형 사상**이다(3584차원으로 압축).
따라서:
  * C(binding) 는 **원리상 D-concat 보다 정보를 더 가질 수 없다.**
  * 모든 role 을 **같게** 두면 bundle = r ⊙ (16·평균) → 표준화 후 **평균과 동일**해야 한다(관문).
  * 따라서 "평균이 버린 정보가 있나" 의 **결정적 검정은 concat vs 평균**이고,
    C 는 그 정보를 **무작위 압축으로도 건질 수 있나**를 묻는 2차 질문이다.
  * role 을 **전 문제에 같은 순열**로 바꾸는 것은 좌표 변경에 가까워 성능이 같아야 한다.
    **문제마다 다른 순열**은 위치↔role 대응을 깨뜨려 정보를 파괴한다. 둘을 따로 둔다.

### 사전 지정 (결과 보기 전 고정)
* 층은 **14 하나로 고정**한다 — HDC 팔에 층 탐색이라는 추가 자유도를 주지 않기 위해서다.
  기준선도 같은 조건(층 14 고정)으로 다시 내서 맞대고, 원래 기준선(층 폴드내 CV)도 같이 적는다.
* 분류기 계열 동일: StandardScaler → (PCA min(24, n_tr−1, D)) → ℓ2 로지스틱, C 는 폴드 내부 CV.
* B 의 투영 차원 D ∈ {24, 256, 1024} · 시드 {0,1,2}
* C 의 정규화 ∈ {none, l2} · 시드 {0,1,2,3,4}
* **시드 중 최고를 고르지 않는다** — 평균 ± 표준편차로 보고한다.
* 폴드는 기존 문제 단위 폴드를 그대로 쓴다. 모든 전처리는 **학습분에서만** 적합한다.

실행: .venv/Scripts/python.exe audit/probe_mechanism/hdc.py
출력: hdc.txt · hdc.json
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

from probe_final_eval import CS, NPC, auc_of, make_plan, nested_scores   # noqa: E402

NPZ = RES / "probe/Skywork-OR1-Math-7B_gen2048.npz"
SEG = RES / "probe/Skywork-OR1-Math-7B_gen2048_seg.npz"
ORG = RES / "probe/Skywork-OR1-Math-7B_org33.npz"
PRED = ROOT / "audit/skywork_auc/skywork_auc_predictions.csv"
LAYER, NSEG = 14, 16
SEEDS_B, SEEDS_C = [0, 1, 2], [0, 1, 2, 3, 4]
DS_B = [24, 256, 1024]


def pairs(y, s):
    """양성-음성 쌍의 정렬 수를 그대로 돌려준다 (104쌍)."""
    pos = np.where(np.asarray(y) == 1)[0]
    neg = np.where(np.asarray(y) == 0)[0]
    c = t = 0
    for i in pos:
        for j in neg:
            if s[i] > s[j]:
                c += 1
            elif s[i] == s[j]:
                t += 1
    n = len(pos) * len(neg)
    return c, t, n - c - t, n


def oof(X, y, plan, use_pca=True):
    """고정 폴드 위에서 폴드 밖 점수. 전처리는 학습분에서만. C 는 폴드 내부 CV."""
    s = np.zeros(len(y))
    for fi, (tr, te) in enumerate(plan["outer"]):
        inner = plan["inner"][fi]
        sc = StandardScaler().fit(X[tr])
        Ztr, Zte = sc.transform(X[tr]), sc.transform(X[te])
        if use_pca and X.shape[1] > NPC:
            p = PCA(n_components=min(NPC, len(tr) - 1, X.shape[1]), random_state=0).fit(Ztr)
            Ztr, Zte = p.transform(Ztr), p.transform(Zte)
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
        m = LogisticRegression(C=bC, class_weight="balanced", max_iter=5000).fit(Ztr, y[tr])
        s[te] = m.decision_function(Zte)
    return s


def boot(y, s, reps=2000, seed=0):
    """문제 단위 부트스트랩 — 창/쌍을 독립 표본으로 다루지 않는다."""
    rng = np.random.default_rng(seed)
    n, out = len(y), []
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        if len(set(y[idx].tolist())) < 2:
            continue
        out.append(auc_of(y[idx], s[idx]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    L, J = [], {}

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("HDC binding/bundling vs PCA — 평균 풀링이 버린 정보가 있나 (Skywork 30행)")
    say("=" * 104)
    say("CPU 전용 · GPU 0 · $0 · **기존 30문제 결과는 전부 탐색(exploratory)이다**")
    say()

    z = np.load(NPZ, allow_pickle=True)
    k8 = np.asarray(z["gen_k"]).astype(int) == 8
    y = np.asarray(z["y"]).astype(int)[k8]
    layers = [int(v) for v in z["layers"]]
    feats = {l: z["h%d" % l][k8] for l in layers}
    H = feats[LAYER].astype(np.float64)
    S = np.load(SEG, allow_pickle=True)["seg%d" % LAYER].astype(np.float64)
    ntok = np.asarray(np.load(SEG, allow_pickle=True)["n_tok"]).astype(int)
    rows = list(csv.DictReader(PRED.open(encoding="utf-8")))
    frozen = np.array([float(r["oof_score"]) for r in rows])
    n, d = H.shape

    plan = make_plan(feats, y, layers, 5, 0)
    mine, picks = nested_scores(y, layers, plan)
    g = float(np.max(np.abs(mine - frozen)))
    say("## 관문 0 — 원래 기준선을 **먼저 정확히 재현**한다")
    say("재현 최대절대차 **%.2e** · AUC **%.4f** · 폴드별 (층,C) %s" % (g, auc_of(y, frozen), picks))
    if g > 1e-6:
        say("재현 실패. 숫자를 내지 않고 멈춘다.")
        (AUD / "hdc.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        return 1
    say()

    #  구간 길이 가중 (평균 복원에 필요)
    W = np.zeros((n, NSEG))
    for i, v in enumerate(ntok):
        ln = np.array([len(b) for b in np.array_split(np.arange(int(min(2048, v))), NSEG)], float)
        W[i] = ln / ln.sum()

    results = {}

    def add(name, X, note="", use_pca=True):
        s = oof(X, y, plan, use_pca=use_pca)
        c, t, dsc, tot = pairs(y, s)
        lo, hi = boot(y, s)
        results[name] = dict(auc=float(auc_of(y, s)), conc=c, tie=t, disc=dsc, tot=tot,
                             ci=[lo, hi], dim=int(X.shape[1]), note=note)
        return results[name]

    say("## A·D — 표현별 폴드 밖 AUC (층 14 고정)")
    say()
    say("%-30s %6s %9s %16s %18s"
        % ("표현", "차원", "AUC", "쌍 정렬 (일치/동점/역)", "문제단위 부트스트랩 95%"))
    say("-" * 104)

    def show(name):
        r = results[name]
        say("%-30s %6d %9.4f %16s %18s"
            % (name, r["dim"], r["auc"], "%d/%d/%d" % (r["conc"], r["tie"], r["disc"]),
               "[%.3f, %.3f]" % (r["ci"][0], r["ci"][1])))

    add("A 평균+PCA (층14 고정)", H)
    show("A 평균+PCA (층14 고정)")
    #  저장된 창 평균 대신 구간 가중합으로 복원한 평균 — 구간 데이터만으로 A 를 재현하는지 확인
    Hrec = np.einsum("ns,nsd->nd", W, S)
    add("D 구간 가중합=평균 (대조)", Hrec)
    show("D 구간 가중합=평균 (대조)")
    #  순수 비가중 구간 평균 (unbound segment mean)
    add("D 구간 단순평균 (비결합)", S.mean(1))
    show("D 구간 단순평균 (비결합)")
    #  연결 — **정보 상한**
    add("D 연결 concat (정보 상한)", S.reshape(n, -1))
    show("D 연결 concat (정보 상한)")
    say()
    say("-> `연결` 이 `평균` 을 못 넘으면 **구간 위치에 평균이 버린 정보가 없다**는 뜻이고,")
    say("   그러면 어떤 HDC 결합도 그 정보를 되살릴 수 없다(C 는 연결의 선형 압축이므로).")
    say()

    say("## B — 평균 풀링 + 고정 무작위 투영 (PCA 자리를 바꿔 본다)")
    say()
    say("%-10s %8s %9s %9s %s" % ("D", "시드수", "AUC 평균", "AUC 표준편차", "시드별 AUC"))
    say("-" * 72)
    Bres = {}
    for D in DS_B:
        aa = []
        for sd in SEEDS_B:
            rg = np.random.default_rng(1000 + sd)
            R = rg.standard_normal((d, D)) / np.sqrt(D)
            r = add("B D=%d s%d" % (D, sd), H @ R, use_pca=False)
            aa.append(r["auc"])
        Bres[D] = aa
        say("%-10d %8d %9.4f %9.4f %s"
            % (D, len(aa), float(np.mean(aa)), float(np.std(aa)),
               " ".join("%.4f" % v for v in aa)))
    say()
    say("-> **시드 중 최고를 고르지 않는다.** 평균±표준편차가 보고값이다.")
    say()

    say("## C — 구간별 HDC binding + bundling (±1 role, 원소곱, 합)")
    say()
    say("%-26s %8s %9s %9s %s" % ("설정", "시드수", "AUC 평균", "표준편차", "시드별 AUC"))
    say("-" * 76)

    def bundle(roles, order=None, per_problem=False, seed=0):
        """order: 길이 16 순열(전 문제 공통). per_problem: 문제마다 독립 순열."""
        out = np.zeros((n, d))
        rg = np.random.default_rng(90000 + seed)
        for i in range(n):
            if per_problem:
                idx = rg.permutation(NSEG)
            elif order is not None:
                idx = order
            else:
                idx = np.arange(NSEG)
            out[i] = sum(roles[idx[s]] * S[i, s] for s in range(NSEG))
        return out

    Cres = {}
    for norm in ["none", "l2"]:
        aa = []
        for sd in SEEDS_C:
            rg = np.random.default_rng(2000 + sd)
            roles = rg.choice([-1.0, 1.0], size=(NSEG, d))
            X = bundle(roles)
            if norm == "l2":
                X = X / np.maximum(1e-12, np.linalg.norm(X, axis=1, keepdims=True))
            r = add("C bind norm=%s s%d" % (norm, sd), X)
            aa.append(r["auc"])
        Cres[norm] = aa
        say("%-26s %8d %9.4f %9.4f %s"
            % ("C binding norm=%s" % norm, len(aa), float(np.mean(aa)), float(np.std(aa)),
               " ".join("%.4f" % v for v in aa)))
    say()

    say("## D — 음성 대조군 (role 구조를 망가뜨린다)")
    say()
    say("%-34s %8s %9s %9s" % ("대조군", "시드수", "AUC 평균", "표준편차"))
    say("-" * 66)
    Dres = {}
    #  (1) 모든 구간에 같은 role → 평균과 동일해야 한다 (관문)
    aa = []
    for sd in SEEDS_C:
        rg = np.random.default_rng(2000 + sd)
        one = rg.choice([-1.0, 1.0], size=(d,))
        X = np.stack([sum(one * S[i, s] for s in range(NSEG)) for i in range(n)])
        aa.append(add("D same-role s%d" % sd, X)["auc"])
    Dres["same_role"] = aa
    say("%-34s %8d %9.4f %9.4f" % ("role 전부 동일 (=평균 관문)", len(aa),
                                   float(np.mean(aa)), float(np.std(aa))))
    #  (2) 전 문제 공통 순열 → 좌표 변경 → C 와 같아야 한다
    aa = []
    for sd in SEEDS_C:
        rg = np.random.default_rng(2000 + sd)
        roles = rg.choice([-1.0, 1.0], size=(NSEG, d))
        order = np.random.default_rng(3000 + sd).permutation(NSEG)
        aa.append(add("D globalperm s%d" % sd, bundle(roles, order=order))["auc"])
    Dres["global_perm"] = aa
    say("%-34s %8d %9.4f %9.4f" % ("role→구간 **전역** 재배치", len(aa),
                                   float(np.mean(aa)), float(np.std(aa))))
    #  (3) 문제마다 독립 순열 → 정렬 파괴
    aa = []
    for sd in SEEDS_C:
        rg = np.random.default_rng(2000 + sd)
        roles = rg.choice([-1.0, 1.0], size=(NSEG, d))
        aa.append(add("D perprob s%d" % sd,
                      bundle(roles, per_problem=True, seed=sd))["auc"])
    Dres["per_problem_shuffle"] = aa
    say("%-34s %8d %9.4f %9.4f" % ("role→구간 **문제별** 섞기", len(aa),
                                   float(np.mean(aa)), float(np.std(aa))))
    say()
    say("-> '전역 재배치' 는 좌표 변경에 가까워 C 와 **같아야** 한다. '문제별 섞기' 가")
    say("   C 보다 **나빠지면** 위치↔role 대응이 쓰이고 있다는 뜻이고, **같으면** 안 쓰이고 있다.")
    say()

    say("## 분석 1~5 에 대한 답")
    say()
    a_base = results["A 평균+PCA (층14 고정)"]["auc"]
    a_cat = results["D 연결 concat (정보 상한)"]["auc"]
    a_mean = results["D 구간 단순평균 (비결합)"]["auc"]
    say("**1. 고정 무작위 투영이 같은 평균 입력에서 PCA 를 따라오나**")
    say("   A(PCA) %.4f vs B 평균 %s"
        % (a_base, " · ".join("D=%d %.4f" % (D, float(np.mean(v))) for D, v in Bres.items())))
    say()
    say("**2. 구간 결합이 평균에 없는 예측 정보를 보존하나**")
    say("   평균 %.4f · **연결(정보 상한) %.4f** · C binding %.4f(none)/%.4f(l2)"
        % (a_mean, a_cat, float(np.mean(Cres["none"])), float(np.mean(Cres["l2"]))))
    say("   연결이 평균보다 높지 않으면 **보존할 정보가 애초에 없다**.")
    say()
    say("**3. 올바른 시간 순서가 필요한가**")
    say("   C %.4f · 전역 재배치 %.4f · 문제별 섞기 %.4f"
        % (float(np.mean(Cres["none"])), float(np.mean(Dres["global_perm"])),
           float(np.mean(Dres["per_problem_shuffle"]))))
    say()
    say("**4. 차원·시드·정규화 민감도**")
    say("   B 시드 표준편차 %s · C 시드 표준편차 none %.4f / l2 %.4f"
        % (" ".join("D=%d %.4f" % (D, float(np.std(v))) for D, v in Bres.items()),
           float(np.std(Cres["none"])), float(np.std(Cres["l2"]))))
    say()
    say("**5. 처음 보는 문제에서 살아남나**")
    say("   공식 33문제로 전이하려면 **그 문제들의 구간 벡터**가 필요하다.")
    zo = np.load(ORG, allow_pickle=True)
    say("   `org33.npz` 키 %s -> 창 2048 **평균만** 있고 구간이 없다."
        % sorted(zo.keys()))
    say("   -> **B(평균 기반)는 전이 가능 · C(구간 결합)는 전이 불가.** 구간 재추출이 필요하고")
    say("      그건 로컬 forward(Skywork 행당 약 4초 실측)로 $0 이지만 **승인 없이 돌리지 않는다**.")
    say("      (이 절의 모든 숫자는 같은 30문제 위이므로 **탐색**이고 확증이 아니다.)")
    say()
    say("## 해석 금지선")
    say("HDC 의 AUC 가 더 높다고 해서 **의미 기제를 찾은 것이 아니다**. C 는 연결 벡터의")
    say("고정 무작위 선형 압축이고, 거기서 오는 차이는 **표현·규제 효과**다.")

    J = dict(gate=g, baseline_auc=float(auc_of(y, frozen)), layer=LAYER,
             results=results, B=Bres, C=Cres, D=Dres)
    (AUD / "hdc.json").write_text(json.dumps(J, ensure_ascii=False, indent=1), encoding="utf-8")
    (AUD / "hdc.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "hdc.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
