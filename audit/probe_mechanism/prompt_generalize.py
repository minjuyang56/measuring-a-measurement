"""프롬프트 전용 프로브의 **일반화 검정** — 두 검정을 섞지 않는다. CPU 전용 · GPU 0 · $0.

### 가용성 결론 (먼저 적는다 — 이게 설계를 바꿨다)
* 프롬프트 **마지막 입력 토큰** `hl{l}` 은 **`own_k8_var.npz` 에만** 있다 = 원본 30문제뿐.
  -> **0.8846 을 낸 그 프로브의 동결 전이는 새 추출 없이 불가능하다.**
* 전이 가능한 것은 프롬프트 **본문 토큰 평균** `h{l}` 이고 발견셋에서 **0.8654** 였다.
  그래서 이 검정의 주 표현은 **본문 평균**이다. 바뀐 것을 숨기지 않는다.
* 풀이-창(추론 기반) 고정 프로브는 새 슬라이스의 **구간/창 벡터가 없어** 전이 불가.

### 슬라이스 — 텍스트로 겹침을 확인했다 (pidx 는 풀 크기에 따라 다른 문제를 가리켜 못 믿는다)
| 후보 | 행 | 원본과 겹침 | 쓸 수 있는 것 |
|---|---|---|---|
| `own_v2.npz` (k=4 자체 라벨) | 88 (고유 69) | **45행** | **겹치지 않는 고유 39문제** (robust 26 / spurious 13) |
| `r5screen.npz` | 40 | 30 | 10문제 · spurious **2** -> 판정 불가, 제외 |
| `official_v2.npz` | 33 | **0** | 33문제 — **주최측 라벨 프로토콜**(다른 정의) -> 따로 보고 |

### 사전 지정 설정 (발견셋에서만 유도 · 결과 보고 바꾸지 않는다)
층 **14** · StandardScaler -> PCA 24 -> ℓ2 로지스틱 `class_weight="balanced"` ·
**C = 0.003** (발견셋 `h14` 폴드 선택 [0.003, 0.1, 0.003, 0.003] 의 최빈값) · 점수 큼 = robust.
**새 슬라이스의 외부 폴드 성능으로 어떤 설정도 고치지 않는다.**

### 두 검정을 분리한다
1. **동결 전이**: 발견 30문제로 적합 -> scaler·PCA·LR **전부 동결** -> 손대지 않은 새 문제에 적용.
2. **독립 재현성**: 새 슬라이스 **안에서** 문제 단위 CV 로 새로 적합(설정은 위 사전 지정 고정).
두 숫자는 **다른 질문에 답한다** — 섞어 쓰지 않는다.

### 라벨 프로토콜 (반드시 같이 읽을 것)
발견셋은 **k=8**, 새 슬라이스는 **k=4** 다. Amendment 2 가 k=4 를 민감도로 내린 이유가
해상도(`max_drop` 격자 0.25 vs 0.125)다. 즉 **라벨 정의는 같고 해상도가 다르다.**

실행: .venv/Scripts/python.exe audit/probe_mechanism/prompt_generalize.py
출력: prompt_generalize.txt · prompt_generalize.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
AUD = Path(__file__).resolve().parent
RES = ROOT / "experiments/results"
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "solutions" / "h15A"))

from probe_final_eval import NPC, auc_of, resid          # noqa: E402
from h15_lib import n_sym                                # noqa: E402

P = RES / "probe"
DISC = P / "Skywork-OR1-Math-7B_gen2048.npz"
NEW = P / "Skywork-OR1-Math-7B_own_v2.npz"
OFF = P / "Skywork-OR1-Math-7B_official_v2.npz"
MERGED = RES / "genlab/skywork_labels_merged.json"
WVEC = AUD / "direction_w.npz"
LAYER, CFIX = 14, 0.003


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 4 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(np.argsort(np.argsort(a)).astype(float),
                             np.argsort(np.argsort(b)).astype(float))[0, 1])


def fit_frozen(X, y, C=CFIX):
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    pca = PCA(n_components=min(NPC, len(y) - 1, X.shape[1]), random_state=0).fit(Z)
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(pca.transform(Z), y)
    return lambda V: m.decision_function(pca.transform(sc.transform(np.asarray(V, np.float32))))


def cv_within(X, y, C=CFIX, seed=0):
    kmin = int(min(np.bincount(y)))
    nf = min(5, max(2, kmin))
    s = np.zeros(len(y))
    for tr, te in StratifiedKFold(nf, shuffle=True, random_state=seed).split(X, y):
        f = fit_frozen(X[tr], y[tr], C)
        s[te] = f(X[te])
    return s, nf


def boot(y, s, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    o = []
    for _ in range(reps):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i].tolist())) > 1:
            o.append(auc_of(y[i], s[i]))
    return float(np.percentile(o, 2.5)), float(np.percentile(o, 97.5))


def pairs(y, s):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    c = t = 0
    for i in pos:
        for j in neg:
            if s[i] > s[j]:
                c += 1
            elif s[i] == s[j]:
                t += 1
    n = len(pos) * len(neg)
    return c, t, n - c - t, n


def main():
    L, J = [], {}

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("프롬프트 전용 프로브의 일반화 검정 (Skywork · 층 14 · C=0.003 사전 고정)")
    say("=" * 100)
    say("CPU 전용 · GPU 0 · $0 · 원본 수정 없음")
    say()

    # ── 가용성·겹침 ──
    say("## 0. 가용성과 겹침 — 텍스트로 확인")
    say()
    zd = np.load(DISC, allow_pickle=True)
    k8 = np.asarray(zd["gen_k"]).astype(int) == 8
    yd = np.asarray(zd["y"]).astype(int)[k8]
    pd_ = [norm(t) for t in np.asarray(zd["problems"])[k8]]
    base = set(pd_)
    say("  발견셋(off40 k=8): %d문제 (robust %d / spurious %d)"
        % (len(yd), int(yd.sum()), int((1 - yd).sum())))
    zv = np.load(P / "Skywork-OR1-Math-7B_own_k8_var.npz", allow_pickle=True)
    say("  프롬프트 **마지막 토큰** `hl14`: `own_k8_var.npz` 에만 있음(%s) -> **전이 불가**"
        % ("있음" if "hl14" in set(zv.keys()) else "없음"))
    say("  -> 주 표현을 프롬프트 **본문 평균** `h14` 로 바꿨다 (발견셋 0.8654)")
    say()
    zn = np.load(NEW, allow_pickle=True)
    pn = [norm(t) for t in np.asarray(zn["problems"])]
    yn_all = np.asarray(zn["y"]).astype(int)
    seen, keep = set(), []
    for i, t in enumerate(pn):
        if t in base or t in seen:
            continue
        seen.add(t)
        keep.append(i)
    keep = np.array(keep)
    yn = yn_all[keep]
    say("  새 슬라이스 `own_v2`(k=%s): 88행 · 고유 %d · 원본과 겹침 %d행"
        % (sorted(set(np.asarray(zn['gen_k']).astype(int).tolist())), len(set(pn)),
           sum(1 for t in pn if t in base)))
    say("  -> **겹치지 않는 고유 %d문제** (robust %d / spurious %d) · 중복·겹침 전부 제외"
        % (len(keep), int(yn.sum()), int((1 - yn).sum())))
    say("  r5screen 은 겹치지 않는 것이 10문제·spurious 2 라 **제외**(판정 불가)")
    say()
    say("  **라벨 프로토콜**: 발견 k=8 vs 새 슬라이스 **k=4** — 정의는 같고 해상도가 다르다")
    say("  (`max_drop` 격자 0.25 vs 0.125 · Amendment 2 가 k=4 를 민감도로 내린 이유)")
    say("  하이퍼파라미터 선택에 새 슬라이스를 쓴 적 없음: 설정은 발견셋 `h14` 폴드 최빈값 C=0.003")
    say()

    Xd = zd["h%d" % LAYER][k8].astype(np.float64)        # 발견: 풀이 창 2048 평균 (대조용)
    Pd = zv["h%d" % LAYER].astype(np.float64)            # 발견: 프롬프트 본문 평균
    Pn = zn["h%d" % LAYER][keep].astype(np.float64)      # 새: 프롬프트 본문 평균
    wn = np.asarray(zn["words"], float)[keep]
    txt = [pn[i] for i in keep]

    # 통제항: base_acc (병합 라벨에서)
    mer = json.loads(MERGED.read_text(encoding="utf-8"))
    mer = mer if isinstance(mer, list) else mer.get("rows", [])
    mp = {norm(r.get("problem", "")): r for r in mer if isinstance(r, dict)}
    hit = sum(1 for t in txt if t in mp)
    ba = np.array([float(mp[t]["base_acc"]) if t in mp else np.nan for t in txt])
    lev = [str(mp[t].get("level")) if t in mp else "?" for t in txt]
    say("  통제항 출처: `skywork_labels_merged.json` 매칭 **%d/%d** · base_acc 결측 %d"
        % (hit, len(txt), int(np.isnan(ba).sum())))
    say("  `level` 분포: %s" % {k: lev.count(k) for k in sorted(set(lev))})
    say("  (subject 필드는 이 라벨 파일에 **없다** -> '넓은 수학 주제' 통제는 level 로만 가능)")
    say()

    # ── 검정 1 ──
    say("## 검정 1 — **동결 전이** (발견 30 으로 적합 -> 동결 -> 새 39 에 적용)")
    say()
    f = fit_frozen(Pd, yd)
    s1 = f(Pn)
    c, t, dsc, tot = pairs(yn, s1)
    lo, hi = boot(yn, s1)
    say("%-40s %9s %16s %20s" % ("", "AUC", "쌍 (일치/동점/역)", "문제단위 부트스트랩 95%"))
    say("-" * 92)
    say("%-40s %9.4f %16s %20s"
        % ("**동결 프롬프트 프로브 (본문평균)**", auc_of(yn, s1),
           "%d/%d/%d" % (c, t, dsc), "[%.3f, %.3f]" % (lo, hi)))

    # 통제항 (같은 39행)
    ctrls = {}
    ns = np.array([float(n_sym(t)) for t in txt])
    lw = np.log(np.maximum(1.0, wn))
    ctrls["base_acc (높을수록 robust)"] = ba
    ctrls["n_sym (많을수록 spurious)"] = -ns
    ctrls["−log 단어수 (짧을수록 robust)"] = -lw
    for nm, v in ctrls.items():
        m = ~np.isnan(v)
        if len(set(yn[m].tolist())) < 2:
            continue
        a = auc_of(yn[m], v[m])
        l2, h2 = boot(yn[m], v[m])
        say("%-40s %9.4f %16s %20s"
            % (nm, a, "n=%d" % int(m.sum()), "[%.3f, %.3f]" % (l2, h2)))
    # 음성 대조군: 노름 맞춘 난수 방향 5개 + 라벨 섞기
    rng = np.random.default_rng(0)
    wz = np.load(WVEC, allow_pickle=True)
    nrm = float(np.linalg.norm(wz["w_descriptive"]))
    ra = []
    for _ in range(5):
        r = rng.standard_normal(Pn.shape[1])
        r = r / np.linalg.norm(r) * nrm
        ra.append(auc_of(yn, Pn @ r))
    say("%-40s %9.4f %16s %20s"
        % ("음성대조: 노름 맞춘 난수 방향 5개 평균", float(np.mean(ra)),
           "sd %.3f" % float(np.std(ra)), "최소 %.3f 최대 %.3f" % (min(ra), max(ra))))
    nb = [auc_of(rng.permutation(yn), s1) for _ in range(2000)]
    say("%-40s %9s %16s %20s"
        % ("음성대조: 라벨 섞기 null 95% 구간", "—", "",
           "[%.3f, %.3f]" % (float(np.percentile(nb, 2.5)), float(np.percentile(nb, 97.5)))))
    say()
    say("  길이 잔차 AUC = %.4f · ρ(동결점수, log 단어수) = %+.3f"
        % (auc_of(yn, resid(s1, lw)), sp(s1, lw)))
    say("  base_acc 잔차 AUC = %s"
        % ("%.4f" % auc_of(yn[~np.isnan(ba)], resid(s1[~np.isnan(ba)], ba[~np.isnan(ba)]))
           if np.sum(~np.isnan(ba)) > 4 else "-"))
    say()
    say("  spurious %d건 개별 순위 (1 = 가장 spurious 쪽):" % int((1 - yn).sum()))
    order = np.argsort(s1)
    rk = {int(i): int(np.where(order == i)[0][0]) + 1 for i in range(len(yn))}
    bad = [i for i in range(len(yn)) if yn[i] == 0]
    say("    " + " · ".join("#%d(%d/%d)" % (k + 1, rk[i], len(yn))
                            for k, i in enumerate(bad)))
    say("    중앙 순위 %.1f (무작위 기대 %.1f)"
        % (float(np.median([rk[i] for i in bad])), (len(yn) + 1) / 2))
    say()

    # ── 검정 2 ──
    say("## 검정 2 — **독립 재현성** (새 39 안에서 문제 단위 CV · 설정 고정)")
    say()
    s2, nf = cv_within(Pn, yn)
    c2, t2, d2, _ = pairs(yn, s2)
    lo2, hi2 = boot(yn, s2)
    say("  폴드 %d개 (소수 클래스 %d) · C=0.003 고정 · **외부 폴드 성능으로 아무것도 안 고쳤다**"
        % (nf, int(min(np.bincount(yn)))))
    say("  AUC **%.4f** · 쌍 %d/%d/%d · 부트스트랩 [%.3f, %.3f]"
        % (auc_of(yn, s2), c2, t2, d2, lo2, hi2))
    #  시드 민감도 (폴드 분할만 바꿈)
    aa = [auc_of(yn, cv_within(Pn, yn, seed=sd)[0]) for sd in range(5)]
    say("  폴드 시드 5개: %s -> 평균 %.4f · sd %.4f"
        % (" ".join("%.3f" % v for v in aa), float(np.mean(aa)), float(np.std(aa))))
    say("  길이 잔차 AUC = %.4f" % auc_of(yn, resid(s2, lw)))
    say()

    # ── 공식 33 (다른 프로토콜) ──
    say("## 참고 — 공식 33문제 (주최측 라벨 **프로토콜이 다르다**)")
    say()
    zo = np.load(OFF, allow_pickle=True)
    yo = np.asarray(zo["y"]).astype(int)
    po = [norm(t) for t in np.asarray(zo["problems"])]
    say("  원본과 겹침 %d · robust %d / spurious %d"
        % (sum(1 for t in po if t in base), int(yo.sum()), int((1 - yo).sum())))
    so = f(zo["h%d" % LAYER].astype(np.float64))
    lo3, hi3 = boot(yo, so)
    lwo = np.log(np.maximum(1.0, np.asarray(zo["words"], float)))
    say("  동결 프롬프트 프로브 전이 AUC **%.4f** · 부트스트랩 [%.3f, %.3f] · 길이잔차 %.4f"
        % (auc_of(yo, so), lo3, hi3, auc_of(yo, resid(so, lwo))))
    say("  주의: 라벨 생성 절차(과반 규칙·약 100샘플)와 문제집합이 **둘 다** 다르다.")
    say("  (기록된 참고값: 추론 기반 프로브의 같은 셋 전이는 0.708 — #PROBE-AUDIT)")
    say()

    # ── 132배 검증 ──
    say("## 132배 비율 검증 — **궤적별 점수가 아니라 평균을 썼다**")
    say()
    zs = np.load(P / "Skywork-OR1-Math-7B_gen2048_samp.npz", allow_pickle=True)
    wf = wz["w_descriptive"].astype(np.float64)
    pg = Xd @ wf
    ps = zs["h%d" % LAYER].astype(np.float64) @ wf
    vb = float(np.var((pg + ps) / 2.0))
    vw = float(np.mean(((pg - ps) / 2.0) ** 2))
    say("  재확인: 집합 간 분산 %.4f vs 문제 간 %.4f -> **%.1f배**" % (vw, vb, vb / vw))
    say()
    say("  **쓴 입력이 무엇인가**: `gen2048.h14` = greedy(T=0) **1개 궤적** ·")
    say("  `_samp.h14` = T=1.0 top_k 40 **4샘플의 평균**. 즉 비교한 것은")
    say("  **궤적 하나 대 궤적 4개 평균**이고 **궤적별 점수가 아니다**.")
    say()
    say("  왜 이것이 비율을 **과대평가**하나: 4샘플 평균의 분산은 샘플이 독립이면 개별의 **1/4**")
    say("  이다. 따라서 궤적 **하나하나**의 집합 간 분산은 최소 약 4배 크고, 비율은")
    say("  **%.0f배 이하**로 내려간다. 게다가 두 집합은 **디코딩 설정도 다르다**(T=0 vs T=1.0)."
        % (vb / (vw * 4)))
    say("  -> **'개별 추론 궤적이 무관하다' 는 증명이 아니다.** 집합 수준 관찰이다.")
    say("  대각 근사(Σ_j w_j² var_j)는 오프대각을 버려 **쓸 수 없다**(hidden state 는 상관이 크다).")
    say("  엄밀한 분해는 **샘플별 벡터**가 필요하고 그건 로컬 재추출(승인 사항)이다.")

    J = dict(disc_n=len(yd), new_n=int(len(keep)), new_robust=int(yn.sum()),
             new_spurious=int((1 - yn).sum()), overlap_rows=int(sum(1 for t in pn if t in base)),
             frozen_auc=float(auc_of(yn, s1)), frozen_ci=[lo, hi],
             frozen_pairs=[c, t, dsc, tot],
             frozen_len_resid=float(auc_of(yn, resid(s1, lw))),
             within_auc=float(auc_of(yn, s2)), within_ci=[lo2, hi2],
             within_seed_mean=float(np.mean(aa)), within_seed_sd=float(np.std(aa)),
             controls={k: (None if np.isnan(auc_of(yn[~np.isnan(v)], v[~np.isnan(v)]))
                           else float(auc_of(yn[~np.isnan(v)], v[~np.isnan(v)])))
                       for k, v in ctrls.items()},
             rand_dir_mean=float(np.mean(ra)), rand_dir_sd=float(np.std(ra)),
             shuffle_null=[float(np.percentile(nb, 2.5)), float(np.percentile(nb, 97.5))],
             official_auc=float(auc_of(yo, so)),
             ratio_aggregate=float(vb / vw), ratio_upper_bound=float(vb / (vw * 4)))
    (AUD / "prompt_generalize.json").write_text(json.dumps(J, ensure_ascii=False, indent=1),
                                                encoding="utf-8")
    (AUD / "prompt_generalize.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "prompt_generalize.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
