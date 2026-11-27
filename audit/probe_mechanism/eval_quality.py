"""평가 39문제의 **라벨 품질**과 그것이 전이 실패 해석에 미치는 영향. CPU · $0.

`label_provenance.py` 가 결함 셋을 드러냈다:
  (1) `gen_k=4` -> `max_drop` 격자 0.25. 변형 4샘플 중 **1개 실패로 spurious**가 된다.
  (2) spurious **13건 중 9건이 미완주 우세**이고 `label_fin` 로 바꾸면 **9건이 robust 로 뒤집힌다**
      = 상당수가 '변형에서 토큰 상한을 넘겼다' 는 절단 아티팩트다.
  (3) `own_v2.npz` 에 **중복 문제 19개(38행)** 가 있고 그중 **5개는 두 행의 라벨이 반대**다.
      같은 문제를 두 실행(off0·off50)이 각각 라벨링했고 k=4 재샘플이 뒤집은 것이다.
      앞선 검정의 '첫 행 유지' 중복 제거는 그중 **하나를 임의로** 골랐다.

### 이 스크립트가 하는 일 — **사후 민감도**다. 숨기지 않는다.
주 검정(동결 전이 0.5799)은 **이미 실패했고** 그 결과를 본 **뒤에** 이 품질 필터를 만들었다.
따라서 아래는 확증이 아니라 **'전이 실패가 라벨 잡음 탓인가' 를 가르는 사후 분석**이다.
필터는 **점수를 보지 않고 라벨 출처만으로** 정의한다(그게 이 분석의 유일한 방어선이다).

부분집합:
  A 앞선 검정과 같은 39행 (첫 행 유지)      — 재현 확인
  B **모순 중복 제외** 34행                 — 라벨이 문제의 함수인 행만
  C B + spurious 를 **오답 우세**로 한정     — 절단 아티팩트 제거

실행: .venv/Scripts/python.exe audit/probe_mechanism/eval_quality.py
출력: eval_quality.txt · eval_quality.json
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
AUD = Path(__file__).resolve().parent
RES = ROOT / "experiments/results"
sys.path.insert(0, str(ROOT / "analysis"))

from probe_final_eval import NPC, auc_of, resid      # noqa: E402

P = RES / "probe"
DISC = P / "Skywork-OR1-Math-7B_gen2048.npz"
VARNPZ = P / "Skywork-OR1-Math-7B_own_k8_var.npz"
NEW = P / "Skywork-OR1-Math-7B_own_v2.npz"
MERGED = RES / "genlab/skywork_labels_merged.json"
LAYER, CFIX = 14, 0.003


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def frozen(X, y, C=CFIX):
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    pca = PCA(n_components=min(NPC, len(y) - 1, X.shape[1]), random_state=0).fit(Z)
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(pca.transform(Z), y)
    return lambda V: m.decision_function(pca.transform(sc.transform(np.asarray(V, np.float32))))


def boot(y, s, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    o = []
    for _ in range(reps):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i].tolist())) > 1:
            o.append(auc_of(y[i], s[i]))
    return (float(np.percentile(o, 2.5)), float(np.percentile(o, 97.5))) if o else (float("nan"),) * 2


def main():
    L = []

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("평가 39문제의 라벨 품질 — 전이 실패가 **라벨 잡음 탓인가**")
    say("=" * 96)
    say("**사후 민감도다.** 주 검정(0.5799)이 실패한 뒤에 만든 필터이고, 필터는")
    say("**점수를 보지 않고 라벨 출처만으로** 정의했다.")
    say()

    zd = np.load(DISC, allow_pickle=True)
    k8 = np.asarray(zd["gen_k"]).astype(int) == 8
    yd = np.asarray(zd["y"]).astype(int)[k8]
    base = {norm(t) for t in np.asarray(zd["problems"])[k8]}
    Pd = np.load(VARNPZ, allow_pickle=True)["h%d" % LAYER].astype(np.float64)

    zn = np.load(NEW, allow_pickle=True)
    tn = [norm(t) for t in np.asarray(zn["problems"])]
    yn = np.asarray(zn["y"]).astype(int)
    Pn_all = zn["h%d" % LAYER].astype(np.float64)
    wn_all = np.asarray(zn["words"], float)

    d = defaultdict(list)
    for i, t in enumerate(tn):
        d[t].append(i)
    dup = {t: v for t, v in d.items() if len(v) > 1}
    conf = {t for t, v in dup.items() if len({int(yn[i]) for i in v}) > 1}
    say("## 1. 중복과 모순")
    say("  중복 문제 **%d개**(행 %d) · 그중 **두 행의 라벨이 반대인 문제 %d개**"
        % (len(dup), sum(len(v) for v in dup.values()), len(conf)))
    say("  -> 같은 문제가 두 실행(off0·off50)에서 각각 라벨링됐고 **k=4 재샘플이 뒤집었다**.")
    say("     #TEMP-SENS 가 쟨 '같은 설정 재샘플에서 라벨 재현성 약 2/3' 과 같은 현상이다.")
    say()

    mer = json.loads(MERGED.read_text(encoding="utf-8"))
    mer = mer if isinstance(mer, list) else mer.get("rows", [])
    mp = {norm(r.get("problem", "")): r for r in mer if isinstance(r, dict)}

    def build(mode):
        seen, keep = set(), []
        for i, t in enumerate(tn):
            if t in base or t in seen:
                continue
            if mode in ("B", "C") and t in conf:
                continue
            seen.add(t)
            keep.append(i)
        keep = np.array(keep)
        if mode == "C":
            sel = []
            for i in keep:
                t = tn[i]
                r = mp.get(t, {})
                wc = r.get("worst_cause") or {}
                if yn[i] == 0 and wc.get("n_unfin", 0) > wc.get("n_wrong", 0):
                    continue          # 절단 아티팩트 spurious 제거
                sel.append(i)
            keep = np.array(sel)
        return keep

    say("## 2. 부분집합별 동결 전이 (발견 30 → 동결 → 평가) · 본문평균 `h14` · C=0.003")
    say()
    say("%-46s %6s %12s %9s %20s %11s"
        % ("부분집합", "n", "robust/spur", "AUC", "부트스트랩 95%", "길이잔차"))
    say("-" * 112)
    f = frozen(Pd, yd)
    out = {}
    for mode, nm in [("A", "A 앞선 검정과 동일 (첫 행 유지)"),
                     ("B", "B **모순 중복 제외**"),
                     ("C", "C B + spurious 를 오답 우세로 한정")]:
        keep = build(mode)
        y2, X2 = yn[keep], Pn_all[keep]
        if len(set(y2.tolist())) < 2:
            say("%-46s %6d %12s %9s %20s %11s"
                % (nm, len(keep), "%d/%d" % (int(y2.sum()), int((1 - y2).sum())),
                   "판정불가", "클래스 1개", "-"))
            out[mode] = dict(n=int(len(keep)), robust=int(y2.sum()),
                             spur=int((1 - y2).sum()), auc=None)
            continue
        s = f(X2)
        lo, hi = boot(y2, s)
        lw = np.log(np.maximum(1.0, wn_all[keep]))
        rng = np.random.default_rng(0)
        nb = [auc_of(rng.permutation(y2), s) for _ in range(2000)]
        say("%-46s %6d %12s %9.4f %20s %11.4f"
            % (nm, len(keep), "%d/%d" % (int(y2.sum()), int((1 - y2).sum())),
               auc_of(y2, s), "[%.3f, %.3f]" % (lo, hi), auc_of(y2, resid(s, lw))))
        out[mode] = dict(n=int(len(keep)), robust=int(y2.sum()), spur=int((1 - y2).sum()),
                         auc=float(auc_of(y2, s)), ci=[lo, hi],
                         len_resid=float(auc_of(y2, resid(s, lw))),
                         null=[float(np.percentile(nb, 2.5)), float(np.percentile(nb, 97.5))])
    say()
    for mode in ["A", "B", "C"]:
        if out.get(mode, {}).get("auc") is not None:
            say("  %s 라벨섞기 null 95%% [%.3f, %.3f] -> AUC %.4f 는 **%s**"
                % (mode, out[mode]["null"][0], out[mode]["null"][1], out[mode]["auc"],
                   "null 안" if out[mode]["null"][0] <= out[mode]["auc"] <= out[mode]["null"][1]
                   else "null 밖"))
    say()

    say("## 3. `label_fin`(완주 샘플만) 라벨로 바꾸면")
    say()
    yf_all = np.asarray(zn["y_fin"]).astype(int) if "y_fin" in zn else None
    if yf_all is not None:
        keep = build("B")
        yf = yf_all[keep]
        m = yf >= 0
        if len(set(yf[m].tolist())) > 1:
            s = f(Pn_all[keep][m])
            lo, hi = boot(yf[m], s)
            say("  B 부분집합 · `label_fin`: n=%d (robust %d / spur %d) · AUC **%.4f** · [%.3f, %.3f]"
                % (int(m.sum()), int(yf[m].sum()), int((1 - yf[m]).sum()),
                   auc_of(yf[m], s), lo, hi))
            out["B_fin"] = dict(n=int(m.sum()), auc=float(auc_of(yf[m], s)), ci=[lo, hi])
        else:
            say("  `label_fin` 이 한 클래스뿐 -> 판정 불가")
    say()

    say("## 4. 이것이 전이 실패 해석을 어떻게 바꾸나")
    say()
    say("  **바꾼다**: 평가셋 라벨에 결함이 셋 쌓여 있다 — k=4 격자 0.25 · spurious 13건 중")
    say("  **9건이 미완주 우세**(label_fin 로 9건 뒤집힘) · **모순 중복 5건**.")
    say("  즉 0.5799 를 '프로브가 일반화되지 않는다' 로만 읽을 수 없다. **라벨 잡음**이")
    say("  같은 숫자를 만들 수 있다. 위 표가 그 둘을 가르려는 시도다.")
    say()
    say("  **바꾸지 않는다**: 부분집합을 정리해도 AUC 가 null 을 넘지 못하면 전이 실패는 유지된다.")
    say("  그리고 이 분석은 **사후**다 — 어느 부분집합 값도 사전등록 확증이 아니다.")
    say()
    say("  **공정한 결론은 하나뿐이다**: 이 39문제 슬라이스는 **확증용으로 쓸 품질이 아니다**.")
    say("  확증에는 **k=8 · 모순 없는 새 슬라이스**가 필요하고, 그건 라벨 재생성(GPU·승인)이다.")

    (AUD / "eval_quality.json").write_text(json.dumps(
        dict(n_dup=len(dup), n_conflict=len(conf), subsets=out), ensure_ascii=False, indent=1),
        encoding="utf-8")
    (AUD / "eval_quality.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "eval_quality.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
