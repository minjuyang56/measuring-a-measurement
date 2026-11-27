"""프롬프트 **마지막 토큰**(`hl14`) 동결 전이 — 39문제 확증 검정. 로컬 4bit · $0.

### 이 검정이 무엇인가
새 모델 선택이 아니다. **발견셋에서 관측한 프롬프트 전용 신호가 손대지 않은 39문제에서
살아남는지**만 본다. 앞선 검정은 **본문평균** 판이었고 0.5799 로 실패했다. 이번은
**마지막 입력 토큰** 판이다 — 발견셋에서 가장 높았던(0.8846) 그 표현이다.

### 동결 설정 (평가 라벨을 보기 전에 고정)
* 층 **14** · StandardScaler -> PCA 24 -> ℓ2 로지스틱 `class_weight="balanced"`
* **C 선택의 문제**: 발견셋 `hl14` 폴드 선택이 `[0.3, 0.003, 0.003, 0.3]` 로 **최빈값이 없다**(2:2).
  -> 사전 지정 규칙 = **폴드 선택의 중앙값** = 0.003 과 0.3 의 기하 중앙 = **C = 0.03**(주 설정).
  사전 지정 민감도로 **0.003 · 0.3** 도 같이 낸다. **평가 결과로 고르지 않는다.**
* **0.8846 은 단일 모델로 동결할 수 없다** — 그것은 폴드마다 다른 C 를 쓴 OOF 값이다.
  동결 가능한 주 설정의 발견셋 값은 **0.8462**(C=0.03 고정). 이 구분을 보고에 적는다.
* 점수 큼 = robust. 발견 30문제 전부로 적합하고 **39 평가 라벨은 적합·조정에 쓰지 않는다.**

### 추출 규약 — `own_k8_var.npz` 와 **같은 코드를 import** 한다
`experiments/probe_variants.py` 의 `load()` · `one()` 를 그대로 쓴다(체크포인트·토크나이저·
채팅 템플릿·토큰 위치 규약·4bit 가 전부 같아진다). 규약을 베껴 적지 않는다.

### 호환성 관문 (라벨을 보기 **전에** 통과해야 한다)
발견 30문제를 **다시 추출해** 저장된 `own_k8_var.hl14` 와 맞댄다. 코사인만으로는 부족하므로
최대절대차·상대 L2·**동결 프로브 점수 일치**까지 본다. 어긋나면 숫자를 내지 않고 멈춘다.

실행: .venv/Scripts/python.exe audit/probe_mechanism/prompt_last_transfer.py --extract
출력: prompt_last_transfer.txt · .json · prompt_last_hl14.npz(원시 활성값 + 추출 설정)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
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

from probe_final_eval import NPC, auc_of, resid      # noqa: E402
from h15_lib import n_sym                            # noqa: E402

P = RES / "probe"
DISC = P / "Skywork-OR1-Math-7B_gen2048.npz"
VARNPZ = P / "Skywork-OR1-Math-7B_own_k8_var.npz"
NEW = P / "Skywork-OR1-Math-7B_own_v2.npz"
MERGED = RES / "genlab/skywork_labels_merged.json"
OUT = AUD / "prompt_last_hl14.npz"
MODEL = "Skywork/Skywork-OR1-Math-7B"
LAYER, CMAIN, CSENS = 14, 0.03, [0.003, 0.3]
QUANT = "4bit"


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 4 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(np.argsort(np.argsort(a)).astype(float),
                             np.argsort(np.argsort(b)).astype(float))[0, 1])


def frozen(X, y, C):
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


def rows():
    """발견 30 과 평가 39 를 **문제 텍스트**로 고정한다 (pidx 를 쓰지 않는다)."""
    zd = np.load(DISC, allow_pickle=True)
    k8 = np.asarray(zd["gen_k"]).astype(int) == 8
    yd = np.asarray(zd["y"]).astype(int)[k8]
    td = [norm(t) for t in np.asarray(zd["problems"])[k8]]
    zn = np.load(NEW, allow_pickle=True)
    tn_all = [norm(t) for t in np.asarray(zn["problems"])]
    yn_all = np.asarray(zn["y"]).astype(int)
    base, seen, keep = set(td), set(), []
    for i, t in enumerate(tn_all):
        if t in base or t in seen:
            continue
        seen.add(t)
        keep.append(i)
    keep = np.array(keep)
    return (td, yd, [tn_all[i] for i in keep], yn_all[keep],
            np.asarray(zn["words"], float)[keep], np.asarray(zn["h%d" % LAYER])[keep])


def extract(texts, tag):
    from probe_variants import load, one
    t0 = time.time()
    tok, model = load(MODEL, QUANT)
    print("[추출] %s · 로드 %.0fs · %d개" % (tag, time.time() - t0, len(texts)), flush=True)
    out = []
    for i, t in enumerate(texts):
        _, last = one(tok, model, t, [LAYER])
        out.append(last[LAYER])
        if (i + 1) % 10 == 0:
            print("  %d/%d · %.0fs" % (i + 1, len(texts), time.time() - t0), flush=True)
    del model
    return np.stack(out), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    a = ap.parse_args()
    L, J = [], {}

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    td, yd, tn, yn, wn, Hn_mean = rows()

    if a.extract or not OUT.exists():
        X, secs = extract(td + tn, "발견30+평가39")
        np.savez_compressed(
            OUT, hl=X.astype(np.float32), n_disc=np.array([len(td)]),
            layer=np.array([LAYER]), quant=np.array([QUANT]), model=np.array([MODEL]),
            disc_texts=np.array(td, dtype=object), eval_texts=np.array(tn, dtype=object),
            y_disc=yd, y_eval=yn, secs=np.array([secs]),
            extract_src=np.array(["experiments/probe_variants.py:load,one"]))
        print("[저장] %s · %.0fs" % (OUT, secs))

    z = np.load(OUT, allow_pickle=True)
    nd = int(z["n_disc"][0])
    Xd_re, Xn = z["hl"][:nd].astype(np.float64), z["hl"][nd:].astype(np.float64)
    assert [norm(t) for t in z["disc_texts"]] == td
    assert [norm(t) for t in z["eval_texts"]] == tn

    say("프롬프트 **마지막 토큰**(hl14) 동결 전이 — 39문제 확증 검정")
    say("=" * 98)
    say("로컬 4bit · GPU forward %d회 · 추출 %.0fs · $0 · 추출 코드는 probe_variants.load/one 을 import"
        % (len(td) + len(tn), float(z["secs"][0])))
    say()

    say("## 관문 — 재추출이 저장본과 호환되나 (**라벨 보기 전**)")
    say()
    Xd = np.load(VARNPZ, allow_pickle=True)["hl%d" % LAYER].astype(np.float64)
    md = float(np.max(np.abs(Xd_re - Xd)))
    rl2 = float(np.median(np.linalg.norm(Xd_re - Xd, axis=1) / np.linalg.norm(Xd, axis=1)))
    cos = np.array([float(np.dot(Xd_re[i], Xd[i])
                          / (np.linalg.norm(Xd_re[i]) * np.linalg.norm(Xd[i])))
                    for i in range(len(td))])
    say("  저장본 `own_k8_var.hl14` vs 재추출: 최대절대차 **%.3e** · 상대 L2 중앙 **%.2e**"
        % (md, rl2))
    say("  코사인 최소 **%.8f** · 중앙 %.8f" % (float(cos.min()), float(np.median(cos))))
    f_st = frozen(Xd, yd, CMAIN)
    f_re = frozen(Xd_re, yd, CMAIN)
    s_st, s_re = f_st(Xn), f_re(Xn)
    say("  **동결 프로브 점수 일치**(평가 39행): 최대절대차 %.3e · 순위상관 %+.6f"
        % (float(np.max(np.abs(s_st - s_re))), sp(s_st, s_re)))
    okgate = (rl2 < 1e-3) and (cos.min() > 0.999)
    say("  관문 판정: **%s** (기준: 상대 L2 < 1e-3 **그리고** 코사인 최소 > 0.999)"
        % ("통과" if okgate else "실패"))
    if not okgate:
        say()
        say("  재추출이 저장본과 호환되지 않는다. **라벨 평가를 하지 않고 멈춘다.**")
        say("  (같은 코드·같은 4bit 인데 어긋나면 체크포인트 리비전이나 bitsandbytes 버전이")
        say("   달라졌을 가능성이 있다 — 그건 이 검정의 전제를 깨뜨린다.)")
        (AUD / "prompt_last_transfer.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        return 1
    say("  -> **저장본을 쓴다**(원문 그대로의 동결). 재추출본은 감사용으로 npz 에 같이 남겼다.")
    say()

    say("## 설정과 라벨 — 섞지 않는다")
    say()
    say("  발견 30문제 라벨 **k=8** (robust %d / spurious %d)" % (int(yd.sum()), int((1 - yd).sum())))
    say("  평가 39문제 라벨 **k=4** (robust %d / spurious %d) — 정의 동일·해상도 다름"
        % (int(yn.sum()), int((1 - yn).sum())))
    say("  겹침은 **정규화 문제 텍스트**로 제외했다(pidx 미사용) · 중복도 제외")
    say("  C 선택: 발견셋 폴드 `[0.3, 0.003, 0.003, 0.3]` 는 최빈값이 없다(2:2) ->")
    say("    사전 지정 **중앙값 규칙**으로 **C=0.03**(주) · 민감도 %s" % CSENS)
    say("  **0.8846 은 폴드별 C 를 쓴 OOF 값이라 단일 모델로 동결 불가** ->")
    say("    동결 주 설정의 발견셋 대응값은 **C=0.03 고정의 0.8462**")
    say()

    say("## 결과 — 동결 전이 (평가 39문제)")
    say()
    say("%-34s %9s %16s %20s" % ("", "AUC", "쌍 (일치/동점/역)", "문제단위 부트스트랩 95%"))
    say("-" * 86)
    res = {}
    for nm, C in [("**주 설정 C=0.03**", CMAIN)] + [("민감도 C=%g" % c, c) for c in CSENS]:
        s = frozen(Xd, yd, C)(Xn)
        c_, t_, d_, tot = pairs(yn, s)
        lo, hi = boot(yn, s)
        res["C=%g" % C] = dict(auc=float(auc_of(yn, s)), pairs=[c_, t_, d_, tot], ci=[lo, hi],
                               len_resid=float(auc_of(yn, resid(s, np.log(np.maximum(1.0, wn))))),
                               rho_len=sp(s, np.log(np.maximum(1.0, wn))))
        say("%-34s %9.4f %16s %20s"
            % (nm, auc_of(yn, s), "%d/%d/%d" % (c_, t_, d_), "[%.3f, %.3f]" % (lo, hi)))
    smain = frozen(Xd, yd, CMAIN)(Xn)
    say()

    say("## 같은 39행의 기존 기준선·음성 대조군")
    say()
    mer = json.loads(MERGED.read_text(encoding="utf-8"))
    mer = mer if isinstance(mer, list) else mer.get("rows", [])
    mp = {norm(r.get("problem", "")): r for r in mer if isinstance(r, dict)}
    ba = np.array([float(mp[t]["base_acc"]) if t in mp else np.nan for t in tn])
    lw = np.log(np.maximum(1.0, wn))
    ns = np.array([float(n_sym(t)) for t in tn])
    say("%-40s %9s %20s" % ("", "AUC", "부트스트랩 95%"))
    say("-" * 74)
    for nm, v in [("base_acc (높을수록 robust)", ba), ("n_sym (많을수록 spurious)", -ns),
                  ("−log 단어수 (짧을수록 robust)", -lw)]:
        m = ~np.isnan(v)
        lo, hi = boot(yn[m], v[m])
        say("%-40s %9.4f %20s" % (nm, auc_of(yn[m], v[m]), "[%.3f, %.3f]" % (lo, hi)))
    say("%-40s %9.4f %20s"
        % ("**직전 검정: 본문평균 동결 전이**", 0.5799, "[0.379, 0.787] (기록값)"))
    rng = np.random.default_rng(0)
    nr = float(np.linalg.norm(np.load(AUD / "direction_w.npz")["w_descriptive"]))
    ra = []
    for _ in range(5):
        r = rng.standard_normal(Xn.shape[1])
        ra.append(auc_of(yn, Xn @ (r / np.linalg.norm(r) * nr)))
    say("%-40s %9.4f %20s"
        % ("음성대조: 노름 맞춘 난수 방향 5개", float(np.mean(ra)),
           "최소 %.3f 최대 %.3f" % (min(ra), max(ra))))
    nb = [auc_of(rng.permutation(yn), smain) for _ in range(2000)]
    nlo, nhi = float(np.percentile(nb, 2.5)), float(np.percentile(nb, 97.5))
    say("%-40s %9s %20s" % ("음성대조: 라벨 섞기 null 95%", "—", "[%.3f, %.3f]" % (nlo, nhi)))
    say()
    say("  길이 잔차 AUC %.4f · ρ(점수, log 단어수) %+.3f"
        % (res["C=0.03"]["len_resid"], res["C=0.03"]["rho_len"]))
    say("  **표현이 다르다**: 본문평균과 마지막토큰은 같은 벡터가 아니다 — 두 전이값을")
    say("  나란히 적되 '같은 방법의 두 측정' 으로 읽지 않는다.")
    say()

    say("## 음성 사례 **전수** 순위 (1 = 가장 spurious 쪽, n=%d)" % len(yn))
    say()
    order = np.argsort(smain)
    rk = {int(i): int(np.where(order == i)[0][0]) + 1 for i in range(len(yn))}
    bad = [i for i in range(len(yn)) if yn[i] == 0]
    say("  %-5s %-7s %-9s %-10s %s" % ("#", "순위", "점수", "base_acc", "단어수"))
    for k, i in enumerate(bad):
        say("  %-5d %-7s %-9.3f %-10s %d"
            % (k + 1, "%d/%d" % (rk[i], len(yn)), smain[i],
               "%.3f" % ba[i] if not np.isnan(ba[i]) else "-", int(wn[i])))
    say("  중앙 순위 **%.1f** (무작위 기대 %.1f)"
        % (float(np.median([rk[i] for i in bad])), (len(yn) + 1) / 2))
    say()

    main_auc = res["C=0.03"]["auc"]
    inside = nlo <= main_auc <= nhi
    in_rand = min(ra) <= main_auc <= max(ra)
    say("## 판정 — 원래 프롬프트 전용 신호가 이 동결 평가에서 살아남았나")
    say()
    say("  주 설정 AUC **%.4f** · 라벨 섞기 null [%.3f, %.3f] -> **%s**"
        % (main_auc, nlo, nhi, "null 안" if inside else "null 밖"))
    say("  노름 맞춘 난수 방향 범위 [%.3f, %.3f] -> **%s**"
        % (min(ra), max(ra), "범위 안" if in_rand else "범위 밖"))
    say("  base_acc 단독 %.4f 대비 %+.4f"
        % (auc_of(yn[~np.isnan(ba)], ba[~np.isnan(ba)]),
           main_auc - auc_of(yn[~np.isnan(ba)], ba[~np.isnan(ba)])))
    say()
    verdict = ("**살아남지 못했다**" if (inside or in_rand) else "**살아남았다**")
    say("  -> %s" % verdict)
    say()
    say("  (평가 라벨로 층·PCA 차원·분류기를 고르지 않았다. 민감도 두 값도 사전 지정이고")
    say("   그중 최고를 주값으로 올리지 않는다.)")

    J = dict(gate=dict(max_abs=md, rel_l2=rl2, cos_min=float(cos.min()), passed=bool(okgate)),
             layer=LAYER, quant=QUANT, C_main=CMAIN, C_sens=CSENS,
             n_disc=len(yd), n_eval=len(yn), disc_k=8, eval_k=4,
             eval_robust=int(yn.sum()), eval_spurious=int((1 - yn).sum()),
             results=res, rand_dir=[float(np.mean(ra)), min(ra), max(ra)],
             shuffle_null=[nlo, nhi],
             neg_ranks=[[k + 1, rk[i], float(smain[i])] for k, i in enumerate(bad)],
             bodymean_prev=0.5799, verdict=verdict, extract_secs=float(z["secs"][0]))
    (AUD / "prompt_last_transfer.json").write_text(json.dumps(J, ensure_ascii=False, indent=1),
                                                   encoding="utf-8")
    (AUD / "prompt_last_transfer.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "prompt_last_transfer.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
