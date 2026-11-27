"""Skywork 0.981 — 프로브가 '원본 정답 가능성' 을 읽은 것인가 '변형 취약성' 을 읽은 것인가.

민주 질문: robust 26 / spurious 4 의 `base_acc` 가 각각 얼마인가. 그리고 `base_acc` 가 같은
문제끼리만 비교해도 프로브가 둘을 가르는가.

`base_acc` 는 **원본 문제 k=8 샘플의 정답률**이고 `max_drop = base_acc − min_t var_acc_t` 의
좌변이다. 즉 라벨과 **구성상** 얽혀 있다. 그래서 두 설명이 경쟁한다:
  (A) 프로브가 '이 문제를 맞힐 가능성'(= base_acc 에 가까운 양)을 읽고, 그게 라벨과
      상관돼 있어 높은 AUC 가 나온다.
  (B) 프로브가 '변형에 취약할 가능성' 까지 담은 정보를 읽는다.

가르는 방법 — `base_acc` 를 **고정**하고 프로브가 여전히 가르는지 본다. 층 분할보다
**동점 쌍**이 세다: AUC 는 (robust, spurious) 쌍의 순서 비율이므로, 그 쌍 중
**base_acc 가 같은 쌍만** 남겨 같은 통계량을 내면 층 하나에 갇히지 않고 전부를 쓴다.

GPU 0 · 새 생성 0 · 원본 수정 없음.
실행: .venv/Scripts/python.exe audit/skywork_auc/skywork_baseacc_strata.py
출력: audit/skywork_auc/skywork_baseacc_strata.txt · .json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
AUD = Path(__file__).resolve().parent

from probe_final_eval import (auc_of, make_plan, nested_scores,   # noqa: E402
                              resid)

NPZ = ROOT / "experiments/results/probe/Skywork-OR1-Math-7B_gen2048.npz"
LBL = (ROOT / "experiments/results/runpod/labelgen32k/pj7vh1qllei51i/out"
       / "Skywork-OR1-Math-7B_off40_v2_labels.json")


def pair_auc(y, s, mask_pairs=None):
    """(robust, spurious) 쌍 기준 AUC. mask_pairs(i, j) 가 True 인 쌍만 센다."""
    pos = np.where(np.asarray(y) == 1)[0]
    neg = np.where(np.asarray(y) == 0)[0]
    c = t = n = 0
    for i in pos:
        for j in neg:
            if mask_pairs is not None and not mask_pairs(i, j):
                continue
            n += 1
            if s[i] > s[j]:
                c += 1
            elif s[i] == s[j]:
                t += 1
    return ((c + 0.5 * t) / n if n else float("nan")), n, c, t


def main():
    L = []

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    z = np.load(NPZ, allow_pickle=True)
    k8 = np.asarray(z["gen_k"]).astype(int) == 8
    y = np.asarray(z["y"]).astype(int)[k8]
    layers = [int(v) for v in z["layers"]]
    feats = {l: z["h%d" % l][k8] for l in layers}
    ba = np.asarray(z["base_acc"], dtype=float)[k8]
    words = np.asarray(z["words"], dtype=float)[k8]
    ntok = np.asarray(z["n_tok"], dtype=float)[k8]
    corr = np.asarray(z["correct"]).astype(int)[k8]
    pidx = np.asarray(z["pidx"]).astype(int)[k8]

    #  max_drop 은 라벨 파일에서 (npz 에 없다)
    rows = json.loads(LBL.read_text(encoding="utf-8"))
    md_by_pidx = {int(r["pidx"]): r.get("max_drop") for r in rows
                  if isinstance(r, dict) and "pidx" in r}
    md = np.array([float(md_by_pidx.get(int(p), np.nan)) for p in pidx])

    plan = make_plan(feats, y, layers, 5, 0)
    s, picks = nested_scores(y, layers, plan)
    a_all = auc_of(y, s)

    say("Skywork 0.981 — base_acc 층별 분해 (프로브가 '정답 가능성' 을 읽었나)")
    say("=" * 96)
    say()
    say("전체 AUC %.4f · n=%d (robust %d / spurious %d) · 고른 (층,C) %s"
        % (a_all, len(y), int(y.sum()), int((1 - y).sum()), picks))
    say()

    # ── 1. 민주가 물은 표 ────────────────────────────────────────────
    say("## 1. robust 26 / spurious 4 의 base_acc")
    say()
    say("%-10s %s" % ("base_acc", "  robust    spurious"))
    say("-" * 34)
    vals = sorted(set(np.round(ba, 4).tolist()))
    for v in vals:
        m = np.isclose(ba, v)
        say("%-10.3f %7d %11d" % (v, int(y[m].sum()), int((1 - y[m]).sum())))
    say("-" * 34)
    say("%-10s %7d %11d" % ("합", int(y.sum()), int((1 - y).sum())))
    say()
    say("robust 평균 %.4f (중앙 %.3f) · spurious 평균 %.4f (중앙 %.3f)"
        % (ba[y == 1].mean(), np.median(ba[y == 1]),
           ba[y == 0].mean(), np.median(ba[y == 0])))
    say("base_acc 단독 AUC = **%.3f** (학습 없음)" % auc_of(y, ba))
    say()
    say("spurious 4행 상세:")
    say("  %-5s %-9s %-10s %-9s %-7s %-7s %s"
        % ("행", "pidx", "base_acc", "max_drop", "n_tok", "단어", "프로브 점수"))
    for j in np.where(y == 0)[0]:
        say("  %-5d %-9d %-10.3f %-9.3f %-7d %-7d %+.3f"
            % (j, pidx[j], ba[j], md[j], ntok[j], words[j], s[j]))
    say()
    say("robust 중 base_acc < 1.0 인 행:")
    for j in np.where((y == 1) & (ba < 0.999))[0]:
        say("  %-5d %-9d %-10.3f %-9.3f %-7d %-7d %+.3f"
            % (j, pidx[j], ba[j], md[j], ntok[j], words[j], s[j]))
    say()

    # ── 2. 층 분할 ──────────────────────────────────────────────────
    say("## 2. base_acc 층별 AUC (민주가 제안한 방식)")
    say()
    say("%-14s %6s %8s %8s %10s %s" % ("층", "n", "robust", "spur", "쌍", "AUC"))
    say("-" * 62)
    for v in vals:
        m = np.isclose(ba, v)
        np_, nn = int(y[m].sum()), int((1 - y[m]).sum())
        if np_ and nn:
            aa, npair, _, _ = pair_auc(y[m], s[m])
            say("%-14.3f %6d %8d %8d %10d %.3f" % (v, int(m.sum()), np_, nn, npair, aa))
        else:
            say("%-14.3f %6d %8d %8d %10s %s"
                % (v, int(m.sum()), np_, nn, "-", "한 클래스 -> 판정 불가"))
    say()
    say("-> **base_acc=1.0 층에 spurious 가 1개뿐**이다. 민주가 말한 '둘 다 충분히 있으면'")
    say("   조건이 **성립하지 않는다**. 그 층의 AUC 는 쌍 21개로 계산되지만 음성 1개가")
    say("   자리를 바꾸면 통째로 움직인다.")
    say()

    # ── 3. 동점 쌍 — 층에 갇히지 않는 같은 검정 ───────────────────────
    say("## 3. **base_acc 가 같은 쌍만** — 층 분할보다 센 판 (쌍을 전부 쓴다)")
    say()
    a_tie, n_tie, c_tie, t_tie = pair_auc(y, s, lambda i, j: np.isclose(ba[i], ba[j]))
    a_dif, n_dif, _, _ = pair_auc(y, s, lambda i, j: not np.isclose(ba[i], ba[j]))
    say("전체 쌍 %d개 = base_acc 동점 **%d** + 다름 %d"
        % (int(y.sum()) * int((1 - y).sum()), n_tie, n_dif))
    say("  동점 쌍만의 AUC   = **%.4f**  (일치 %d · 동점 %d)" % (a_tie, c_tie, t_tie))
    say("  다른 쌍만의 AUC   = %.4f" % a_dif)
    say("  전체              = %.4f" % a_all)
    say()
    say("동점 쌍의 구성:")
    for v in vals:
        npos = int(((y == 1) & np.isclose(ba, v)).sum())
        nneg = int(((y == 0) & np.isclose(ba, v)).sum())
        if npos and nneg:
            say("  base_acc %.3f : robust %d × spurious %d = %d쌍" % (v, npos, nneg, npos * nneg))
    say()
    #  동점 쌍 AUC 의 순열 null (점수 고정 · 라벨만 섞되 동점 쌍 구조는 base_acc 가 정한다)
    rng = np.random.default_rng(0)
    nulls = []
    for _ in range(2000):
        yp = rng.permutation(y)
        v, nn, _, _ = pair_auc(yp, s, lambda i, j: np.isclose(ba[i], ba[j]))
        if nn >= 5 and not np.isnan(v):
            nulls.append(v)
    nulls = np.array(nulls)
    say("동점 쌍 AUC 의 셔플 null (점수 고정 · 라벨 섞기 2000회, 유효 %d):" % len(nulls))
    say("  95%% [%.3f, %.3f] · 평균 %.3f · 관측 %.4f 이상 %d개 -> 단측 p = %.4f"
        % (np.percentile(nulls, 2.5), np.percentile(nulls, 97.5), nulls.mean(),
           a_tie, int((nulls >= a_tie).sum()),
           (1 + int((nulls >= a_tie).sum())) / (1 + len(nulls))))
    say()

    # ── 4. base_acc 를 통계적으로 통제 ──────────────────────────────
    say("## 4. base_acc 잔차화 (같은 질문의 연속 버전)")
    say()
    say("%-44s %7s" % ("지표", "AUC"))
    say("-" * 54)
    out = {}
    for nm, v in [("base_acc 단독 (학습 없음)", auc_of(y, ba)),
                  ("greedy 정답여부 correct 단독", auc_of(y, corr.astype(float))),
                  ("프로브 전체", a_all),
                  ("  프로브의 base_acc 잔차", auc_of(y, resid(s, ba))),
                  ("  프로브의 (base_acc, log n_tok) 잔차",
                   auc_of(y, resid(resid(s, ba), np.log(ntok)))),
                  ("base_acc 를 프로브로 잔차화 (역방향)", auc_of(y, resid(ba, s)))]:
        out[nm.strip()] = float(v)
        say("%-44s %7.3f" % (nm, v))
    say("rho(프로브, base_acc) = %+.3f" % float(np.corrcoef(s, ba)[0, 1]))
    say()

    # ── 5. 읽는 법 ─────────────────────────────────────────────────
    say("## 5. 이 숫자들이 가르는 것과 못 가르는 것")
    say()
    say("* `base_acc` 는 라벨의 **좌변**이다(`max_drop = base_acc − min var_acc`). 그래서")
    say("  'base_acc 를 읽었다' 와 '라벨을 읽었다' 는 완전히 분리되지 않는다 — 구성상 얽혀 있다.")
    say("* 동점 쌍 AUC 가 높게 유지되면 **(A) 원본 정답 가능성만 읽었다** 는 설명은 약해진다.")
    say("  그러나 (B) '변형 취약성' 이 확정되는 것은 아니다 — 난이도·주제·라벨 생성 절차의")
    say("  다른 성질을 읽었을 수 있다. 그 셋을 가르는 측정은 이 데이터에 없다.")
    say("* 동점 쌍이 적으면(여기서는 음성이 4개뿐) 그 AUC 자체가 불안정하다. null 과 같이 읽는다.")

    (AUD / "skywork_baseacc_strata.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (AUD / "skywork_baseacc_strata.json").write_text(json.dumps(dict(
        auc_all=float(a_all),
        base_acc_table={("%.3f" % v): dict(
            robust=int(y[np.isclose(ba, v)].sum()),
            spurious=int((1 - y[np.isclose(ba, v)]).sum())) for v in vals},
        robust_mean=float(ba[y == 1].mean()), spurious_mean=float(ba[y == 0].mean()),
        tie_auc=float(a_tie), tie_pairs=int(n_tie), diff_auc=float(a_dif),
        tie_null95=[float(np.percentile(nulls, 2.5)), float(np.percentile(nulls, 97.5))],
        tie_p=float((1 + int((nulls >= a_tie).sum())) / (1 + len(nulls))),
        metrics=out), ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n[기록] %s" % (AUD / "skywork_baseacc_strata.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
