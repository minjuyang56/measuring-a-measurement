"""지표 4 — 라벨 해상도(k)에 대한 안정성. 사전등록: prereg/COMMON.md 지표 4.

"`n_fin`·`n_hit` 에서 k 를 2/4/6/8 로 부분 샘플링해 라벨을 다시 만들고 (seed 20개)
 시험지 A AUC 의 표준편차를 낸다."

부분 샘플링은 **초기하분포**다 — 이미 돌린 8개 샘플 중 k2 개를 비복원으로 고르는 것이
"k2 로 돌렸다면" 의 정확한 시뮬레이션이다(샘플은 서로 독립이므로).
원본과 변형 유형마다 따로 뽑는다(`var_detail[kind].n_hit` 가 정수로 저장돼 있다).

라벨 재계산은 생성 규칙 그대로:
    base_acc2 = n_hit2/k2 · var_acc2[t] = n_hit2[t]/k2
    max_drop2 = base_acc2 − min_t var_acc2[t]
    label2    = 1 (md2 <= 0.10) · 0 (md2 >= 0.25) · 제외 (사이)
    soft2     = clip(base_acc2 − md2, 0, 1)

k2=8 은 원본과 같아 분산이 0 이다 → 기준점.
M2 의 신뢰도 가중은 k 에 의존하므로 **그 k2 로 다시 계산한다**(aaai_probe.GEN_K 를 바꾼다).

실행: .venv/Scripts/python.exe analysis/aaai_stability.py [--seeds 20]
출력: experiments/results/aaai/stability.json · aaai_stability_report.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
OUT = ROOT / "experiments/results/aaai"

import aaai_data as D          # noqa: E402
import aaai_probe as P         # noqa: E402
from probe_final_eval import auc_of  # noqa: E402

KS = [2, 4, 6, 8]
LO, HI = D.LO, D.HI


def kind_hits(model):
    """모델별 (행 순서대로) 변형 유형별 n_hit 정수 배열."""
    idx = D._label_index(model)
    tr = D.load_train(model)
    out = []
    for t in tr["text"]:
        vd = idx[t].get("var_detail") or {}
        out.append({k: int(v["n_hit"]) for k, v in vd.items()})
    return tr, out


def relabel(tr, khits, kk, rng):
    """k2 로 부분추출해 라벨을 다시 만든다. 반환: (쓸 행 마스크, y2, soft2)."""
    n = len(tr["y"])
    base_hit = np.rint(tr["n_hit"]).astype(int)
    y = np.full(n, -1)
    soft = np.zeros(n)
    for i in range(n):
        if kk == 8:                                     # 원본 그대로 (분산 0)
            b = base_hit[i] / 8.0
            vs = [v / 8.0 for v in khits[i].values()]
        else:
            b = rng.hypergeometric(base_hit[i], 8 - base_hit[i], kk) / kk
            vs = [rng.hypergeometric(h, 8 - h, kk) / kk for h in khits[i].values()]
        if not vs:
            continue
        md = b - min(vs)
        soft[i] = float(np.clip(b - md, 0.0, 1.0))
        y[i] = 1 if md <= LO else (0 if md >= HI else -1)
    return y >= 0, y, soft


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="b0,m1,m2,m3,m5")
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    variants = [v.strip() for v in a.variants.split(",") if v.strip()]

    L, res = [], {}

    def say(s=""):
        print(s, flush=True)
        L.append(s)

    say("지표 4 — 라벨 해상도 안정성 (사전등록 prereg/COMMON.md 지표 4)")
    say("k2 를 초기하분포로 부분추출 -> 라벨 재계산 -> 시험지 A AUC. seed %d개" % a.seeds)
    say("=" * 92)

    data = {}
    for m in D.MODELS:
        tr, kh = kind_hits(m)
        te = D.load_testA(m)
        D.check_no_leak(tr, te)
        data[m] = (tr, kh, te)
        say("%-28s 학습 %d행 · 유형수 %s · 시험지A %d행"
            % (m, len(tr["y"]), sorted({len(d) for d in kh}), len(te["y"])))
    say()

    # (a) 라벨 자체의 안정성 — 분류기와 무관
    say("## (a) 라벨 자체 — k2 를 내리면 라벨이 얼마나 바뀌나")
    say()
    say("%-28s %3s  %-15s %-17s %s" % ("모델", "k2", "라벨 남는 수", "k=8 과 불일치", "spurious 비율"))
    say("-" * 86)
    lab_stab = {}
    for m in D.MODELS:
        tr, kh, _ = data[m]
        y8 = tr["y"]
        for kk in KS:
            ns, dis, sp = [], [], []
            for s in range(a.seeds if kk < 8 else 1):
                rng = np.random.default_rng(1000 * kk + s)
                keep, y, _ = relabel(tr, kh, kk, rng)
                ns.append(int(keep.sum()))
                both = keep & (y8 >= 0)
                dis.append(float(np.mean(y[both] != y8[both])) if both.any() else np.nan)
                sp.append(float(1 - y[keep].mean()) if keep.any() else np.nan)
            lab_stab["%s|%d" % (m, kk)] = dict(n=float(np.mean(ns)), dis=float(np.nanmean(dis)),
                                               sp=float(np.nanmean(sp)))
            say("%-28s %3d  %5.1f +- %-6.1f %5.1f%% +- %-7.1f %5.1f%%"
                % (m, kk, np.mean(ns), np.std(ns), 100 * np.nanmean(dis),
                   100 * np.nanstd(dis), 100 * np.nanmean(sp)))
    say()

    # (b) 방법별 시험지 A AUC 의 퍼짐
    say("## (b) 방법별 — 같은 라벨 흔들림에서 시험지 A AUC 가 얼마나 흔들리나")
    say()
    for v in variants:
        say("### 변종 %s" % v.upper())
        say("%-28s %3s  %-20s %-18s %s" % ("모델", "k2", "AUC 평균 +- 표준편차", "95% 범위", "유효 seed"))
        say("-" * 92)
        for m in D.MODELS:
            tr, kh, te = data[m]
            for kk in KS:
                P.GEN_K = float(kk)                    # M2 가중치는 그 k2 로 계산
                aucs = []
                for s in range(a.seeds if kk < 8 else 1):
                    rng = np.random.default_rng(1000 * kk + s)
                    keep, y, soft = relabel(tr, kh, kk, rng)
                    if keep.sum() < 8 or len(set(y[keep].tolist())) < 2:
                        continue
                    if min(np.bincount(y[keep], minlength=2)) < 2:
                        continue
                    sub = dict(X=tr["X"][keep], y=y[keep], soft=soft[keep],
                               words=tr["words"][keep])
                    sc, _, _ = P.test_a(sub, te, v, seed=0)
                    aa = auc_of(te["y"], sc)
                    if not np.isnan(aa):
                        aucs.append(float(aa))
                if aucs:
                    q = (np.percentile(aucs, [2.5, 97.5]) if len(aucs) > 2
                         else [min(aucs), max(aucs)])
                    res["%s|%s|%d" % (v, m, kk)] = dict(mean=float(np.mean(aucs)),
                                                        sd=float(np.std(aucs)),
                                                        lo=float(q[0]), hi=float(q[1]),
                                                        n_seed=len(aucs), aucs=aucs)
                    say("%-28s %3d  %.3f +- %.3f       [%.3f, %.3f]      %d"
                        % (m, kk, np.mean(aucs), np.std(aucs), q[0], q[1], len(aucs)))
                else:
                    say("%-28s %3d  (유효 seed 0 — 라벨이 한 클래스)" % (m, kk))
        say()
    P.GEN_K = 8.0

    # (c) 요약
    say("## (c) 요약 — 모델평균 시험지 A AUC (k2 별, +- 는 모델별 표준편차의 평균)")
    say()
    say("%-6s %s" % ("변종", "".join("%16s" % ("k2=%d" % k) for k in KS)))
    say("-" * 72)
    for v in variants:
        cells = []
        for kk in KS:
            ks = ["%s|%s|%d" % (v, m, kk) for m in D.MODELS]
            vals = [res[k]["mean"] for k in ks if k in res]
            sds = [res[k]["sd"] for k in ks if k in res]
            cells.append("%.3f+-%.3f" % (np.mean(vals), np.mean(sds)) if vals else "—")
        say("%-6s %s" % (v.upper(), "".join("%16s" % c for c in cells)))
    say()
    say("읽는 법: k2=8 은 원본 라벨이라 표준편차가 0 이다(기준점). k2 를 내리면 (a) 라벨이")
    say("뒤집히고 (b) 그 흔들림이 시험지 A 점수로 전달된다. 표준편차가 방법별로 다르면")
    say("'라벨 잡음에 덜 흔들리는 학습법' 이라는 주장이 성립하고, 같으면 성립하지 않는다.")
    say()
    say("## 한계 — 이 측정은 **조건부**이고 흔들림을 적게 잡는다")
    say()
    say("여기 쓰는 행은 이미 k=8 에서 (i) base_acc >= 0.5 선별과 (ii) 중간대역(0.10,0.25)")
    say("제외를 통과한 것들이다. 진짜 'k2 로 돌렸다면' 은 **다른 문제집합**이 채택되고")
    say("다른 문제가 제외된다. 즉 이 표는 '같은 문제들을 더 적은 샘플로 라벨링했다면' 이고")
    say("문제 선별의 흔들림은 빠져 있다 -> 실제 불안정성의 **하한**이다.")
    say()
    say("격자 효과도 적어 둔다: md 의 해상도가 1/k2 이므로 중간대역(0.10,0.25)에 걸리는 값이")
    say("k2=2(0, 0.5, 1) 와 k2=4(0, 0.25, ...) 에서는 **하나도 없다** -> 제외가 0 이 되고,")
    say("k2=6(1/6=0.167) · k2=8(0.125) 에서는 생긴다. 라벨 '남는 수' 가 k2 에 단조가 아닌")
    say("이유가 그것이고, 이것 자체가 해상도가 라벨 정의를 바꾼다는 증거다.")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT.parent / "aaai_stability_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (OUT / "stability.json").write_text(
        json.dumps(dict(auc=res, labels=lab_stab), ensure_ascii=False, indent=1),
        encoding="utf-8")
    print("\n[기록] %s" % (OUT.parent / "aaai_stability_report.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
