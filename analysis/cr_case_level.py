"""Camera-ready — **모델별 사례(case) 단위 결과** (리뷰어 jEia 요청).

왜 필요한가: 본문 표는 전부 **문제(problem) 단위**다(공식 33). 그런데 과제의 예측 단위는
`(model_id, problem)` = **사례**이고, 채점기도 사례 단위로 센다. 두 단위를 섞어 적으면
"0.606 상수 기준선" 이 어느 단위의 수인지 읽는 사람이 알 수 없다. 그래서 같은 방법들을
**사례 단위로 다시** 재고, 모델별로 쪼개 적는다.

사례 = `train-main-v2` 의 라벨 있는 행(71). 문제 단위 라벨 33 은 그 행들을 문제별 다수결로
집계한 것이다(H2: 2개 이상 모델에 걸친 11문제가 11/11 모델 간 동일 → 두 단위의 정답지는
사실상 같고, 차이는 **행 가중치**에서만 온다).

방법 세 가지를 사례 단위로 낸다 — 전부 문제 텍스트에서 점수를 만들고 사례로 펼친다:
  (1) 상수 'all robust'            — 기준선
  (2) 길이 규칙 (출하된 lencal 임계) — 제출물과 **같은 임계**
  (3) 중간생성 프로브 (sub2048)    — 그 `model_id` **자신의** 가중치. 가중치 없는 모델은
      제출물과 같게 길이 규칙으로 떨어진다(gpt-oss-120b · Qwen3.5-4B).

실행: .venv/Scripts/python.exe analysis/cr_case_level.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from probe_final_eval import auc_of  # noqa: E402

ART = ROOT / "solutions" / "sub2048" / "artifacts" / "sub2048.json"
LEN = ROOT / "solutions" / "lencal" / "artifacts" / "lencal.json"
P = ROOT / "experiments" / "results" / "probe"
NPZ = {"Skywork/Skywork-OR1-Math-7B": "Skywork-OR1-Math-7B_org33.npz",
       "allenai/Olmo-3-7B-Think": "Olmo-3-7B-Think_org33.npz",
       "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": "DeepSeek-R1-0528-Qwen3-8B_org33.npz"}
OUT = []


def say(m=""):
    print(m, flush=True)
    OUT.append(m)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def norm(t):
    return " ".join(str(t).split())


def words_of(t):
    return max(1, len(str(t).split()))


def main():
    art = json.loads(ART.read_text(encoding="utf-8"))
    lab = json.loads(LEN.read_text(encoding="utf-8"))
    len_thr = float(lab["thr"])
    say("# 모델별 **사례(case) 단위** 결과 — 공식 train-main-v2")
    say("=" * 100)
    say(f"프로브 가중치 {ART.name} sha256[:16] {sha(ART)} · 길이 임계 {len_thr:.6f} ({LEN.name})")
    say("")

    d = pd.read_parquet(ROOT / "experiments/results/train-main-v2.parquet")
    d = d[d["is_robust"].notna()].copy()
    d["y"] = d["is_robust"].astype(bool).astype(int)
    d["txt"] = d["problem"].map(norm)
    say(f"라벨 있는 사례 **{len(d)}행** · 고유 문제 {d['txt'].nunique()} · 모델 {d['model_id'].nunique()}종")
    say(f"사례 단위 robust 비율 = 상수 'all robust' 정확도 = **{d['y'].mean():.4f}**")
    say("")

    #  문제 텍스트 -> 모델별 프로브 점수 (org33 특징에서 저장 가중치로 계산)
    probe = {}
    for mid, fn in NPZ.items():
        z = np.load(P / fn, allow_pickle=True)
        pm = art["per_model"][mid]
        #  org33 npz 는 층을 하나만 담고 키가 `X` 다(`layer` 로 어느 층인지 적혀 있다).
        assert int(z["layer"]) == int(pm["layer"]), f"{mid}: npz 층 {int(z['layer'])} != 가중치 층 {pm['layer']}"
        X = np.asarray(z["X"], float)
        Z = (X - np.asarray(pm["mean"])) / np.asarray(pm["scale"])
        Z = (Z - np.asarray(pm["pca_mean"])) @ np.asarray(pm["comps"]).T
        s = Z @ np.asarray(pm["coef"]) + float(pm["intercept"])
        probe[mid] = {norm(t): float(v) for t, v in zip(z["problems"], s)}
        say(f"   프로브 점수 확보 {mid:<40} {len(probe[mid])}문제 · 층 {pm['layer']} · thr {pm['thr']:+.4f}")
    say("")

    rows, miss = [], 0
    for _, r in d.iterrows():
        t, mid = r["txt"], r["model_id"]
        lw = -np.log(words_of(r["problem"]))
        pred_len = bool(lw >= len_thr)
        if mid in probe and t in probe[mid]:
            sc = probe[mid][t]
            pred_pr = bool(sc >= float(art["per_model"][mid]["thr"]))
            src = "probe"
        else:
            sc, pred_pr, src = float("nan"), pred_len, "fallback(length)"
            miss += 1
        rows.append(dict(model=mid, y=int(r["y"]), lw=lw, score=sc,
                         p_const=True, p_len=pred_len, p_probe=pred_pr, src=src))
    R = pd.DataFrame(rows)
    say(f"프로브 가중치 없는 사례 {miss}행 → 제출물과 같게 길이 규칙 폴백")
    say("")

    say("## 모델별 (사례 단위)")
    say(f"   {'model_id':<42}{'n':>4}{'robust':>8}{'상수':>8}{'길이':>8}{'프로브':>8}{'프로브AUC':>11}")
    say("   " + "-" * 89)
    per = {}
    for mid, g in R.groupby("model"):
        a_c = float((g["p_const"] == g["y"].astype(bool)).mean())
        a_l = float((g["p_len"] == g["y"].astype(bool)).mean())
        a_p = float((g["p_probe"] == g["y"].astype(bool)).mean())
        sc = g["score"].to_numpy()
        yy = g["y"].to_numpy()
        au = (float(auc_of(yy, sc)) if (not np.isnan(sc).any()) and len(set(yy.tolist())) > 1
              else float("nan"))
        tag = "" if mid in probe else "  (폴백)"
        say(f"   {mid:<42}{len(g):>4}{g['y'].mean():>8.3f}{a_c:>8.3f}{a_l:>8.3f}{a_p:>8.3f}"
            + (f"{au:>11.3f}" if not np.isnan(au) else f"{'—':>11}") + tag)
        per[mid] = dict(n=int(len(g)), robust_rate=float(g["y"].mean()), const=a_c,
                        length=a_l, probe=a_p, probe_auc=None if np.isnan(au) else au,
                        has_weights=mid in probe)
    say("   " + "-" * 89)
    tot = dict(n=int(len(R)),
               const=float((R["p_const"] == R["y"].astype(bool)).mean()),
               length=float((R["p_len"] == R["y"].astype(bool)).mean()),
               probe=float((R["p_probe"] == R["y"].astype(bool)).mean()))
    say(f"   {'전체 (사례 단위)':<42}{tot['n']:>4}{R['y'].mean():>8.3f}"
        f"{tot['const']:>8.3f}{tot['length']:>8.3f}{tot['probe']:>8.3f}")
    say("")
    say("## 같은 방법의 문제 단위 값 (본문 표와 맞대기)")
    say("   문제 단위 33행에서는 상수 0.606 · 길이(LOO 임계) 0.636 · 프로브(고정 임계) 0.505 였다.")
    say("   두 단위의 차이는 **행 가중치**다 — 사례 단위는 모델이 많이 나온 문제를 여러 번 센다.")
    say("")
    say("## 읽는 법")
    say("* 모델별 robust 비율이 다르면 상수 기준선도 모델마다 다르다 → '0.606' 을 전 모델에 쓰면 안 된다.")
    say("* 프로브 열은 **그 모델 자신의 가중치**다. 가중치 없는 모델은 길이 규칙과 같은 값이 나온다(폴백).")
    say("* 사례 수가 적은 모델(한 자리)에서는 정확도 한 칸이 0.1~0.3 을 움직인다 — 비교에 쓰지 않는다.")

    rep = ROOT / "experiments" / "results" / "cr_case_level.txt"
    rep.write_text("\n".join(OUT) + "\n", encoding="utf-8")
    (ROOT / "experiments" / "results" / "cr_case_level.json").write_text(
        json.dumps(dict(n_cases=int(len(R)), case_robust_rate=float(R["y"].mean()),
                        overall=tot, per_model=per, length_thr=len_thr),
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n저장 " + str(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
