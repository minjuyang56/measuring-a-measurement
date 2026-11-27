"""TASK 2-3 — 활성 예시 수집과 후보 의미. **라벨을 보지 않고** 먼저 본다.

### 토큰 단위는 없다 (TASK 2 의 첫 요구)
`inventory.txt` 결론: `h7/h14/h21/h28` 이 (30, 3584) 2차원이고 ids/logits 를 담은 npz 는 0개다.
Skywork 토큰 단위 활성값은 **저장돼 있지 않다**. 재생성 계획은 `probe_mechanism_gpu_plan.md` §1.

### 그래서 쓸 수 있는 가장 고운 해상도 = **16구간**(구간당 약 128토큰)
`*_gen2048_seg.npz` (30, 16, 3584) 가 이미 있다(#CMP4 산출). 복원한 방향 w 를 거기에 적용하면
**(문제 30) × (구간 16) = 480개 (텍스트, 기여) 쌍**이 나온다. 구간 경계는 `probe_seg.py` 와
**같은 `np.array_split`** 이므로 각 구간의 **원문을 정확히 디코드**할 수 있다.
**한계를 먼저 적는다: 이건 토큰 단위가 아니라 128토큰 단위다.** Anthropic 식 '최대 활성 토큰
문맥' 과 **다른 해상도**이고, 한 구간 안에서 무엇이 기여했는지는 가릴 수 없다.

### 라벨 차단 (TASK 3 의 요구)
후보 의미를 만드는 단계에서 robustness 라벨을 쓰지 않는다. 구체적으로
**문제 내부 중심화** `d[i,s] = c[i,s] − mean_s c[i,s]` 를 쓴다 — 문제 수준 성분(= 라벨과
상관된 부분)이 **구성상 제거**되므로, d 를 설명하는 것은 라벼과 무관한 '이 방향이 무엇에
반응하나' 다. 라벨은 **마지막 절에서만** 꺼낸다.

### 자동 범주는 사실이 아니라 **후보**다
정규식으로 세는 범주(수식·기호·연산·전이·수정·서식·위치)는 대리지표다. 통과한 것이 있어도
'검증된 의미' 로 적지 않는다.

실행: .venv/Scripts/python.exe audit/probe_mechanism/exemplars.py
출력: exemplars.txt · exemplars.json · exemplars_blind.json(라벨 없는 예시 덤프) ·
      exemplars_seg.csv
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AUD = Path(__file__).resolve().parent
RES = ROOT / "experiments/results"
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "solutions" / "h15A"))

from probe_final_eval import auc_of, resid                 # noqa: E402
from rename_collision import span_bodies, ALONE            # noqa: E402

NPZ = RES / "probe/Skywork-OR1-Math-7B_gen2048.npz"
SEG = RES / "probe/Skywork-OR1-Math-7B_gen2048_seg.npz"
GREEDY = RES / "runpod/genprobe/oi8q4v8ia3ojq0/out/Skywork-OR1-Math-7B_greedy.json"
WVEC = AUD / "direction_w.npz"
MODEL = "Skywork/Skywork-OR1-Math-7B"
NSEG, WIN = 16, 2048

MATH_SPAN = re.compile(r"\$[^$]*\$|\\\([^)]*\\\)|\\\[[^\]]*\\\]")
#  자동 범주 — 전부 **후보**다
CAT = {
    "eq_sign": re.compile(r"="),
    "arith_op": re.compile(r"[+\-*/]|\\times|\\cdot|\\div|\\frac"),
    "num_lit": re.compile(r"(?<![A-Za-z0-9])\d+"),
    "define": re.compile(r"\b(let|set|denote|define|suppose|assume)\b", re.I),
    "reference": re.compile(r"\b(from|since|because|therefore|thus|hence|so)\b", re.I),
    "transition": re.compile(r"\b(now|next|first|then|finally|step)\b", re.I),
    "correct": re.compile(r"\b(wait|actually|hmm+|mistake|wrong|error|recheck|recompute"
                          r"|re-?calculat\w*|verify|double[- ]check|hold on)\b", re.I),
    "fmt_newline": re.compile(r"\n"),
    "fmt_boxed": re.compile(r"\\boxed"),
    "fmt_latexcmd": re.compile(r"\\[A-Za-z]+"),
}


def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 4 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(np.argsort(np.argsort(a)).astype(float),
                             np.argsort(np.argsort(b)).astype(float))[0, 1])


def cats(t):
    n = max(1, len(t))
    o = {k: len(p.findall(t)) / (n / 1000.0) for k, p in CAT.items()}
    o["sym_distinct"] = float(len({x for b in span_bodies(t) for x in ALONE.findall(b)}))
    o["span_frac"] = sum(len(m.group(0)) for m in MATH_SPAN.finditer(t)) / n
    o["nchar"] = float(n)
    return o


def main():
    L = []

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("TASK 2-3 — 활성 예시와 후보 의미 (Skywork · 128토큰 구간 해상도)")
    say("=" * 100)
    say()
    say("## TASK 2 첫 요구 — 토큰 단위 활성값이 있나: **없다**")
    say("`h{7,14,21,28}` 이 (30, 3584) 2차원이고 ids/logits npz 0개(inventory.txt §3).")
    say("재생성 계획은 `probe_mechanism_gpu_plan.md` §1 (로컬 $0 · 3~5분). **실행하지 않았다.**")
    say("-> 가장 고운 대체 해상도는 **16구간(구간당 약 128토큰)** 이다. 이건 Anthropic 식")
    say("   '최대 활성 **토큰** 문맥' 과 해상도가 다르고, 구간 내부는 가릴 수 없다.")
    say()

    z = np.load(NPZ, allow_pickle=True)
    k8 = np.asarray(z["gen_k"]).astype(int) == 8
    y = np.asarray(z["y"]).astype(int)[k8]
    pidx = np.asarray(z["pidx"]).astype(int)[k8]
    words = np.asarray(z["words"], float)[k8]
    zs = np.load(SEG, allow_pickle=True)
    ntok = np.asarray(zs["n_tok"]).astype(int)
    wz = np.load(WVEC, allow_pickle=True)
    lay = int(wz["layer"][0])
    w = wz["w_descriptive"].astype(np.float64)
    b = float(wz["b_descriptive"][0])
    segs = zs["seg%d" % lay].astype(np.float64)
    say("방향: 기술용 전체적합 w (층 %d · C %g) · |w| = %.4f · **in-sample 적합임을 명시**"
        % (lay, float(wz["C"][0]), float(np.linalg.norm(w))))

    #  구간 기여 = w·x_s + b  (b 는 상수라 구간 간 비교에는 영향 없다)
    C = segs @ w + b
    say("구간 기여 C[i,s] = w·x_{i,s} + b · 모양 %s" % (C.shape,))

    #  구간 원문 디코드 (probe_seg.py 와 같은 분할)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    g = json.loads(GREEDY.read_text(encoding="utf-8"))
    g = g["rows"] if isinstance(g, dict) else g
    gp = {int(r["pidx"]): r for r in g if isinstance(r, dict) and "pidx" in r}
    TXT, RANGE = [], []
    for i, p in enumerate(pidx):
        ids = tok(gp[int(p)].get("greedy_text") or "", add_special_tokens=False)["input_ids"]
        ids = ids[:min(WIN, int(ntok[i]))]
        bounds = np.array_split(np.arange(len(ids)), NSEG)
        TXT.append([tok.decode([ids[j] for j in bd]) for bd in bounds])
        RANGE.append([(int(bd[0]), int(bd[-1])) for bd in bounds])
    say("구간 원문 디코드: 문제 %d × 구간 %d = **%d개 (텍스트, 기여) 쌍**"
        % (len(pidx), NSEG, len(pidx) * NSEG))
    say()

    say("## 해석 가능성의 전제 점검 — 이 방향은 위치에 따라 켜지고 꺼지는가")
    say()
    v_bet = float(np.var(C.mean(1)))
    v_wit = float(np.mean(np.var(C, axis=1)))
    say("기여의 **문제 간** 분산 %.3f vs **문제 안(구간)** 분산 %.3f -> 문제 간이 **%.1f배**"
        % (v_bet, v_wit, v_bet / max(1e-12, v_wit)))
    rng_in = C.max(1) - C.min(1)
    say("문제 안 기여 폭(최대−최소) 중앙 %.2f · 문제 간 평균기여 폭 %.2f"
        % (float(np.median(rng_in)), float(C.mean(1).max() - C.mean(1).min())))
    cc = np.corrcoef(C.T)
    off = cc[np.triu_indices(NSEG, 1)]
    say("구간끼리 기여 상관(120쌍) 중앙 **%+.3f**" % float(np.median(off)))
    say()
    say("-> Anthropic 식 '최대 활성 문맥' 해석은 **특징이 특정 문맥에서 켜진다**는 전제에 기댄다.")
    say("   문제 간 분산이 문제 안 분산을 압도하면 그 전제가 약해진다. 그래서 아래는")
    say("   **문제 내부 중심화** d[i,s] = C[i,s] − mean_s C[i,s] 로 본다 —")
    say("   문제 수준 성분(라벨과 상관된 부분)이 구성상 제거된다.")
    say()

    D = C - C.mean(1, keepdims=True)

    #  ── 라벨 차단 구간: 예시 수집 ──────────────────────────────
    say("## TASK 2 — 활성 예시 (상위·하위·중간) · **라벨 보지 않음** · 문제당 최대 1개")
    say()
    flat = [(float(D[i, s]), i, s) for i in range(len(pidx)) for s in range(NSEG)]
    flat.sort(key=lambda t: -t[0])

    def pick(src, k):
        out, seen = [], set()
        for v, i, s in src:
            if i in seen:
                continue
            seen.add(i)
            out.append((v, i, s))
            if len(out) >= k:
                break
        return out

    mid = sorted(flat, key=lambda t: abs(t[0]))
    groups = [("상위", pick(flat, 6)), ("하위", pick(list(reversed(flat)), 6)),
              ("중간(|d|최소)", pick(mid, 4))]
    blind = []
    for nm, grp in groups:
        say("### %s" % nm)
        for v, i, s in grp:
            t = TXT[i][s].replace("\n", "⏎")
            say("  d=%+.3f  구간 %2d/16  토큰 %d-%d  [문제 %d]"
                % (v, s, RANGE[i][s][0], RANGE[i][s][1], i))
            say("    %s" % (t[:240] + ("…" if len(t) > 240 else "")))
            blind.append(dict(group=nm, d=v, row=i, seg=s,
                              tok=list(RANGE[i][s]), text=TXT[i][s]))
        say()

    #  ── 자동 범주가 문제 내부 변동을 설명하나 ───────────────────
    say("## TASK 3 — 후보 범주가 **문제 내부 변동**을 설명하나 (라벨 미사용)")
    say()
    F = [[cats(TXT[i][s]) for s in range(NSEG)] for i in range(len(pidx))]
    keys = sorted(F[0][0].keys()) + ["seg_index"]
    say("%-16s %11s %13s %11s" % ("후보 범주", "ρ(d) 전체", "문제내 ρ 중앙", "문제내 ρ 부호일치"))
    say("-" * 72)
    rows_out = []
    for k in keys:
        if k == "seg_index":
            V = np.tile(np.arange(NSEG, dtype=float), (len(pidx), 1))
        else:
            V = np.array([[F[i][s][k] for s in range(NSEG)] for i in range(len(pidx))])
        r_all = sp(V.ravel(), D.ravel())
        per = [sp(V[i], D[i]) for i in range(len(pidx))]
        per = [v for v in per if not np.isnan(v)]
        med = float(np.median(per)) if per else float("nan")
        agree = (sum(1 for v in per if v > 0) / len(per)) if per else float("nan")
        say("%-16s %11s %13s %11s"
            % (k, "%+.3f" % r_all if not np.isnan(r_all) else "-",
               "%+.3f" % med if not np.isnan(med) else "-",
               "%.2f" % agree if not np.isnan(agree) else "-"))
        rows_out.append(dict(cat=k, rho_all=None if np.isnan(r_all) else r_all,
                             rho_within_median=None if np.isnan(med) else med,
                             sign_agree=None if np.isnan(agree) else agree, n_problems=len(per)))
    say()
    #  가족별 보정 — 문제 내부에서 d 를 섞는다(문제 효과를 보존하는 섞기)
    rng = np.random.default_rng(0)
    Vs = {}
    for k in keys:
        Vs[k] = (np.tile(np.arange(NSEG, dtype=float), (len(pidx), 1)) if k == "seg_index"
                 else np.array([[F[i][s][k] for s in range(NSEG)] for i in range(len(pidx))]))
    mx = []
    for _ in range(1000):
        Dp = np.stack([rng.permutation(D[i]) for i in range(len(pidx))])
        mx.append(max(abs(sp(Vs[k].ravel(), Dp.ravel())) for k in keys))
    band = float(np.percentile(mx, 95))
    say("가족별 최대통계량 순열(1000회, **문제 안에서만** d 섞기, 범주 %d개 동시): |ρ| > **%.3f**"
        % (len(keys), band))
    hit = [r["cat"] for r in rows_out
           if r["rho_all"] is not None and abs(r["rho_all"]) > band]
    say("  통과: %s" % (hit if hit else "**없음**"))
    say()

    #  ── 라벨 공개 ──────────────────────────────────────────────
    say("## 라벨은 여기서 처음 꺼낸다")
    say()
    say("문제 평균 기여 mean_s C[i,s] 의 AUC(라벨) = **%.4f** (= 전체 점수와 같은 양)"
        % auc_of(y, C.mean(1)))
    say("문제 내부 변동 폭(최대−최소)의 AUC(라벨) = %.4f · 표준편차의 AUC = %.4f"
        % (auc_of(y, rng_in), auc_of(y, C.std(1))))
    say("  -> 내부 변동 자체가 라벨을 가르면 '사건' 해석에 유리하다. 가르지 못하면 불리하다.")
    lw = np.log(np.maximum(1.0, words))
    say("길이 통제: ρ(문제 평균 기여, log 단어수) = %+.3f · 길이잔차 AUC = %.4f"
        % (sp(C.mean(1), lw), auc_of(y, resid(C.mean(1), lw))))
    say()
    say("## 한계 — 이 절의 모든 숫자에 붙는다")
    say("1. **128토큰 해상도**다. 토큰 단위가 아니므로 '무엇에 켜지나' 를 토큰으로 못 짚는다.")
    say("2. 방향 w 는 **전체 적합**(in-sample)이다. 폴드 방향 4개와 cos 0.86~0.88 이지만 같지 않다.")
    say("3. 자동 범주는 **대리지표**이고 검증된 의미가 아니다.")
    say("4. 문제 30개 · 구간 16개라 문제 내부 상관의 표본이 작다(문제당 16점).")

    with (AUD / "exemplars_seg.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["row", "pidx", "seg", "tok_lo", "tok_hi", "contrib", "within_centered"]
                    + sorted(F[0][0].keys()))
        for i in range(len(pidx)):
            for s in range(NSEG):
                wr.writerow([i, int(pidx[i]), s, RANGE[i][s][0], RANGE[i][s][1],
                             "%.6f" % C[i, s], "%.6f" % D[i, s]]
                            + ["%.6g" % F[i][s][k] for k in sorted(F[0][0].keys())])
    (AUD / "exemplars_blind.json").write_text(json.dumps(blind, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
    (AUD / "exemplars.json").write_text(json.dumps(
        dict(layer=lay, var_between=v_bet, var_within=v_wit,
             seg_corr_median=float(np.median(off)), band=band, pass_cats=hit,
             cats=rows_out, auc_mean=float(auc_of(y, C.mean(1))),
             auc_range=float(auc_of(y, rng_in)), auc_std=float(auc_of(y, C.std(1)))),
        ensure_ascii=False, indent=1), encoding="utf-8")
    (AUD / "exemplars.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "exemplars.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
