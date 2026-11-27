"""PHASE 1-2 — H1~H4 후보 특징으로 **고정된 OOF 프로브 점수**를 설명해 본다.

목표는 AUC 를 올리는 것이 **아니다**. "프로브가 무엇을 읽었나" 의 후보를 좁히고,
그중 어느 것도 살아남지 않으면 그것을 결과로 적는 것이다.

### 순환논리를 피하는 구조 (이 스크립트의 핵)
라벨은 사실상 rename 단일 유형 라벨이고(F-12), 프로브는 그 라벨을 맞히도록 학습됐다.
그러므로 "특징이 라벨과 상관된다" 와 "특징이 프로브 점수와 상관된다" 는 **둘 다 거의 자동**이다
(라벨을 설명하는 것은 무엇이든 점수도 설명한다). 그래서 네 층으로 나눠 적는다:

  (1) AUC(라벨)             — 라벨과의 연관. 자동일 수 있다.
  (2) rho(특징, 점수) 전체  — 점수와의 연관. (1) 에 끌려간다.
  (3) **rho(특징, 점수 | robust 행만)** — robust 26행에서 라벨은 **상수**다.
      그 안에서 점수를 설명하는 특징은 **라벨이 설명하지 못하는 점수 변동**을 설명한다.
      이게 '프로브가 라벨 정의를 넘어 무엇을 보는가' 의 유일한 비순환 창이다.
  (4) 통제 후 (3) — log(단어수)·log(전체 생성 토큰수)를 잔차화한 뒤 같은 값.

### 다중비교
특징을 **사후에 고안**했으므로 개별 p 를 쓰면 안 된다. **최대통계량 순열**로 가족별 보정한다:
순열마다 (3) 의 |rho| 를 전 특징에서 재고 그 **최댓값** 분포를 만든다 -> 95% 상단을 넘는
특징만 '통과' 로 적는다. 음성 대조군(쉼표 수·the 수·난수 5개)을 같은 가족에 넣어
보정이 실제로 작동하는지 본다.

### 측정 창 — 프로브가 본 그 구간만 본다
프로브는 풀이의 **앞 2048 토큰**을 평균했다(`n_sol_used`). 전체 풀이(최대 119k자)로 특징을
재면 **프로브가 보지 못한 텍스트**를 재는 것이다. 그래서 Skywork 토크나이저로 잘라
decode(ids[:n_sol_used]) 에서만 특징을 센다. (토크나이저만 로드 — GPU 0)

### H3 은 돌지 않는다
logit·logprob·엔트로피가 저장돼 있지 않다(inventory.txt 결론 2). 새 추론이 필요하므로
여기서는 '측정 불가' 로 적고 GPU 계획서로 넘긴다.

실행: .venv/Scripts/python.exe audit/probe_mechanism/hypotheses.py
출력: audit/probe_mechanism/hypotheses.txt · hypotheses.json · hypotheses_features.csv ·
      hypotheses_spans.json (H2 사건의 근거 구간 — 육안 확인용)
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

from probe_final_eval import auc_of, resid              # noqa: E402
from rename_collision import span_bodies, ALONE         # noqa: E402

PRED = ROOT / "audit/skywork_auc/skywork_auc_predictions.csv"
GREEDY = RES / "runpod/genprobe/oi8q4v8ia3ojq0/out/Skywork-OR1-Math-7B_greedy.json"
MODEL = "Skywork/Skywork-OR1-Math-7B"
MATH_SPAN = re.compile(r"\$[^$]*\$|\\\([^)]*\\\)|\\\[[^\]]*\\\]")
LATEX_CMD = re.compile(r"\\[A-Za-z]+")

#  H2 사건 후보 — 전부 **자동**이고 수학적 검증이 안 된 대리지표다.
H2_PAT = {
    "wait": re.compile(r"\bwait\b", re.I),
    "recheck": re.compile(r"\b(re-?check|recompute|re-?calculat\w*|verify|double[- ]check)\b", re.I),
    "mistake": re.compile(r"\b(mistake|wrong|error|incorrect|not right)\b", re.I),
    "hmm": re.compile(r"\b(hmm+|actually|hold on)\b", re.I),
    "retry": re.compile(r"\b(let me try|another (approach|way)|alternativ\w*)\b", re.I),
}
NEG_PAT = {
    "comma": re.compile(r","),
    "the": re.compile(r"\bthe\b", re.I),
    "period": re.compile(r"\."),
}


def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 4 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def _depth(s):
    d = m = 0
    for ch in s:
        if ch == "{":
            d += 1
            m = max(m, d)
        elif ch == "}":
            d = max(0, d - 1)
    return m


def feats(win):
    """프로브가 본 창(window) 텍스트에서 후보 특징을 센다. 전부 **대리지표**다."""
    o = {}
    bodies = list(span_bodies(win))
    span_chars = sum(len(m.group(0)) for m in MATH_SPAN.finditer(win))
    nchar = max(1, len(win))

    #  H1 — 기호·역할. 개수를 '역할 안정성' 과 같은 것으로 보지 않는다.
    syms = [x for b in bodies for x in ALONE.findall(b)]
    uniq = sorted(set(syms))
    o["h1_n_sym_distinct"] = float(len(uniq))
    o["h1_sym_occ"] = float(len(syms))
    o["h1_sym_reuse"] = len(syms) / max(1, len(uniq))
    o["h1_n_eq"] = float(sum(b.count("=") for b in bodies))
    o["h1_n_subst"] = float(len(re.findall(r"\b(let|set|denote|substitut\w*|plug)\b", win, re.I)))
    o["h1_span_frac"] = span_chars / nchar
    ds = []
    for x in uniq:
        hits = [m.start() for b in bodies for m in re.finditer(re.escape(x), b)]
        if len(hits) >= 2:
            ds.append((max(hits) - min(hits)) / nchar)
    o["h1_sym_span_mean"] = float(np.mean(ds)) if ds else 0.0

    #  H2 — 불안정 사건 후보 (자동·미검증)
    tot = 0
    for k, pat in H2_PAT.items():
        n = len(pat.findall(win))
        o["h2_" + k] = float(n)
        tot += n
    o["h2_total"] = float(tot)
    o["h2_per_kchar"] = tot / (nchar / 1000.0)

    #  H4 — 구조·아티팩트
    o["h4_nat_frac"] = 1.0 - o["h1_span_frac"]
    o["h4_n_latex_distinct"] = float(len(set(LATEX_CMD.findall(win))))
    o["h4_max_brace_depth"] = float(_depth(win))
    o["h4_n_boxed"] = float(win.count("\\boxed"))
    tail = win[-600:]
    reps = [tail.count(tail[i:i + 48]) for i in range(0, max(1, len(tail) - 48), 48)]
    o["h4_tail_repeat"] = float(max(reps) if reps else 1)

    #  음성 대조군 — 수학과 무관한 텍스트 성질
    for k, pat in NEG_PAT.items():
        o["neg_" + k] = len(pat.findall(win)) / (nchar / 1000.0)
    return o


def main():
    L = []

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("PHASE 1-2 — H1~H4 후보 특징 vs 고정 OOF 프로브 점수 (Skywork 30행)")
    say("=" * 104)
    say("GPU 0 · 토크나이저만 로드 · 원본 수정 없음 · **전부 탐색(사후 고안 특징)**")
    say()

    rows = list(csv.DictReader(PRED.open(encoding="utf-8")))
    y = np.array([int(r["label_orig"]) for r in rows])
    s = np.array([float(r["oof_score"]) for r in rows])
    pidx = [int(r["pidx"]) for r in rows]
    nsol = [int(r["n_sol_used"]) for r in rows]
    words = np.array([float(r["words"]) for r in rows])
    ntok = np.array([float(r["n_tok"]) for r in rows])
    say("고정 입력 확인: n=%d (robust %d / spurious %d) · AUC(점수,라벨) = **%.4f**"
        % (len(y), int(y.sum()), int((1 - y).sum()), auc_of(y, s)))
    say("  (0.9808 과 같아야 한다 — 같은 OOF 점수 파일을 쓴다는 확인)")
    say()

    g = json.loads(GREEDY.read_text(encoding="utf-8"))
    g = g["rows"] if isinstance(g, dict) else g
    gp = {int(r["pidx"]): r for r in g if isinstance(r, dict) and "pidx" in r}
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    wins, spans, full = [], {}, []
    for p, nu in zip(pidx, nsol):
        txt = gp[p].get("greedy_text") or ""
        full.append(len(txt))
        ids = tok(txt, add_special_tokens=False)["input_ids"][:nu]
        w = tok.decode(ids)
        wins.append(w)
        hit = []
        for k, pat in H2_PAT.items():
            for m in list(pat.finditer(w))[:3]:
                hit.append({"kind": k, "at": int(m.start()),
                            "span": w[max(0, m.start() - 90):m.start() + 110]})
        spans[str(p)] = hit
    say("창 복원: 프로브가 평균한 **앞 %d~%d 토큰**을 디코드해 특징을 센다 (전체 풀이가 아니다)."
        % (min(nsol), max(nsol)))
    mw, mf = np.median([len(w) for w in wins]), np.median(full)
    say("  창 문자수 중앙 %d · 전체 풀이 문자수 중앙 %d -> 전체의 **%.0f%%** 만 본다"
        % (int(mw), int(mf), 100 * mw / max(1.0, mf)))
    say()

    F = [feats(w) for w in wins]
    names = sorted(F[0].keys())
    rng0 = np.random.default_rng(7)
    for j in range(5):
        nm = "neg_rand%d" % j
        v = rng0.standard_normal(len(F))
        for i, d in enumerate(F):
            d[nm] = float(v[i])
        names.append(nm)
    X = {n: np.array([d[n] for d in F], float) for n in names}

    rob = y == 1
    ctrl = [np.log(np.maximum(1.0, words)), np.log(np.maximum(1.0, ntok))]

    def ctl(v, m):
        r = v[m]
        for c in ctrl:
            r = resid(r, c[m])
        return r

    s_rob_ctl = ctl(s, rob)
    obs = {}
    for n in names:
        v = X[n]
        obs[n] = dict(auc=auc_of(y, v), rho_all=sp(v, s), rho_rob=sp(v[rob], s[rob]),
                      rho_rob_ctl=sp(ctl(v, rob), s_rob_ctl))

    #  가족별 최대통계량 순열 — robust 행 안에서 점수를 섞는다
    rng = np.random.default_rng(0)
    sr = s[rob]
    Vr = {n: X[n][rob] for n in names}
    Vc = {n: ctl(X[n], rob) for n in names}
    mx, mxc = [], []
    for _ in range(2000):
        perm = rng.permutation(sr)
        pc = resid(resid(perm, ctrl[0][rob]), ctrl[1][rob])
        a = b = 0.0
        for n in names:
            r1 = sp(Vr[n], perm)
            if not np.isnan(r1):
                a = max(a, abs(r1))
            r2 = sp(Vc[n], pc)
            if not np.isnan(r2):
                b = max(b, abs(r2))
        mx.append(a)
        mxc.append(b)
    fw = float(np.percentile(mx, 95))
    fwc = float(np.percentile(mxc, 95))

    say("## 결과 — 네 층으로 분리 (특징 %d개, 음성 대조군 8개 포함)" % len(names))
    say()
    say("%-22s %9s %11s %14s %16s"
        % ("특징", "AUC(라벨)", "ρ(점수)전체", "**ρ|robust**", "ρ|robust 통제후"))
    say("-" * 104)
    order = sorted(names, key=lambda n: -(abs(obs[n]["rho_rob"])
                                          if not np.isnan(obs[n]["rho_rob"]) else 0.0))
    for n in order:
        o = obs[n]
        f1 = " ▲" if (not np.isnan(o["rho_rob"]) and abs(o["rho_rob"]) > fw) else "  "
        f2 = " ▲" if (not np.isnan(o["rho_rob_ctl"]) and abs(o["rho_rob_ctl"]) > fwc) else "  "
        fmt = lambda v: ("%+.3f" % v) if not np.isnan(v) else "-"
        say("%-22s %9.3f %11s %12s%s %14s%s"
            % (n, o["auc"], fmt(o["rho_all"]), fmt(o["rho_rob"]), f1,
               fmt(o["rho_rob_ctl"]), f2))
    say()
    say("가족별 최대통계량 순열(2000회, robust %d행 안에서 점수 섞기) 95%% 상단:" % int(rob.sum()))
    say("  통제 없음 |ρ| > **%.3f** 이면 ▲ · 통제 후 |ρ| > **%.3f** 이면 ▲" % (fw, fwc))
    npass = [n for n in names if not np.isnan(obs[n]["rho_rob"]) and abs(obs[n]["rho_rob"]) > fw]
    npassc = [n for n in names
              if not np.isnan(obs[n]["rho_rob_ctl"]) and abs(obs[n]["rho_rob_ctl"]) > fwc]
    say("  통과: 통제 없음 **%d개** %s · 통제 후 **%d개** %s"
        % (len(npass), npass if npass else "", len(npassc), npassc if npassc else ""))
    negp = [n for n in npass if n.startswith("neg_")]
    say("  음성 대조군 통과: %s" % (negp if negp else "없음 (보정 작동)"))
    say()
    say("## H3 — **측정 불가**")
    say("Skywork 의 토큰 logprob·엔트로피가 저장돼 있지 않다(inventory.txt 결론 2).")
    say("새 추론이 필요하므로 GPU 계획서로 넘긴다. 여기서 대리지표로 때우지 않는다.")
    say()
    say("## 읽는 법 — 무엇이 자동이고 무엇이 아닌가")
    say("* `AUC(라벨)` 와 `ρ(점수)전체` 는 서로 끌려간다(프로브가 라벨을 맞히므로).")
    say("  큰 값이 나와도 '프로브가 그 특징을 쓴다' 는 증거가 **아니다**.")
    say("* **`ρ|robust`** 만 비순환이다 — 그 %d행에서 라벨은 상수이므로, 거기서 점수를 설명하는"
        % int(rob.sum()))
    say("  특징은 라벨 정의가 설명하지 못하는 점수 변동을 설명한다.")
    say("* H2 지표는 **자동이고 수학적으로 검증되지 않았다**. 'wait' 가 실제 오류 수정인지")
    say("  수사적 표현인지 구분하지 않는다 -> `hypotheses_spans.json` 의 근거 구간을 눈으로 봐야 한다.")
    say("* `h1_n_sym_distinct` 를 '기호 역할 안정성' 으로 읽지 않는다. 개수는 개수다.")

    with (AUD / "hypotheses_features.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["pidx", "label", "oof_score"] + names)
        for i, p in enumerate(pidx):
            w.writerow([p, int(y[i]), "%.6f" % s[i]] + ["%.6g" % X[n][i] for n in names])
    (AUD / "hypotheses_spans.json").write_text(json.dumps(spans, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
    blob = dict(n=len(y), auc_check=float(auc_of(y, s)), fw95=fw, fw95_ctl=fwc,
                pass_raw=npass, pass_ctl=npassc, neg_pass=negp,
                obs={n: {k: (None if np.isnan(v) else float(v)) for k, v in o.items()}
                     for n, o in obs.items()})
    (AUD / "hypotheses.json").write_text(json.dumps(blob, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    (AUD / "hypotheses.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "hypotheses.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
