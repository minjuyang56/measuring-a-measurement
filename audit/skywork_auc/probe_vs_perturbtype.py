"""프로브 점수를 **섭동 유형별 실패**와 대조한다 — '수학적 추론 안정성' 인가 '문제 유형' 인가.

민주 정리: "원본 정답률만으로 설명되지 않는 무엇인가가 있다는 것까지만 알아냈고,
그 무엇이 수학적 추론 안정성인지 단순한 문제 유형인지 아직 모른다."

이 스크립트가 그 둘을 가르려고 보는 것 (추가 GPU 추론 0 · 이미 저장된 메타데이터만):

  (1) **유형별 하락** drop_t = base_acc − var_acc_t  (t = rename · typos · distract)
      프로브 점수가 세 유형의 하락과 **고르게** 상관되면 '유형을 넘는 안정성' 쪽이고,
      한 유형에만 붙으면 그 유형이 건드리는 **표면 성질**을 읽는 쪽이다.
      (rename = 수식 기호 치환 · typos = 수식 밖 오타 · distract = 숫자 없는 문장 덧붙이기)

  (2) **유형별 이진 라벨**에 대한 AUC — 유형 t 가 그 문제를 무너뜨렸나.

  (3) **문제 유형(subject)** 대조. MATH 의 subject 가 라벨 JSON 에 있다.
      라벨이 subject 에 쏠려 있고 프로브 점수도 subject 로 갈리면 '단순한 문제 유형' 설명이 산다.
      `level` 은 이 셋에서 전부 Level 5 라 **분산이 0** — 설명 변수가 못 된다(그 사실도 적는다).

  (4) subject 를 고정한 쌍(**subject 동점 쌍**)의 AUC — F-11 의 base_acc 동점 쌍과 같은 수법.

세 모델 전부 본다. **Skywork 는 spurious 가 4개**라 유형 대조가 4개 사건에 얹힌다 —
spurious 10개인 Olmo 가 검정력이 가장 좋다. 셋을 같이 적어 모델 간 일치를 본다.

실행: .venv/Scripts/python.exe audit/skywork_auc/probe_vs_perturbtype.py
출력: audit/skywork_auc/probe_vs_perturbtype.txt · .json
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
AUD = Path(__file__).resolve().parent
RES = ROOT / "experiments/results"

from probe_final_eval import auc_of, make_plan, nested_scores   # noqa: E402

LO, HI = 0.10, 0.25
KINDS = ("rename", "typos", "distract")

#  (별칭, 특징 npz, 라벨 JSON) — 라벨 출처는 aaai_data.LABEL_SRC 와 같게 못 박는다
PANELS = [
    ("Skywork", "Skywork-OR1-Math-7B_gen2048.npz",
     "runpod/labelgen32k/pj7vh1qllei51i/out/Skywork-OR1-Math-7B_off40_v2_labels.json"),
    ("Olmo", "Olmo-3-7B-Think_gen2048.npz",
     "runpod/labelgen32k/ofclt769pgvn6u/out/Olmo-3-7B-Think_v3_labels.json"),
    ("DeepSeek", "DeepSeek-R1-0528-Qwen3-8B_gen2048_supp.npz",
     "runpod/labelgen32k/mbpc29h3v7um64/out/DeepSeek-R1-0528-Qwen3-8B_off40_v2_labels.json"),
]


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def pair_auc(y, s, ok=None):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    c = t = n = 0
    for i in pos:
        for j in neg:
            if ok is not None and not ok(i, j):
                continue
            n += 1
            c += int(s[i] > s[j])
            t += int(s[i] == s[j])
    return ((c + 0.5 * t) / n if n else float("nan")), n


def main():
    L, blob = [], {}

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("프로브 점수 vs 섭동 유형별 실패 — '추론 안정성' 인가 '문제 유형' 인가")
    say("=" * 100)
    say("추가 GPU 추론 0 · 저장된 메타데이터만 · 원본 수정 없음")
    say()

    for alias, npz, labrel in PANELS:
        p = RES / "probe" / npz
        q = RES / labrel
        if not p.exists() or not q.exists():
            say("## %s — 파일 없음 (%s / %s)" % (alias, p.name, q.name)); say(); continue
        z = np.load(p, allow_pickle=True)
        k8 = np.asarray(z["gen_k"]).astype(int) == 8
        y = np.asarray(z["y"]).astype(int)[k8]
        layers = [int(v) for v in z["layers"]]
        feats = {l: z["h%d" % l][k8] for l in layers}
        txt = [norm(t) for t in np.asarray(z["problems"])[k8]]
        plan = make_plan(feats, y, layers, 5, 0)
        if plan is None:
            say("## %s — 폴드 생성 불가" % alias); say(); continue
        s, _ = nested_scores(y, layers, plan)

        rows = json.loads(q.read_text(encoding="utf-8"))
        idx = {norm(r["problem"]): r for r in rows if isinstance(r, dict) and "problem" in r}
        miss = [t for t in txt if t not in idx]
        if miss:
            say("## %s — 라벨 매칭 실패 %d/%d, 건너뛴다" % (alias, len(miss), len(txt)))
            say(); continue

        ba = np.array([float(idx[t]["base_acc"]) for t in txt])
        va = {k: np.array([float((idx[t].get("var_acc") or {}).get(k, np.nan)) for t in txt])
              for k in KINDS}
        drop = {k: ba - va[k] for k in KINDS}
        worst = [idx[t].get("worst_kind") for t in txt]
        subj = [idx[t].get("subject") for t in txt]
        lvl = [idx[t].get("level") for t in txt]

        say("#" * 100)
        say("## %s — n=%d (robust %d / spurious %d) · 프로브 AUC **%.3f**"
            % (alias, len(y), int(y.sum()), int((1 - y).sum()), auc_of(y, s)))
        say()

        # (1)(2) 유형별
        say("### 유형별 하락과 프로브의 관계")
        say()
        say("%-10s %8s %8s %9s %10s %12s %s"
            % ("유형", "결측", "무너짐", "평균하락", "최대하락", "rho(점수,하락)", "AUC(유형이 버팀)"))
        say("-" * 92)
        per = {}
        for k in KINDS:
            d = drop[k]
            fin = ~np.isnan(d)
            brk = fin & (d >= HI)
            yk = np.where(d <= LO, 1, np.where(d >= HI, 0, -1))
            ok = fin & (yk >= 0)
            a_k = (auc_of(yk[ok], s[ok]) if ok.sum() >= 4 and len(set(yk[ok].tolist())) > 1
                   else float("nan"))
            rho = spearman(s[fin], d[fin])
            per[k] = dict(n_missing=int((~fin).sum()), n_broken=int(brk.sum()),
                          mean_drop=float(np.nanmean(d)), max_drop=float(np.nanmax(d)),
                          rho=rho, auc=float(a_k) if not np.isnan(a_k) else None,
                          n_auc=int(ok.sum()))
            say("%-10s %8d %8d %9.3f %10.3f %12s %s"
                % (k, int((~fin).sum()), int(brk.sum()), np.nanmean(d), np.nanmax(d),
                   ("%+.3f" % rho) if not np.isnan(rho) else "-",
                   ("%.3f (n=%d)" % (a_k, int(ok.sum()))) if not np.isnan(a_k) else "판정 불가"))
        say()
        say("worst_kind 분포: %s" % dict(Counter(worst)))
        say("spurious 를 결정한 유형: %s"
            % dict(Counter(w for w, yy in zip(worst, y) if yy == 0)))
        say()
        rhos = [per[k]["rho"] for k in KINDS if not np.isnan(per[k]["rho"])]
        if len(rhos) == 3:
            say("세 유형의 rho: %s -> 부호 일치 %s · 범위 %.3f"
                % (["%+.3f" % r for r in rhos],
                   "예" if len({r > 0 for r in rhos}) == 1 else "**아니오**",
                   max(rhos) - min(rhos)))
            say("  (고르게 음수면 '유형을 넘는 안정성' 쪽 · 한 유형만 강하면 그 유형의 표면 성질 쪽)")
        say()

        # (3) subject / level
        say("### 문제 유형(subject·level) 대조")
        say()
        say("level 분포: %s%s" % (dict(Counter(lvl)),
                                 "  -> **분산 0, 설명 변수 불가**" if len(set(lvl)) == 1 else ""))
        say()
        say("%-24s %6s %8s %9s %12s" % ("subject", "n", "robust", "spurious", "프로브 점수 중앙"))
        say("-" * 66)
        for sj in sorted(set(subj), key=lambda x: str(x)):
            m = np.array([x == sj for x in subj])
            say("%-24s %6d %8d %9d %12.3f"
                % (str(sj), int(m.sum()), int(y[m].sum()), int((1 - y[m]).sum()),
                   float(np.median(s[m]))))
        say()
        #  subject 가 라벨을 얼마나 설명하나 — subject 최빈 라벨로만 맞히는 정확도
        best = 0
        for sj in set(subj):
            m = np.array([x == sj for x in subj])
            best += max(int(y[m].sum()), int((1 - y[m]).sum()))
        say("subject 만으로 최선 예측 정확도 = %d/%d = %.3f (상수 예측 %.3f)"
            % (best, len(y), best / len(y), max(y.mean(), 1 - y.mean())))
        #  subject 를 숫자로 바꿔 프로브 점수와의 연관 (eta^2)
        gm = s.mean()
        ss_b = sum(((s[np.array([x == sj for x in subj])].mean() - gm) ** 2)
                   * int(np.array([x == sj for x in subj]).sum()) for sj in set(subj))
        eta2 = float(ss_b / max(1e-12, ((s - gm) ** 2).sum()))
        say("프로브 점수의 subject 설명분산 eta^2 = **%.3f**" % eta2)
        say()

        # (4) subject 동점 쌍
        a_t, n_t = pair_auc(y, s, lambda i, j: subj[i] == subj[j])
        a_d, n_d = pair_auc(y, s, lambda i, j: subj[i] != subj[j])
        say("### subject 동점 쌍 (F-11 과 같은 수법)")
        say()
        say("전체 쌍 %d = subject 동점 **%d** + 다름 %d" % (n_t + n_d, n_t, n_d))
        say("  동점 쌍 AUC = **%s** · 다른 쌍 AUC = %s"
            % (("%.4f" % a_t) if not np.isnan(a_t) else "판정 불가",
               ("%.4f" % a_d) if not np.isnan(a_d) else "판정 불가"))
        if n_t >= 5 and not np.isnan(a_t):
            rng = np.random.default_rng(0)
            nl = []
            for _ in range(2000):
                yp = rng.permutation(y)
                v, nn = pair_auc(yp, s, lambda i, j: subj[i] == subj[j])
                if nn >= 5 and not np.isnan(v):
                    nl.append(v)
            nl = np.array(nl)
            say("  셔플 null 95%% [%.3f, %.3f] · 단측 p = %.4f"
                % (np.percentile(nl, 2.5), np.percentile(nl, 97.5),
                   (1 + int((nl >= a_t).sum())) / (1 + len(nl))))
        say()
        blob[alias] = dict(n=len(y), n_pos=int(y.sum()), n_neg=int((1 - y).sum()),
                           auc=float(auc_of(y, s)), per_type=per,
                           worst=dict(Counter(worst)),
                           subject=dict(Counter(map(str, subj))),
                           level=dict(Counter(map(str, lvl))),
                           subj_only_acc=best / len(y), eta2=eta2,
                           subj_tie_auc=None if np.isnan(a_t) else float(a_t),
                           subj_tie_pairs=int(n_t))

    say("#" * 100)
    say("## 읽는 법 — 이 표가 가르는 것과 못 가르는 것")
    say()
    say("* **유형별 rho 가 고르게 음수**면 프로브가 특정 섭동의 표면 성질이 아니라 여러 유형에")
    say("  걸친 무엇을 읽는다는 쪽이다. 한 유형에만 붙으면 그 유형이 건드리는 표면 성질 쪽이다.")
    say("* **subject 동점 쌍 AUC** 가 전체와 비슷하면 '단순한 문제 유형' 설명이 약해진다.")
    say("  단 subject 는 MATH 의 과목 분류이고 **'문제 유형' 의 전부가 아니다** — 풀이 전략·")
    say("  표현 형태 같은 다른 유형 축은 이 메타데이터에 없다.")
    say("* `level` 은 전 행이 Level 5 라 **분산이 0** 이다. 난이도 축은 이 데이터로 못 본다.")
    say("* Skywork 는 spurious 4개이므로 유형 대조가 **4개 사건**에 얹힌다. 모델 간 일치를")
    say("  같이 봐야 하고, 한 모델의 한 칸으로 주장하지 않는다.")
    say("* **어느 칸도 '수학적 추론 안정성' 을 확정하지 못한다.** 이 표가 할 수 있는 것은")
    say("  경쟁 설명 중 **표면적인 것들을 좁히는 것**이고, 남는 설명은 여전히 여러 개다.")

    (AUD / "probe_vs_perturbtype.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (AUD / "probe_vs_perturbtype.json").write_text(
        json.dumps(blob, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n[기록] %s" % (AUD / "probe_vs_perturbtype.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
