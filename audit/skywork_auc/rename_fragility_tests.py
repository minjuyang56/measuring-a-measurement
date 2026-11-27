"""프로브가 **rename 취약성** 을 읽었는가 — 가설 A vs B 를 좁히는 공짜 검정들.

민주 정리:
  가설 A  Skywork 가 '기호의 수학적 역할' 로 푸는 문제와 '익숙한 기호 패턴' 에 의존해 푸는
          문제가 내부 표현에서 다르다.
  가설 B  기호를 바꾸면 잘 틀리는 **특정 유형**의 문제들이 우연히 비슷한 내부 표현을 가져
          프로브가 그걸 구별했다.
  "현재 데이터로는 A 와 B 를 구별하지 못해."

그 말이 맞다. 그래도 **B 의 구체적 형태 하나**와 **A 가 함의하는 것 하나**는 공짜로 시험된다.

  T1  사실 확인 — rename 으로 결정된 spurious 행들이 정말 '원본은 잘 풀고 rename 에서 떨어진'
      모양인가. (민주 설명의 전제)
  T2  **B 의 표면 형태**: 프로브가 '기호가 많은/적은 문제' 를 구별했나.
      n_sym(= edit_rename 이 실제로 바꾸는 문자 수, H15 주지표) · n_var(홀로 선 한 글자 기호 종류)
      둘로 점수를 설명해 본다. 설명되면 B 의 한 형태가 산다.
  T3  **rename 전용 라벨** 에 대한 AUC vs 3유형 라벨 AUC. 프로브가 rename 취약성을 읽는다면
      전용 라벨에서 더 낫거나 같아야 한다.
  T4  **순환논리를 피하는 핵심 검정** — robust 행만 본다. 그 안에서 라벨은 **상수**이므로
      점수가 `drop_rename` 의 순서를 따르면 그건 **학습 라벨과 독립인** 등급 신호다.
      (전체에서 ρ(점수, drop_rename) = −0.5 가 나오는 것은 라벨이 사실상 rename 라벨이라
       상당 부분 자동이다. T4 는 그 자동성을 제거한다.)

GPU 0 · 새 생성 0 · 원본 수정 없음. 정규식·계산기는 전부 **import** 한다.
실행: .venv/Scripts/python.exe audit/skywork_auc/rename_fragility_tests.py
출력: audit/skywork_auc/rename_fragility_tests.txt · .json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "solutions" / "h15A"))
AUD = Path(__file__).resolve().parent
RES = ROOT / "experiments/results"

from probe_final_eval import auc_of, make_plan, nested_scores, resid   # noqa: E402
from h15_lib import n_sym, _rename                                     # noqa: E402
from rename_collision import span_bodies, ALONE                        # noqa: E402

LO, HI = 0.10, 0.25
PANELS = [
    ("Skywork", "Skywork-OR1-Math-7B_gen2048.npz",
     "runpod/labelgen32k/pj7vh1qllei51i/out/Skywork-OR1-Math-7B_off40_v2_labels.json"),
    ("Olmo", "Olmo-3-7B-Think_gen2048.npz",
     "runpod/labelgen32k/ofclt769pgvn6u/out/Olmo-3-7B-Think_v3_labels.json"),
]


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def n_var(text):
    """수식 구간 안에서 **홀로 선 한 글자 기호**의 종류 수 (rename 의 후보 집합 크기)."""
    out = set()
    for body in span_bodies(text):
        out |= set(ALONE.findall(body))
    return len(out)


def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(np.argsort(np.argsort(a)).astype(float),
                             np.argsort(np.argsort(b)).astype(float))[0, 1])


def perm_p_rho(x, yv, obs, reps=5000, seed=0):
    """ρ 의 순열 p — x 를 섞어 같은 ρ 를 다시 낸다 (단측, |obs| 방향)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    hit = n = 0
    for _ in range(reps):
        r = sp(rng.permutation(x), yv)
        if np.isnan(r):
            continue
        n += 1
        hit += int(abs(r) >= abs(obs))
    return (1 + hit) / (1 + n) if n else float("nan")


def main():
    L, blob = [], {}

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("프로브가 rename 취약성을 읽었는가 — 가설 A vs B 좁히기")
    say("=" * 100)
    say("GPU 0 · 새 생성 0 · n_sym·ALONE·span_bodies 는 기존 코드에서 import")
    say()

    for alias, npz, labrel in PANELS:
        p, q = RES / "probe" / npz, RES / labrel
        if not p.exists() or not q.exists():
            say("## %s — 파일 없음" % alias); continue
        z = np.load(p, allow_pickle=True)
        k8 = np.asarray(z["gen_k"]).astype(int) == 8
        y = np.asarray(z["y"]).astype(int)[k8]
        layers = [int(v) for v in z["layers"]]
        feats = {l: z["h%d" % l][k8] for l in layers}
        txt = [norm(t) for t in np.asarray(z["problems"])[k8]]
        words = np.asarray(z["words"], dtype=float)[k8]
        plan = make_plan(feats, y, layers, 5, 0)
        s, _ = nested_scores(y, layers, plan)

        rows = json.loads(q.read_text(encoding="utf-8"))
        idx = {norm(r["problem"]): r for r in rows if isinstance(r, dict) and "problem" in r}
        if any(t not in idx for t in txt):
            say("## %s — 라벨 매칭 실패" % alias); continue
        ba = np.array([float(idx[t]["base_acc"]) for t in txt])
        vr = np.array([float((idx[t].get("var_acc") or {}).get("rename", np.nan)) for t in txt])
        dr = ba - vr
        ns = np.array([float(n_sym(t)) for t in txt])
        nv = np.array([float(n_var(t)) for t in txt])

        say("#" * 100)
        say("## %s — n=%d (robust %d / spurious %d) · 프로브 AUC %.3f"
            % (alias, len(y), int(y.sum()), int((1 - y).sum()), auc_of(y, s)))
        say()

        # T1
        say("### T1 사실 확인 — rename 으로 결정된 spurious 행")
        say()
        say("%-5s %-8s %-9s %-11s %-10s %-7s %-6s %s"
            % ("행", "pidx", "base_acc", "rename정답률", "drop_ren", "n_sym", "n_var", "프로브"))
        say("-" * 84)
        t1 = []
        for j in np.where(y == 0)[0]:
            wk = idx[txt[j]].get("worst_kind")
            mark = "  <- rename 이 결정" if wk == "rename" else ("  (%s 가 결정)" % wk)
            say("%-5d %-8d %-9.3f %-11s %-10s %-7d %-6d %+.3f%s"
                % (j, int(idx[txt[j]]["pidx"]), ba[j],
                   ("%.3f" % vr[j]) if not np.isnan(vr[j]) else "적용불가",
                   ("%+.3f" % dr[j]) if not np.isnan(dr[j]) else "-",
                   ns[j], nv[j], s[j], mark))
            t1.append(dict(row=int(j), base_acc=float(ba[j]),
                           var_rename=None if np.isnan(vr[j]) else float(vr[j]),
                           worst=wk, n_sym=int(ns[j]), score=float(s[j])))
        say()
        ok_pre = [r for r in t1 if r["base_acc"] >= 0.75 and r["worst"] == "rename"]
        say("'원본은 잘 풀고(base_acc>=0.75) rename 이 라벨을 결정' 한 행: **%d/%d**"
            % (len(ok_pre), int((1 - y).sum())))
        say()

        # T2 — 가설 B 의 표면 형태
        say("### T2 가설 B 의 표면 형태 — 프로브가 '기호 수' 를 구별했나")
        say()
        say("%-40s %9s %9s" % ("", "ρ(점수, x)", "AUC(라벨)"))
        say("-" * 60)
        t2 = {}
        for nm, v in (("n_sym (rename 이 바꾸는 문자 수)", ns),
                      ("n_var (홀로 선 한 글자 기호 종류)", nv),
                      ("단어 수", words)):
            r = sp(s, v)
            a = auc_of(y, -v)                      # H15 부호: 기호 많을수록 spurious
            t2[nm] = dict(rho=r, auc_neg=float(a))
            say("%-40s %9s %9.3f" % (nm, ("%+.3f" % r) if not np.isnan(r) else "-", a))
        say()
        say("프로브의 (n_sym, n_var) 잔차 AUC = **%.3f**  (원래 %.3f)"
            % (auc_of(y, resid(resid(s, ns), nv)), auc_of(y, s)))
        say("-> 잔차가 유지되면 '기호 수' 로는 설명되지 않는다. 이것이 B 의 **한 형태**만 배제한다.")
        say()

        # T3 — rename 전용 라벨
        say("### T3 rename 전용 라벨 vs 3유형 라벨")
        say()
        yr = np.where(dr <= LO, 1, np.where(dr >= HI, 0, -1))
        ok = (~np.isnan(dr)) & (yr >= 0)
        if ok.sum() >= 6 and len(set(yr[ok].tolist())) > 1:
            a_r = auc_of(yr[ok], s[ok])
            say("rename 전용 라벨: n=%d (robust %d / spurious %d) · AUC **%.3f**"
                % (int(ok.sum()), int(yr[ok].sum()), int((1 - yr[ok]).sum()), a_r))
            say("3유형 라벨(학습에 쓴 것): n=%d · AUC %.3f" % (len(y), auc_of(y, s)))
            say("rename 적용 불가 행 %d개는 전용 라벨에서 빠진다." % int(np.isnan(dr).sum()))
        else:
            a_r = float("nan")
            say("rename 전용 라벨: 판정 불가 (유효 %d · 클래스 %s)"
                % (int(ok.sum()), sorted(set(yr[ok].tolist()))))
        say()
        say("**주의 — 이 비교는 거의 순환이다.** 학습 라벨이 사실상 rename 라벨이므로")
        say("(worst_kind=rename 이 %d/%d) 전용 라벨에서 높게 나오는 것은 자동에 가깝다."
            % (sum(1 for t in txt if idx[t].get("worst_kind") == "rename"), len(txt)))
        say()

        # T4 — 순환을 제거한 핵심 검정
        say("### T4 **robust 행만** — 라벨이 상수인 안에서 점수가 rename 하락 순서를 따르나")
        say()
        m = (y == 1) & (~np.isnan(dr))
        rr = sp(s[m], dr[m])
        say("robust 행 중 rename 측정된 것 %d개 · drop_rename 범위 [%+.3f, %+.3f] · 서로 다른 값 %d개"
            % (int(m.sum()), np.nanmin(dr[m]), np.nanmax(dr[m]),
               len(set(np.round(dr[m], 4).tolist()))))
        if int(m.sum()) >= 6 and len(set(np.round(dr[m], 4).tolist())) > 1:
            pv = perm_p_rho(dr[m], s[m], rr)
            say("ρ(점수, drop_rename | robust) = **%+.3f** · 순열 p = **%.4f**" % (rr, pv))
            say("  (음수면 '더 떨어질 문제일수록 점수가 낮다' = 라벨과 독립인 등급 신호)")
        else:
            pv = float("nan")
            say("ρ 판정 불가 — drop_rename 의 분산이 부족하다(값 종류 %d개)"
                % len(set(np.round(dr[m], 4).tolist())))
        say()
        #  spurious 행만도 같이 (사건이 적어 참고용)
        m2 = (y == 0) & (~np.isnan(dr))
        if int(m2.sum()) >= 4 and len(set(np.round(dr[m2], 4).tolist())) > 1:
            say("참고 — spurious 행만 ρ(점수, drop_rename) = %+.3f (n=%d, 사건 적음)"
                % (sp(s[m2], dr[m2]), int(m2.sum())))
        say()
        blob[alias] = dict(n=len(y), auc=float(auc_of(y, s)), t1=t1, t2=t2,
                           rename_only_auc=None if np.isnan(a_r) else float(a_r),
                           robust_rho=None if np.isnan(rr) else float(rr),
                           robust_rho_p=None if np.isnan(pv) else float(pv),
                           n_robust_rename=int(m.sum()),
                           resid_auc=float(auc_of(y, resid(resid(s, ns), nv))))

    say("#" * 100)
    say("## 무엇이 좁혀졌고 무엇이 안 좁혀졌나")
    say()
    say("* T2 가 배제하는 것은 **B 의 한 형태**(기호 수로 클러스터링)뿐이다. B 의 다른 형태")
    say("  (주제·풀이 전략·표현 형태로 클러스터링)는 그대로 남고, 그걸 잴 메타데이터가 없다.")
    say("* T4 는 라벨을 상수로 고정해 **순환을 제거한** 유일한 칸이다. 그러나 robust 행의")
    say("  `drop_rename` 은 대부분 0 이하라 분산이 작다 — 음수 ρ 가 나와도 약한 증거다.")
    say("* 어느 칸도 **가설 A(기호의 수학적 역할 이해)를 지지하지 못한다.** A 를 보려면")
    say("  '같은 문제의 rename 전/후 내부 표현' 을 맞대야 하고, 그건 rename 변형본에 대한")
    args = "forward"
    say("  %s 가 필요하다(텍스트가 없고 GPU 승인 사항)." % args)

    (AUD / "rename_fragility_tests.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (AUD / "rename_fragility_tests.json").write_text(json.dumps(blob, ensure_ascii=False, indent=1),
                                                     encoding="utf-8")
    print("\n[기록] %s" % (AUD / "rename_fragility_tests.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
