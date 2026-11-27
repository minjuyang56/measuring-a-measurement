"""지표 1~5 를 한 표로 모은다. 숫자는 전부 `experiments/results/aaai/*.json` 에서 읽는다.

이 스크립트는 **계산을 하지 않는다** — 이미 돌린 결과 파일을 읽어 표만 만든다.
그래야 논문의 모든 수가 커밋된 결과 파일과 글자 단위로 맞는다(민주 지시).

읽는 파일:
  probe_<변종>.json   지표 1(시험지 A) · 2(자체 CV) · 3(가짜 신호)   <- aaai_probe.py
  stability.json      지표 4(해상도 안정성)                          <- aaai_stability.py
  planted.json        지표 5(심은 신호)                              <- aaai_planted.py

출력: results/SUMMARY.md · results/methods.csv
실행: .venv/Scripts/python.exe analysis/aaai_summary.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
A = ROOT / "experiments/results/aaai"
RES = ROOT / "results"
VS = ["b0", "m1", "m2", "m3", "m5"]
NAME = {"b0": "B0 기준선", "m1": "M1 부드러운 라벨", "m2": "M2 신뢰도 가중",
        "m3": "M3 길이 제거", "m5": "M5 = M1+M2+M3"}
KS = [2, 4, 6, 8]
THR = 0.05                                    # 사전등록 통과 기준: B0 + 0.05


def jl(p):
    return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).exists() else None


def main():
    probe = {v: jl(A / ("probe_%s.json" % v)) for v in VS}
    missing = [v for v in VS if probe[v] is None]
    if missing:
        raise SystemExit("probe_*.json 없음: %s — aaai_probe.py 를 먼저 돌려라" % missing)
    stab = jl(A / "stability.json")
    plant = jl(A / "planted.json")
    models = list(probe["b0"]["per_model"].keys())

    #  JSON 스키마: per_model[model] = {testA, null:[lo,hi], boot:[lo,hi],
    #                                  selfcv, rho_len, resid_auc, C, n_train, ...}
    FIELD = {"testA_auc": ("testA", None), "self_cv_auc": ("selfcv", None),
             "rho_len": ("rho_len", None), "resid_auc": ("resid_auc", None),
             "null_hi": ("null", 1), "boot_lo": ("boot", 0), "boot_hi": ("boot", 1)}

    def pm(v, m, f):                                      # per-model field
        key, i = FIELD[f]
        x = probe[v]["per_model"][m][key]
        return float(x[i] if i is not None else x)

    def avg(v, f):
        return float(np.mean([pm(v, m, f) for m in models]))

    b0a = avg("b0", "testA_auc")
    L = []

    def say(s=""):
        L.append(s)

    say("# AAAI-27 워크숍 — 지표 1~5 요약")
    say()
    say("생성: `analysis/aaai_summary.py` (계산 없음, 결과 JSON 을 읽어 표만 만든다)")
    say("사전등록: `prereg/COMMON.md` · `prereg/M1.md` · `prereg/M2.md` · `prereg/M3.md`")
    say()
    say("**통과 기준(결과 보기 전 고정)**: 시험지 A 3모델 평균 AUC >= B0 + %.2f" % THR)
    say("**그리고** 자기 셔플 null 95% 상단 초과. 하나라도 못 넘으면 '개선 미입증'.")
    say()

    # ── 지표 1·2 ────────────────────────────────────────────────────
    say("## 지표 1·2 — 주지표(시험지 A = 주최측 33문제)와 자체 CV")
    say()
    say("| 방법 | 시험지 A AUC | B0 대비 | 자기 null 95% 상단 | 자체 CV AUC | 판정 |")
    say("|---|---:|---:|---:|---:|---|")
    verdict = {}
    for v in VS:
        a = avg(v, "testA_auc")
        nu = float(np.mean([pm(v, m, "null_hi") for m in models]))
        cv = avg(v, "self_cv_auc")
        ok = (a >= b0a + THR) and (a > nu)
        verdict[v] = "기준" if v == "b0" else ("**통과**" if ok else "미달")
        say("| %s | **%.4f** | %+.4f | %.3f | %.4f | %s |"
            % (NAME[v], a, a - b0a, nu, cv, verdict[v]))
    say()
    say("모델별 (시험지 A AUC · 부트스트랩 95% CI):")
    say()
    say("| 방법 | " + " | ".join(m.split("-")[0] for m in models) + " |")
    say("|---" * (len(models) + 1) + "|")
    for v in VS:
        cs = ["%.3f [%.2f, %.2f]" % (pm(v, m, "testA_auc"), pm(v, m, "boot_lo"),
                                     pm(v, m, "boot_hi")) for m in models]
        say("| %s | %s |" % (NAME[v], " | ".join(cs)))
    say()

    # ── 지표 3 ──────────────────────────────────────────────────────
    say("## 지표 3 — 가짜 신호 검사 (길이)")
    say()
    import aaai_data as D
    from probe_final_eval import auc_of
    te0 = D.load_testA(models[0])
    len_only = float(auc_of(te0["y"], -np.log(np.maximum(1, te0["words"]))))
    say("시험지 A 에서 **길이 단독**(-log 단어수) AUC = **%.3f**  <- B0 프로브(%.3f) 보다 높다."
        % (len_only, b0a))
    say("(시험지 A 는 세 모델이 같은 33문제를 보므로 이 값은 모델과 무관하다.)")
    say()
    say("| 방법 | ρ(점수, log 단어수) | 길이 잔차 AUC |")
    say("|---|---:|---:|")
    for v in VS:
        say("| %s | %+.3f | %.3f |" % (NAME[v], avg(v, "rho_len"), avg(v, "resid_auc")))
    say()

    # ── 지표 4 ──────────────────────────────────────────────────────
    if stab:
        say("## 지표 4 — 라벨 해상도(k) 안정성")
        say()
        say("| 방법 | " + " | ".join("k'=%d" % k for k in KS) + " |")
        say("|---" * (len(KS) + 1) + "|")
        for v in VS:
            cs = []
            for kk in KS:
                ks = ["%s|%s|%d" % (v, m, kk) for m in models]
                mu = [stab["auc"][k]["mean"] for k in ks if k in stab["auc"]]
                sd = [stab["auc"][k]["sd"] for k in ks if k in stab["auc"]]
                cs.append("%.3f ± %.3f" % (np.mean(mu), np.mean(sd)) if mu else "—")
            say("| %s | %s |" % (NAME[v], " | ".join(cs)))
        say()
        say("라벨 자체의 흔들림 (k=8 라벨과 불일치 비율):")
        say()
        say("| 모델 | " + " | ".join("k'=%d" % k for k in KS) + " |")
        say("|---" * (len(KS) + 1) + "|")
        for m in models:
            cs = []
            for kk in KS:
                r = stab["labels"].get("%s|%d" % (m, kk))
                cs.append("%.1f%% (n=%.1f)" % (100 * r["dis"], r["n"]) if r else "—")
            say("| %s | %s |" % (m.split("-")[0], " | ".join(cs)))
        say()

    # ── 지표 5 ──────────────────────────────────────────────────────
    if plant:
        say("## 지표 5 — 심은 신호 복원 (held-out 참 라벨 AUC)")
        say()
        arms = [("A", "dim", "clean", "팔 A 등록판 · 좌표축 하나(희소)"),
                ("B", "len", "clean", "팔 B · 잠재값 = 길이"),
                ("B", "indep", "clean", "팔 B · 잠재값 길이 무상관"),
                ("C", "indep", "noisy", "팔 C · 무상관 + k=8 라벨 잡음")]
        sig = [1.0, 3.0, 8.0, 20.0]
        for arm, kind, mode, title in arms:
            say("**%s**" % title)
            say()
            say("| 방법 | " + " | ".join("σ=%g" % s for s in sig) + " |")
            say("|---" * (len(sig) + 1) + "|")
            for v in VS:
                cs = []
                for s in sig:
                    r = plant["auc"].get("%s|%s|%s|%s|%g" % (arm, kind, mode, v, s))
                    cs.append("%.3f ± %.3f" % (r["mean"], r["sd"]) if r else "—")
                say("| %s | %s |" % (NAME[v], " | ".join(cs)))
            say()

    # ── CSV ─────────────────────────────────────────────────────────
    RES.mkdir(parents=True, exist_ok=True)
    with open(RES / "methods.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        head = ["method", "testA_auc_mean", "vs_b0", "null_hi_mean", "self_cv_auc",
                "rho_len_mean", "resid_auc_mean", "verdict"]
        head += ["stab_k%d_mean" % k for k in KS] + ["stab_k%d_sd" % k for k in KS]
        head += ["plantA_s20", "plantB_len_s20", "plantB_indep_s20", "plantC_s20"]
        w.writerow(head)
        for v in VS:
            row = [v, "%.4f" % avg(v, "testA_auc"), "%+.4f" % (avg(v, "testA_auc") - b0a),
                   "%.4f" % float(np.mean([pm(v, m, "null_hi") for m in models])),
                   "%.4f" % avg(v, "self_cv_auc"), "%+.4f" % avg(v, "rho_len"),
                   "%.4f" % avg(v, "resid_auc"), verdict[v]]
            for stat in ("mean", "sd"):
                for kk in KS:
                    ks = ["%s|%s|%d" % (v, m, kk) for m in models]
                    vals = [stab["auc"][k][stat] for k in ks
                            if stab and k in stab["auc"]] if stab else []
                    row.append("%.4f" % np.mean(vals) if vals else "")
            for key in ("A|dim|clean", "B|len|clean", "B|indep|clean", "C|indep|noisy"):
                r = plant["auc"].get("%s|%s|20" % (key, v)) if plant else None
                row.append("%.4f" % r["mean"] if r else "")
            w.writerow(row)

    say("## 파일")
    say()
    say("| 지표 | 스크립트 | 결과 |")
    say("|---|---|---|")
    say("| 1·2·3 | `analysis/aaai_probe.py` | `experiments/results/aaai_probe_report.txt` |")
    say("| 4 | `analysis/aaai_stability.py` | `experiments/results/aaai_stability_report.txt` |")
    say("| 4 짝비교 | `analysis/aaai_stability_paired.py` | `experiments/results/aaai_stability_paired.txt` |")
    say("| 5 | `analysis/aaai_planted.py` | `experiments/results/aaai_planted_report.txt` |")
    say("| 길이 부호 | `analysis/aaai_length_sign.py` | `experiments/results/aaai/length_sign.txt` |")
    say("| 데이터 게이트 | `analysis/aaai_data.py` | 매 실행마다 G1~G4 검사 |")

    (RES / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("[기록] %s" % (RES / "SUMMARY.md"))
    print("[기록] %s" % (RES / "methods.csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
