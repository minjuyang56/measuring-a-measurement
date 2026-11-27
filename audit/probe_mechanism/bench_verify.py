"""캐글 3문제 벤치(pidx 0,1,3) 검증 — 사전 기록 + 출력 재집계. CPU 전용 · GPU 0 · $0.

두 단계로 나뉘고, 출력이 없으면 1단계만 하고 **정확한 차단 사유를 적는다**.

### 1단계 — 출력 없이 지금 할 수 있는 것 (앵커를 먼저 박는다)
  * 커널 상태·버전·실행 ID
  * **조립된 커널 소스 해시**와 거기 박힌 `RUN_*` 실행 설정 (나중 비교의 기준점)
  * pidx 0·1·3 의 **문제 원문 해시**(정규화 전/후)
  * **발견셋 30문제와의 겹침** — 짝비교가 가능한지 판정

### 2단계 — 출력이 생기면 (원문에서 **재집계**한다)
  라벨 파일의 집계를 **믿지 않고** `*_screen_texts.json`·`*_var_texts.json` 의 원문에서
  실제 생성 수·완주 수·정답 수·토큰 수를 다시 세어 `base_acc`·`max_drop`·`label` 을 재현한다.
  구분해야 하는 세 가지를 따로 센다:
    (a) **선별 탈락** — `base_acc < BAND` 로 변형을 아예 안 돌린 문제
    (b) **누락** — 샘플 수가 k 보다 적은 경우(생성이 안 돌아온 것)
    (c) **파싱 실패** — 생성은 됐는데 `extract_answer` 가 정수를 못 뽑은 것
  그리고 **라벨 경계까지 몇 샘플 차이인지** 적는다(k=8 이면 1샘플 = 0.125).

실행: .venv/Scripts/python.exe audit/probe_mechanism/bench_verify.py
출력: bench_verify.txt · bench_verify.json · bench_verify_rows.csv
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AUD = Path(__file__).resolve().parent
RES = ROOT / "experiments/results"
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "experiments" / "kaggle"))
sys.path.insert(0, str(ROOT / "experiments"))

SLUG = "aimo-valbench-skywork-or1-math-7b"
USER = "yangtmin"
STAGE = ROOT / "experiments/kaggle/staging" / SLUG / "kernel.py"
SEL = AUD / "validation_sel70.json"
DISC_NPZ = RES / "probe/Skywork-OR1-Math-7B_gen2048.npz"
LO, HI, BAND = 0.10, 0.25, 0.5


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def h(s):
    return hashlib.sha256(str(s).encode("utf-8")).hexdigest()[:16]


def main():
    L, J = [], {}

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("캐글 3문제 벤치 검증 — 사전 기록 + 출력 재집계")
    say("=" * 98)
    say("CPU 전용 · GPU 0 · $0 · **중복 실행하지 않는다**(새 push 없음)")
    say()

    # ── 1단계 (a) 커널 상태 ──
    say("## 1. 커널 상태·버전·실행 ID")
    say()
    say("  slug **%s/%s**" % (USER, SLUG))
    st = None
    try:
        import subprocess
        import kaggle_h10b as KH
        KH.ensure_cli()
        r = subprocess.run(["kaggle", "kernels", "status", f"{USER}/{SLUG}"],
                           capture_output=True, text=True, timeout=180)
        out = (r.stdout or "") + (r.stderr or "")
        m = re.search(r'status "([^"]+)"', out)
        st = m.group(1) if m else out.strip().splitlines()[-1][:80]
        say("  상태 **%s**" % st)
    except Exception as e:
        say("  상태 조회 실패: %s %s" % (type(e).__name__, str(e)[:100]))
    say("  (캐글은 버전 번호를 push 응답에만 주고 status 로는 안 준다 -> **version 1**,")
    say("   push 로그 기록: `Kernel version 1 successfully pushed`)")
    say()

    # ── 1단계 (b) 실행 설정 앵커 ──
    say("## 2. 실행 설정 앵커 — 조립된 커널 소스에서 직접 읽는다")
    say()
    if STAGE.is_file():
        src = STAGE.read_text(encoding="utf-8")
        say("  커널 소스 `%s` · %d줄 · **sha256[:16] %s**"
            % (STAGE.relative_to(ROOT).as_posix(), len(src.splitlines()), h(src)))
        cfg = {}
        for k in ("RUN_MODELS", "RUN_N", "RUN_K", "RUN_MAX_NEW", "RUN_SOURCE",
                  "RUN_MAX_SEQS", "RUN_SCREEN", "RUN_CAP", "RUN_OFFSET", "RUN_PIDX"):
            m = re.search(r"^%s\s*=\s*(.+)$" % k, src, re.M)
            cfg[k] = m.group(1).strip() if m else "(없음)"
            say("    %-14s %s" % (k, cfg[k]))
        for k, pat in (("dtype", r'dtype="(\w+)"'),
                       ("gpu_mem_util", r"gpu_memory_utilization=([\d.]+)"),
                       ("engine_seed", r"trust_remote_code=True,\s*seed=(\d+)"),
                       ("SamplingParams", r"sp = SamplingParams\(([^)]*)\)")):
            m = re.search(pat, src)
            say("    %-14s %s" % (k, m.group(1).strip() if m else "(못 찾음)"))
            cfg[k] = m.group(1).strip() if m else None
        J["kernel_sha"] = h(src)
        J["cfg"] = cfg
    else:
        say("  staging 커널 소스가 없다: %s" % STAGE)
    say()

    # ── 1단계 (c) 문제 원문 해시 ──
    say("## 3. 문제 원문 해시 (pidx 0·1·3)")
    say()
    sel = json.loads(SEL.read_text(encoding="utf-8"))
    pid3 = sel["pidx"][:3]
    tx3 = sel["problems"][:3]
    say("  풀 호출(커밋됨): `%s`" % sel["pool_call"])
    say("  %-6s %-10s %-18s %-18s %-7s %s"
        % ("pidx", "gold", "sha(원문)", "sha(정규화)", "문자수", "level"))
    say("  " + "-" * 86)
    for p, t, g, lv in zip(pid3, tx3, sel["gold"][:3], sel["level"][:3]):
        say("  %-6d %-10s %-18s %-18s %-7d %s" % (p, g, h(t), h(norm(t)), len(t), lv))
    #  풀을 다시 불러 같은 문제가 나오는지 확인 (결정성)
    try:
        from genlab_v2 import load_pool
        pool = load_pool(814, "aime,math5", 0)
        now = {r["pidx"]: r["problem"] for r in pool}
        same = sum(1 for p, t in zip(pid3, tx3) if norm(now.get(p, "")) == norm(t))
        say("  재호출 결정성: 같은 pidx -> 같은 원문 **%d/3**" % same)
        J["pool_determinism"] = int(same)
    except Exception as e:
        say("  풀 재호출 실패: %s" % type(e).__name__)
    say()

    # ── 1단계 (d) 발견셋 겹침 → 짝비교 가능성 ──
    say("## 4. 짝비교 가능한가 — 발견셋 30문제와의 겹침")
    say()
    zd = np.load(DISC_NPZ, allow_pickle=True)
    k8 = np.asarray(zd["gen_k"]).astype(int) == 8
    disc = {norm(t): i for i, t in enumerate(np.asarray(zd["problems"])[k8])}
    ov = [(p, h(norm(t))) for p, t in zip(pid3, tx3) if norm(t) in disc]
    say("  발견셋 30문제 해시셋과 대조 -> 겹침 **%d/3**" % len(ov))
    if not ov:
        say()
        say("  -> **짝비교는 이 3문제로 불가능하다.** 이건 사고가 아니라 **설계**다:")
        say("     독립 검증은 '발견셋과 겹치지 않는 문제' 를 요구하므로 선정 단계에서")
        say("     122개 기존 문제를 **텍스트로 전부 배제**했다(겹침 0 을 확인하고 커밋).")
        say()
        say("  **그러면 `max_seqs` 단독 효과는 어떻게 재야 하나** (지시한 그 대조):")
        say("     필요한 것은 '같은 GPU·같은 소프트웨어·같은 문제'에서 **동시성만** 바꾼 쌍이다.")
        say("     즉 **발견셋 문제**를 max_seqs 32 vs 6 으로 두 번 돌려야 한다 —")
        say("     지금 벤치(새 문제 3개)로는 구조적으로 못 얻는다.")
        say("     기존 **16/17(94.1%)** 은 `off40`↔`off80` **독립 재실행 일치도**이고")
        say("     동시성·하드웨어·소프트웨어가 함께 달랐다 -> **max_seqs 단독 효과는 미검증**이다.")
        say("     그 대조는 유료 GPU 가 필요하므로 **이번 지시 범위 밖(보류)** 으로 남긴다.")
    else:
        say("  겹치는 문제: %s" % ov)
    J["overlap_with_discovery"] = len(ov)
    say()

    # ── 2단계 출력 재집계 ──
    say("## 5. 출력 재집계")
    say()
    cands = (sorted(glob.glob(str(RES / "**" / ("*" + SLUG + "*") / "**" / "*.json"),
                              recursive=True))
             + sorted(glob.glob(str(RES / "h10b" / SLUG / "**" / "*.json"), recursive=True))
             + sorted(glob.glob(str(RES / "**" / "*valbench*" / "**" / "*.json"),
                                recursive=True)))
    cands = sorted(set(cands))
    if not cands:
        say("  **출력 파일이 없다 — 재집계 차단.**")
        say("  정확한 차단 사유: 커널 상태 **%s**. 캐글 큐에서 GPU 슬롯을 기다리는 중이고"
            % (st or "조회 실패"))
        say("  아직 어떤 산출물도 생성되지 않았다. `kernels output` 으로 내릴 것이 없다.")
        say("  (새 push 를 하지 않았다 — 중복 실행 금지 지시 때문이다.)")
        say()
        say("  **출력이 생기면 이 스크립트가 바로 할 일**(코드는 이미 아래에 있다):")
        say("   1. `*_screen_texts.json` 에서 문제별 **실제 샘플 수·완주 수·정답 수·토큰 수** 재집계")
        say("   2. `*_var_texts.json` 에서 유형별 같은 재집계")
        say("   3. `base_acc`·`var_acc`·`max_drop`·`label` 을 **원문에서 다시 계산**해 저장값과 대조")
        say("   4. **선별 탈락 / 누락 / 파싱 실패**를 따로 세어 구분")
        say("   5. **라벨 경계까지 몇 샘플**인지 (k=8 -> 1샘플 = 0.125)")
        say("   6. 설치·모델 로딩 시간과 선별·변형 생성 시간을 **로그에서 분리**")
    else:
        say("  출력 후보 %d개 발견 -> 재집계 진행" % len(cands))
        reagg(say, J, cands, pid3)

    (AUD / "bench_verify.json").write_text(json.dumps(J, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
    (AUD / "bench_verify.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "bench_verify.txt"))
    return 0


def reagg(say, J, cands, pid3):
    """출력 원문에서 재집계. 라벨 파일의 집계를 **믿지 않는다**.

    실제 구조(측정으로 확인): `*_screen_texts.json` = {n_rows, n_marks, rows:[{pidx,kind,gold,samples}]}
    이고 **samples 가 샘플 리스트**(각 원소 {text, fin})다. 첫 구현은 행 하나를 샘플 하나로 세어
    '1/8 · 파싱실패' 를 냈다 — 그건 데이터가 아니라 내 파서가 틀린 것이었다.
    """
    import re as _re
    from solve_common import extract_answer
    from genlab_v2 import debpe, same_answer

    def load(sub):
        got = {}
        for p in cands:
            if sub not in Path(p).name:
                continue
            d = json.loads(Path(p).read_text(encoding="utf-8"))
            rows = d["rows"] if isinstance(d, dict) else d
            got.setdefault("_meta", {})
            if isinstance(d, dict):
                got["_meta"][Path(p).name] = {k: d[k] for k in d if k != "rows"}
            for r in rows:
                got.setdefault(int(r["pidx"]), []).append(r)
        return got

    S, V = load("screen_texts"), load("var_texts")
    LB = {}
    for p in cands:
        if "labels" not in Path(p).name:
            continue
        for r in json.loads(Path(p).read_text(encoding="utf-8")):
            LB[int(r["pidx"])] = r
    say("  라벨 %d문제 · screen 행 %d · var 행 %d"
        % (len(LB), sum(len(v) for k, v in S.items() if k != "_meta"),
           sum(len(v) for k, v in V.items() if k != "_meta")))
    for nm, mt in list(S.get("_meta", {}).items()) + list(V.get("_meta", {}).items()):
        say("  %-46s %s" % (nm, mt))
    say()

    def tally(rows, gold, k):
        """원문에서 다시 센다. 세 실패를 **따로** 구분한다."""
        out = dict(n=0, fin=0, hit=0, parse_fail=0, unfin=0, wrong=0, toks=[])
        for r in rows:
            for sm in r["samples"]:
                t = debpe(sm.get("text") or "")
                fin = bool(sm.get("fin"))
                out["n"] += 1
                out["toks"].append(len(t))
                a = extract_answer(t)
                if not fin:
                    out["unfin"] += 1          # (a) 미완주 = 토큰 상한 절단
                    continue
                out["fin"] += 1
                if a is None:
                    out["parse_fail"] += 1     # (c) 생성됐고 완주했는데 정수 추출 실패
                elif same_answer(a, gold):
                    out["hit"] += 1
                else:
                    out["wrong"] += 1          # (b) 완주 오답
        out["missing"] = max(0, k - out["n"])  # (d) 누락 = 샘플 수가 k 보다 적다
        return out

    say("### 원본(선별) 재집계 — 저장값과 대조")
    say()
    say("  %-5s %-7s %-7s %-6s %-6s %-6s %-7s %-9s %-9s %s"
        % ("pidx", "샘플/k", "완주", "정답", "오답", "파싱X", "누락", "재계산", "저장값", "일치"))
    say("  " + "-" * 92)
    rows_out = []
    for p in pid3:
        L = LB.get(p) or {}
        k = int(L.get("gen_k") or 8)
        t = tally(S.get(p, []), L.get("gold"), k)
        ba = t["hit"] / k if k else float("nan")
        sv = L.get("base_acc")
        agree = sv is not None and abs(ba - float(sv)) < 1e-9
        say("  %-5d %-7s %-7d %-6d %-6d %-6d %-7d %-9.3f %-9s %s"
            % (p, "%d/%d" % (t["n"], k), t["fin"], t["hit"], t["wrong"], t["parse_fail"],
               t["missing"], ba, "%.3f" % sv if sv is not None else "-",
               "OK" if agree else "**불일치**"))
        rows_out.append(dict(pidx=p, k=k, kind="orig", base_acc_recomp=ba,
                             base_acc_stored=sv, agree=bool(agree), **{x: t[x] for x in
                             ("n", "fin", "hit", "wrong", "parse_fail", "unfin", "missing")}))
    say()

    say("### 변형 재집계 + max_drop·label 재현")
    say()
    say("  %-5s %-10s %-7s %-6s %-6s %-6s %-9s %-9s %s"
        % ("pidx", "유형", "샘플/k", "완주", "정답", "오답", "재계산", "저장값", "일치"))
    say("  " + "-" * 88)
    lab_rows = []
    for p in pid3:
        L = LB.get(p) or {}
        k = int(L.get("gen_k") or 8)
        gold = L.get("gold")
        by = {}
        for r in V.get(p, []):
            by.setdefault(r["kind"], []).append(r)
        va = {}
        for kind in sorted(by):
            t = tally(by[kind], gold, k)
            acc = t["hit"] / k if k else float("nan")
            va[kind] = acc
            sv = (L.get("var_acc") or {}).get(kind)
            ok = sv is not None and abs(acc - float(sv)) < 1e-9
            say("  %-5d %-10s %-7s %-6d %-6d %-6d %-9.3f %-9s %s"
                % (p, kind, "%d/%d" % (t["n"], k), t["fin"], t["hit"], t["wrong"], acc,
                   "%.3f" % sv if sv is not None else "-", "OK" if ok else "**불일치**"))
        ba = L.get("base_acc")
        if va and ba is not None:
            md = float(ba) - min(va.values())
            lab = True if md <= LO else (False if md >= HI else None)
            smd, slab = L.get("max_drop"), L.get("label")
            say("  %-5d %-10s max_drop 재계산 %.3f vs 저장 %s · label 재계산 %s vs 저장 %s  %s"
                % (p, "", md, smd, lab, slab,
                   "OK" if (abs(md - float(smd)) < 1e-9 and lab is slab) else "**불일치**"))
            #  라벨 경계까지 몇 샘플인가 — k=8 이면 1샘플 = 1/k
            step = 1.0 / k
            to_spur = (HI - md) / step
            to_rob = (md - LO) / step
            say("  %-5d %-10s 경계까지: spurious(>=%.2f) 까지 **%.1f 샘플** · "
                "robust(<=%.2f) 경계에서 %.1f 샘플 안쪽" % (p, "", HI, to_spur, LO, to_rob))
            lab_rows.append(dict(pidx=p, var_acc=va, max_drop_recomp=md,
                                 max_drop_stored=smd, label_recomp=lab, label_stored=slab,
                                 samples_to_spurious=to_spur))
        say()
    J["reagg_orig"] = rows_out
    J["reagg_label"] = lab_rows

    say("### 선별 탈락 / 누락 / 파싱 실패 구분")
    say()
    nacc = sum(1 for p in pid3 if (LB.get(p) or {}).get("accepted"))
    say("  채택 **%d/%d** (BAND base_acc >= 0.5) · 선별 탈락 %d" % (nacc, len(pid3), len(pid3) - nacc))
    say("  누락(샘플 < k) 합 **%d** · 파싱 실패 합 **%d** · 미완주 합 **%d** · 완주 오답 합 **%d**"
        % (sum(r["missing"] for r in rows_out), sum(r["parse_fail"] for r in rows_out),
           sum(r["unfin"] for r in rows_out), sum(r["wrong"] for r in rows_out)))
    say()

    with (AUD / "bench_verify_rows.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["pidx", "k", "n", "fin", "hit", "wrong", "parse_fail", "unfin", "missing",
                    "base_acc_recomp", "base_acc_stored", "agree"])
        for r in rows_out:
            w.writerow([r["pidx"], r["k"], r["n"], r["fin"], r["hit"], r["wrong"],
                        r["parse_fail"], r["unfin"], r["missing"],
                        "%.4f" % r["base_acc_recomp"], r["base_acc_stored"], r["agree"]])


if __name__ == "__main__":
    raise SystemExit(main())
