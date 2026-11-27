"""평가 39문제 라벨의 **출처 추적** — 생성 횟수·max_drop·코드·실행 기록을 문제별로.

묻는 것 셋:
  1. spurious 13건을 만든 **실제 원본·변형 생성 횟수**와 `max_drop` 은 얼마인가
  2. 그 라벨을 만든 **코드와 실행 기록**(어느 커널/파드 산출물)은 무엇인가
  3. 숫자가 **과거 저장본을 읽은 것인가, 이번 분석에서 재계산한 것인가**

출처 표기 규약 — 모든 수에 붙인다:
  [저장]   파일에 그대로 들어 있던 값
  [재계산] 내가 이번에 저장된 하위 수치로 다시 계산한 값 (검증용)
재계산은 **검증 목적**이고 저장값을 대체하지 않는다. 어긋나면 그 사실을 적는다.

실행: .venv/Scripts/python.exe audit/probe_mechanism/label_provenance.py
출력: label_provenance.txt · label_provenance.json · label_provenance_rows.csv
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AUD = Path(__file__).resolve().parent
RES = ROOT / "experiments/results"
sys.path.insert(0, str(ROOT / "analysis"))

P = RES / "probe"
DISC = P / "Skywork-OR1-Math-7B_gen2048.npz"
NEW = P / "Skywork-OR1-Math-7B_own_v2.npz"
MERGED = RES / "genlab/skywork_labels_merged.json"
LO, HI = 0.10, 0.25


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def main():
    L, J = [], {}

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("평가 39문제 라벨의 출처 추적 — 생성 횟수 · max_drop · 코드 · 실행 기록")
    say("=" * 100)
    say("출처 표기: **[저장]** = 파일에 그대로 있던 값 · **[재계산]** = 이번에 다시 계산(검증용)")
    say()

    # ── 평가 39행 확정 (텍스트 기준) ──
    zd = np.load(DISC, allow_pickle=True)
    k8 = np.asarray(zd["gen_k"]).astype(int) == 8
    base = {norm(t) for t in np.asarray(zd["problems"])[k8]}
    zn = np.load(NEW, allow_pickle=True)
    tn_all = [norm(t) for t in np.asarray(zn["problems"])]
    yn_all = np.asarray(zn["y"]).astype(int)
    seen, keep = set(), []
    for i, t in enumerate(tn_all):
        if t in base or t in seen:
            continue
        seen.add(t)
        keep.append(i)
    keep = np.array(keep)
    txt = [tn_all[i] for i in keep]
    y_npz = yn_all[keep]
    say("## 0. 평가 39행은 어떻게 정해졌나")
    say("  `own_v2.npz` 88행 -> 원본 30문제와 **텍스트 일치하는 행 제외** -> 중복 제외 -> **%d행**"
        % len(keep))
    say("  라벨 벡터 `y` 는 **[저장]** 이다 — `own_v2.npz` 의 `y` 를 그대로 읽었고 이번에")
    say("  재계산하지 않았다. 아래에서 그 값이 라벨 JSON 과 맞는지 **검증**한다.")
    say()

    # ── 병합 라벨 ──
    mer = json.loads(MERGED.read_text(encoding="utf-8"))
    mer = mer if isinstance(mer, list) else mer.get("rows", [])
    mp = {norm(r.get("problem", "")): r for r in mer if isinstance(r, dict)}
    say("## 1. 라벨 생성 코드와 실행 기록")
    say()
    say("  **코드**: `experiments/kaggle/genlab_v2.py` (선별 -> 변형 -> 라벨)")
    say("    · 라벨 규칙 `max_drop = base_acc − min_t var_acc[t]` · `<=0.10` robust ·")
    say("      `>=0.25` spurious · 사이 제외 · 정확도는 **(완주 & 정답)/k**, 미완주는 오답(개정 #37)")
    say("    · 변형 생성기 `experiments/variants_official.py` (rename · typos · distract)")
    say("  **병합본**: `%s` (%d행) · 수정시각 %s"
        % (MERGED.relative_to(ROOT).as_posix(), len(mer),
           time.strftime("%Y-%m-%d %H:%M", time.localtime(MERGED.stat().st_mtime))))
    say()
    #  원시 실행 산출물 추적 — 어느 파일이 각 문제를 담고 있나
    raw = sorted(glob.glob(str(RES / "genlab/**/*labels*.json"), recursive=True)) + \
        sorted(glob.glob(str(RES / "runpod/**/Skywork*labels*.json"), recursive=True))
    src_hits = {}
    say("  **실행 기록 후보 파일** (Skywork 라벨 JSON 전수):")
    for p in raw:
        try:
            d = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
            continue
        rr = d if isinstance(d, list) else d.get("rows", [])
        if not rr:
            continue
        tt = {norm(x.get("problem", "")) for x in rr if isinstance(x, dict)}
        n_in = sum(1 for t in txt if t in tt)
        rel = os.path.relpath(p, RES)
        say("    %-62s %4d행 · 평가39 포함 **%2d** · %s"
            % (rel[:62], len(rr), n_in,
               time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(p)))))
        if n_in:
            for t in txt:
                if t in tt:
                    src_hits.setdefault(t, []).append(rel)
    say()
    cov = sum(1 for t in txt if t in src_hits)
    say("  -> 평가 39문제 중 **%d개**가 원시 실행 산출물에서 발견된다 (나머지는 병합본에만)" % cov)
    say()

    # ── 2. npz y vs 병합 label 검증 ──
    say("## 2. 검증 — `own_v2.npz:y` 가 라벨 JSON 과 맞나")
    say()
    miss = [t for t in txt if t not in mp]
    say("  병합본 매칭 **%d/%d** (결측 %d)" % (len(txt) - len(miss), len(txt), len(miss)))
    bad = []
    for i, t in enumerate(txt):
        if t not in mp:
            continue
        lab = mp[t]["label"]
        if lab is None:
            continue
        if int(bool(lab)) != int(y_npz[i]):
            bad.append((i, t, bool(lab), int(y_npz[i])))
    say("  **불일치 %d행** (npz `y` vs JSON `label`)" % len(bad))
    for i, t, lab, yy in bad:
        r = mp[t]
        say("    행 %-3d pidx[저장] %-4s · JSON label **%s** vs npz y **%s** · "
            "max_drop[저장] %.3f · label_fin[저장] %s"
            % (i, r.get("pidx"), lab, bool(yy), float(r["max_drop"]), r.get("label_fin")))
    if bad:
        say("  -> **이 불일치는 이번에 발견한 것이다.** 아래 분석은 npz `y`(= 전이 검정이")
        say("     실제로 쓴 라벨)와 JSON `label` 을 **둘 다** 집계해 영향을 보여준다.")
    say()

    # ── 3. 문제별 전수 표 ──
    say("## 3. 문제별 전수 — 생성 횟수와 max_drop (**spurious 우선 정렬**)")
    say()
    say("  열 뜻: `n_fin/n_hit` = 원본 **완주/정답** 수 (분모는 `gen_k`) ·")
    say("        `var: kind n_fin/n_hit/n_unfin/n_wrong` = 그 유형 변형의 생성 결과 ·")
    say("        `worst` = max_drop 을 만든 유형과 그 원인")
    say()
    rows_out = []
    idx = sorted(range(len(txt)), key=lambda i: (y_npz[i], -float(mp[txt[i]]["max_drop"])
                                                 if txt[i] in mp else 0))
    say("  %-4s %-5s %-6s %-5s %-8s %-9s %-9s %-10s %-22s %s"
        % ("행", "pidx", "라벨", "k", "원본", "base_acc", "max_drop", "label_fin", "worst(원인)", "subject"))
    say("  " + "-" * 118)
    for i in idx:
        t = txt[i]
        r = mp.get(t)
        if r is None:
            say("  %-4d %-5s %-6s (병합본 결측)" % (i, "?", "spur" if y_npz[i] == 0 else "rob"))
            continue
        wd = r.get("worst_cause") or {}
        wk = r.get("worst_kind")
        vd = r.get("var_detail") or {}
        say("  %-4d %-5s %-6s %-5s %-8s %-9.3f %-9.3f %-10s %-22s %s"
            % (i, r.get("pidx"), "spur" if y_npz[i] == 0 else "rob", r.get("gen_k"),
               "%s/%s" % (r.get("n_fin"), r.get("n_hit")), float(r["base_acc"]),
               float(r["max_drop"]), str(r.get("label_fin")),
               "%s(미완%s/오답%s)" % (wk, wd.get("n_unfin"), wd.get("n_wrong")),
               r.get("subject")))
        rows_out.append(dict(row=i, pidx=r.get("pidx"), y_npz=int(y_npz[i]),
                             json_label=r.get("label"), gen_k=r.get("gen_k"),
                             gen_cap=r.get("gen_cap"), n_fin=r.get("n_fin"),
                             n_hit=r.get("n_hit"), base_acc=float(r["base_acc"]),
                             max_drop=float(r["max_drop"]),
                             max_drop_fin=r.get("max_drop_fin"), label_fin=r.get("label_fin"),
                             label_major=r.get("label_major"), worst_kind=wk,
                             worst_cause=wd, var_acc=r.get("var_acc"), var_detail=vd,
                             subject=r.get("subject"), level=r.get("level"),
                             src=src_hits.get(t, [])))
    say()

    # ── 4. 재계산 검증 ──
    say("## 4. [재계산] 저장된 하위 수치로 `max_drop` 과 라벨을 다시 계산하면 맞나")
    say()
    nmd = nlb = 0
    for r in rows_out:
        va = r["var_acc"] or {}
        if not va:
            continue
        md = float(r["base_acc"]) - min(float(v) for v in va.values())
        if abs(md - r["max_drop"]) > 1e-9:
            nmd += 1
        lb = True if md <= LO else (False if md >= HI else None)
        if lb is not None and int(bool(lb)) != int(bool(r["json_label"])):
            nlb += 1
    say("  `max_drop` 재계산 불일치 **%d/%d** · 라벨 규칙 재적용 불일치 **%d/%d**"
        % (nmd, len(rows_out), nlb, len(rows_out)))
    say("  (불일치 0 이면 저장된 `max_drop`·`label` 이 그 파일의 `base_acc`·`var_acc` 와")
    say("   정합한다는 뜻이다. **라벨이 옳다는 뜻은 아니다** — 생성 자체의 품질은 아래 5번.)")
    say()

    # ── 5. spurious 13건의 원인 분해 ──
    say("## 5. spurious 의 원인 — **오답인가 미완주인가** (이게 라벨 품질의 핵이다)")
    say()
    sp_rows = [r for r in rows_out if r["y_npz"] == 0]
    unf = sum(1 for r in sp_rows if (r["worst_cause"] or {}).get("n_unfin", 0)
              > (r["worst_cause"] or {}).get("n_wrong", 0))
    wrg = sum(1 for r in sp_rows if (r["worst_cause"] or {}).get("n_wrong", 0)
              >= (r["worst_cause"] or {}).get("n_unfin", 0))
    flip = sum(1 for r in sp_rows if r["label_fin"] is True)
    say("  spurious **%d건** 중" % len(sp_rows))
    say("    **미완주 우세 %d건** · 오답 우세 %d건" % (unf, wrg))
    say("    `label_fin`(완주 샘플만 분모)으로 바꾸면 **robust 로 뒤집히는 것 %d건**" % flip)
    say("    결정 유형: %s" % {k: sum(1 for r in sp_rows if r["worst_kind"] == k)
                             for k in sorted({r["worst_kind"] for r in sp_rows})})
    kk = {r["gen_k"] for r in rows_out}
    cc = {r["gen_cap"] for r in rows_out}
    say("  생성 설정[저장]: `gen_k` %s · `gen_cap` %s" % (sorted(kk), sorted(cc)))
    say()
    say("  -> **k=4 에서 `max_drop` 격자는 0.25 다.** 변형 4샘플 중 1개만 실패해도 0.25 를")
    say("     찍어 spurious 가 된다(Amendment 2 가 k=4 를 민감도로 내린 그 이유).")
    say("     그리고 그 '실패' 의 다수가 **오답이 아니라 미완주**면 그 라벨은")
    say("     '모델이 취약하다' 가 아니라 **'변형에서 토큰 상한을 넘겼다'** 를 뜻한다.")
    say()
    say("## 6. 한 줄 정리 — 어느 수가 저장이고 어느 수가 재계산인가")
    say()
    say("  [저장]  `y`(전이 검정이 쓴 라벨) · `base_acc` · `max_drop` · `var_acc` · `var_detail` ·")
    say("          `n_fin`/`n_hit` · `worst_kind`/`worst_cause` · `gen_k`/`gen_cap` · `label_fin`")
    say("  [재계산] 위 4번의 `max_drop`·라벨 규칙 재적용(검증용) · 5번의 원인 집계 ·")
    say("          평가 39행 선정(텍스트 겹침 제외) · 2번의 npz↔JSON 대조")
    say("  **이번 분석에서 라벨을 새로 만들거나 바꾼 것은 없다.**")

    with (AUD / "label_provenance_rows.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "pidx", "y_npz", "json_label", "gen_k", "gen_cap", "n_fin", "n_hit",
                    "base_acc", "max_drop", "max_drop_fin", "label_fin", "label_major",
                    "worst_kind", "worst_unfin", "worst_wrong", "subject", "level",
                    "var_acc", "src"])
        for r in rows_out:
            wd = r["worst_cause"] or {}
            w.writerow([r["row"], r["pidx"], r["y_npz"], r["json_label"], r["gen_k"],
                        r["gen_cap"], r["n_fin"], r["n_hit"], "%.4f" % r["base_acc"],
                        "%.4f" % r["max_drop"], r["max_drop_fin"], r["label_fin"],
                        r["label_major"], r["worst_kind"], wd.get("n_unfin"),
                        wd.get("n_wrong"), r["subject"], r["level"],
                        json.dumps(r["var_acc"], ensure_ascii=False), ";".join(r["src"])])
    J = dict(n_eval=len(txt), mismatch_npz_json=[[i, bool(l), int(yy)] for i, _, l, yy in bad],
             recompute_maxdrop_mismatch=nmd, recompute_label_mismatch=nlb,
             spurious=len(sp_rows), spurious_unfin_dominant=unf,
             spurious_wrong_dominant=wrg, spurious_flip_on_label_fin=flip,
             gen_k=sorted(kk), gen_cap=sorted(cc), rows=rows_out)
    (AUD / "label_provenance.json").write_text(json.dumps(J, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
    (AUD / "label_provenance.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "label_provenance.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
