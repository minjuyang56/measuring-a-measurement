"""E0 — M1~M5 가 쓸 표를 실제로 조립해 본다 (GPU 0).

묻는 것 셋:
  (A) 시험지 A = 주최측 라벨 33문제가 어느 파일에 있고 특징·라벨·길이가 다 맞물리는가
  (B) M1 의 연속 타깃(max_drop)을 **세 모델 전부** 에서 npz 행에 붙일 수 있는가
      — CLAUDE.md 는 "Olmo off40 k=8 라벨 JSON 이 저장소에 없다" 고 적어 뒀다. 그게 맞는지 확인한다
  (C) M3 의 길이 변수(words)가 학습·시험 양쪽에 있는가

붙이기는 **pidx 가 아니라 문제 텍스트**로 한다 — pidx 는 풀 크기 n 에 따라 달라져서
같은 번호가 다른 문제다(CLAUDE.md #TEMP-SENS·#FLIP-ENT 의 그 함정).

사용: .venv/Scripts/python.exe analysis/aaai_e0_tables.py
출력: experiments/results/aaai_e0_tables.txt
"""

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "experiments/results"
PROBE = RES / "probe"
OUT = RES / "aaai_e0_tables.txt"
L = []

MODELS = ["Skywork-OR1-Math-7B", "Olmo-3-7B-Think", "DeepSeek-R1-0528-Qwen3-8B"]


def out(s=""):
    print(s, flush=True)
    L.append(s)


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def load(name):
    p = PROBE / name
    return np.load(p, allow_pickle=True) if p.exists() else None


def main():
    out("E0 — AAAI M1~M5 재료 조립 검사")
    out("=" * 78)

    # ── (A) 시험지 A: 주최측 33문제 ───────────────────────────────────
    out()
    out("[A] 시험지 A = 주최측 라벨 33문제")
    for m in MODELS:
        z33 = load("%s_org33.npz" % m)       # 창 2048 풀이 도중 특징 (0.610 / 0.573)
        zoff = load("%s_official.npz" % m)   # 문제 텍스트 특징 (#77 외부테스트)
        zoff2 = load("%s_official_v2.npz" % m)
        line = ["  %-28s" % m]
        for tag, z in (("org33", z33), ("official", zoff), ("official_v2", zoff2)):
            if z is None:
                line.append("%s=없음" % tag)
                continue
            keys = set(z.keys())
            n = len(z["pidx"]) if "pidx" in keys else -1
            xk = [k for k in keys if k == "X" or k.startswith("h")]
            line.append("%s=n%d[%s]%s%s" % (
                tag, n, ",".join(sorted(xk)),
                "+y" if "y" in keys else "",
                "+words" if "words" in keys else ""))
        out(" ".join(line))

    # 라벨 출처: 공식 parquet → 문제단위 33
    try:
        import sys
        sys.path.insert(0, str(ROOT / "experiments"))
        from h21_uncertainty import problems as org_problems
        probs = org_problems()
        out("  주최측 문제단위 라벨: h21_uncertainty.problems() → %d문제 · robust %d / spurious %d"
            % (len(probs), sum(1 for p in probs if p[1]), sum(1 for p in probs if not p[1])))
        out("  (출처 parquet: experiments/results/train-main-v2.parquet)")
        org_txt = [norm(p[0]) for p in probs]
    except Exception as e:
        out("  ** 주최측 라벨 로드 실패: %s %s" % (type(e).__name__, e))
        org_txt = []

    # ── (B) M1 연속 타깃 — 모델별 max_drop 을 npz 행에 붙일 수 있나 ──
    out()
    out("[B] M1 연속 타깃 — 라벨 JSON 의 max_drop ↔ 학습 npz 행 붙이기")
    #  라벨 JSON 전수에서 (모델, 문제텍스트) → max_drop·base_acc·label·gen_k 로 색인
    idx = {}
    for j in sorted(RES.rglob("*_labels*.json")):
        try:
            rows = json.loads(j.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(rows, list):
            continue
        mod = None
        for m in MODELS:
            if j.name.startswith(m):
                mod = m
                break
        if mod is None:
            mod = "merged/other"
        for r in rows:
            if not isinstance(r, dict) or "problem" not in r:
                continue
            key = (mod, norm(r["problem"]))
            if key not in idx:
                idx[key] = dict(src=j.name, pod=j.parent.parent.name,
                                max_drop=r.get("max_drop"), base_acc=r.get("base_acc"),
                                label=r.get("label"), gen_k=r.get("gen_k"),
                                n_fin=r.get("n_fin"), n_hit=r.get("n_hit"),
                                var_acc=r.get("var_acc"))
    out("  라벨 JSON 색인: (모델,문제) %d쌍" % len(idx))

    for m in MODELS:
        z = load("%s_gen2048%s.npz" % (m, "_supp" if m.startswith("DeepSeek") else ""))
        if z is None or "problems" not in z and "words" not in z:
            out("  %-28s gen2048 npz 없음 또는 텍스트 없음" % m)
            continue
        keys = set(z.keys())
        txts = [norm(t) for t in z["problems"]] if "problems" in keys else None
        n = len(z["y"])
        if txts is None:
            out("  %-28s n=%d · npz 에 problems 키 없음 → 텍스트 붙이기 불가" % (m, n))
            continue
        hit = sum(1 for t in txts if (m, t) in idx)
        md = [idx[(m, t)]["max_drop"] for t in txts if (m, t) in idx]
        md = [x for x in md if x is not None]
        src = {idx[(m, t)]["src"] for t in txts if (m, t) in idx}
        out("  %-28s n=%d · 라벨매칭 %d/%d · max_drop %d개 · 출처 %s"
            % (m, n, hit, n, len(md), sorted(src)))
        if md:
            out("      max_drop 값 %d종: %s" % (len(set(md)), sorted(set(md))[:10]))

    # ── (C) M3 길이 변수 ──────────────────────────────────────────────
    out()
    out("[C] M3 길이 변수 (words)")
    for m in MODELS:
        for tag in ("gen2048", "gen2048_supp", "official", "official_v2", "org33"):
            z = load("%s_%s.npz" % (m, tag))
            if z is None:
                continue
            k = set(z.keys())
            if "words" in k:
                w = np.asarray(z["words"], dtype=float)
                out("  %-28s %-14s words n=%d 중앙 %.0f [%.0f, %.0f]"
                    % (m, tag, len(w), np.median(w), w.min(), w.max()))
            else:
                out("  %-28s %-14s words **없음** (키: %s)"
                    % (m, tag, ",".join(sorted(k))[:70]))

    # 공식 33 의 길이는 주최측 문제 텍스트에서 직접 셀 수 있다
    if org_txt:
        wl = [len(t.split()) for t in org_txt]
        out("  주최측 33문제 길이(공백 분리): 중앙 %.0f [%d, %d] — 텍스트에서 직접 계산 가능"
            % (float(np.median(wl)), min(wl), max(wl)))

    # ── (D) 겹침 확인 — 학습셋과 시험지 A 가 섞이지 않는가 ────────────
    out()
    out("[D] 누출 점검 — 학습(자체 라벨) ∩ 시험지 A(주최측 33)")
    if org_txt:
        oset = set(org_txt)
        for m in MODELS:
            z = load("%s_gen2048%s.npz" % (m, "_supp" if m.startswith("DeepSeek") else ""))
            if z is None or "problems" not in set(z.keys()):
                continue
            txts = {norm(t) for t in z["problems"]}
            out("  %-28s 자체 %d문제 ∩ 공식 33 = **%d건**" % (m, len(txts), len(txts & oset)))

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    out()
    out("저장 %s" % OUT)


if __name__ == "__main__":
    main()
