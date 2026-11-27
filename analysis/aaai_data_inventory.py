"""AAAI-27 M1~M5 를 돌릴 수 있는가 — 디스크에 남은 재료를 전수 조사한다.

M1(soft label) 은 연속 타깃(max_drop 또는 base_acc)을, M2(신뢰도 가중) 는 k 와 재샘플 쌍을,
M3(길이 제거) 는 문제 텍스트를, 전부 **GPU 0** 으로 요구한다. 그 재료가 실제로 있는지
추측하지 않고 파일을 열어 센다. 없으면 그 방법은 '불가' 로 보고하고 설계를 바꾼다.

사용: .venv/Scripts/python.exe analysis/aaai_data_inventory.py
출력: experiments/results/aaai_data_inventory.txt
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PROBE = ROOT / "experiments/results/probe"
OUT = ROOT / "experiments/results/aaai_data_inventory.txt"
L = []


def out(s=""):
    print(s, flush=True)
    L.append(s)


ALIAS = {
    "Skywork-OR1-Math-7B": "Skywork/Skywork-OR1-Math-7B",
    "Olmo-3-7B-Think": "allenai/Olmo-3-7B-Think",
    "DeepSeek-R1-0528-Qwen3-8B": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
}


def main():
    out("AAAI M1~M5 재료 조사")
    out("=" * 78)

    # ── 1. 특징 npz ────────────────────────────────────────────────────
    out()
    out("[1] 특징 npz (probe/)")
    if not PROBE.is_dir():
        out("  ** probe/ 디렉터리 없음 — 전체 계획 불가 **")
    files = sorted(PROBE.glob("*.npz")) if PROBE.is_dir() else []
    out("  파일 %d개 · 합계 %.1f MB" % (
        len(files), sum(f.stat().st_size for f in files) / 1048576))
    for f in files:
        try:
            z = np.load(f, allow_pickle=True)
            keys = list(z.keys())
            nrow = None
            for k in ("y", "X", "pidx"):
                if k in z:
                    nrow = len(z[k])
                    break
            hk = sorted(k for k in keys if k.startswith("h"))
            out("  %-52s rows=%-5s keys=%s" % (
                f.name, nrow, ",".join(keys[:12]) + ("..." if len(keys) > 12 else "")))
            if hk:
                for k in hk:
                    out("      %s shape=%s" % (k, tuple(z[k].shape)))
        except Exception as e:
            out("  %-52s ** 열기 실패 %s" % (f.name, type(e).__name__))

    # ── 2. 연속 라벨(max_drop) 가용성 — M1 의 전제 ────────────────────
    out()
    out("[2] 연속 타깃 (M1) — 라벨 JSON 의 max_drop / base_acc")
    jsons = sorted((ROOT / "experiments/results").rglob("*_labels*.json"))
    out("  라벨 JSON %d개" % len(jsons))
    per_model = {}
    for j in jsons:
        try:
            rows = json.loads(j.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(rows, dict):
            rows = rows.get("rows", rows.get("labels", []))
        if not isinstance(rows, list) or not rows:
            continue
        r0 = rows[0] if isinstance(rows[0], dict) else {}
        has_md = sum(1 for r in rows if isinstance(r, dict) and r.get("max_drop") is not None)
        has_ba = sum(1 for r in rows if isinstance(r, dict) and r.get("base_acc") is not None)
        has_lab = sum(1 for r in rows if isinstance(r, dict) and r.get("label") is not None)
        gk = {r.get("gen_k") for r in rows if isinstance(r, dict)}
        pod = j.parent.parent.name
        out("  %-46s n=%-4d max_drop=%-4d base_acc=%-4d label=%-4d gen_k=%s  [%s]"
            % (j.name[:46], len(rows), has_md, has_ba, has_lab,
               sorted(x for x in gk if x is not None), pod))
        if r0:
            per_model.setdefault(j.name.split("_")[0], []).append(j.name)
    out()
    out("  첫 행 키 예시: %s" % (sorted(r0.keys()) if r0 else "없음"))

    # ── 3. npz 안의 메타 (base_acc·gen_k) ─────────────────────────────
    out()
    out("[3] npz 메타 — y / y_fin / y_major / base_acc / gen_k / pidx")
    for f in files:
        try:
            z = np.load(f, allow_pickle=True)
        except Exception:
            continue
        have = [k for k in ("y", "y_fin", "y_major", "base_acc", "gen_k", "pidx",
                            "max_drop", "n_tok", "correct", "text") if k in z]
        if have:
            det = []
            for k in have:
                v = z[k]
                try:
                    u = len(np.unique(v))
                except Exception:
                    u = "?"
                det.append("%s(u=%s)" % (k, u))
            out("  %-52s %s" % (f.name, " ".join(det)))

    # ── 4. 문제 텍스트 (M3 길이) ──────────────────────────────────────
    out()
    out("[4] 문제 텍스트 (M3 의 길이 변수)")
    for name in ("org33_problems.json",):
        p = ROOT / "experiments/results" / name
        out("  %s : %s" % (name, "있음 %d bytes" % p.stat().st_size if p.exists() else "없음"))
    for f in files:
        try:
            z = np.load(f, allow_pickle=True)
        except Exception:
            continue
        if "nwords" in z or "words" in z or "text" in z:
            out("  %-52s 길이 관련 키 있음" % f.name)

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    out()
    out("저장 %s" % OUT)


if __name__ == "__main__":
    main()
