"""Camera-ready 그림 1 (리뷰어 jEia 요청) — `max_drop` 분포에 0.10 / 0.25 구간 표시.

왜 이 그림인가: 논문의 머리글 주장(해상도 간격)이 **눈으로 보이는 유일한 자리**다.
주최측 `max_drop` 은 0.01 격자(35개 값), 우리 k=8 은 0.125 격자(9개 값)이고,
라벨 규칙의 두 임계(<=0.10 robust · >=0.25 spurious)와 그 사이 제외 구간이 같은 축에 있다.

데이터: 주최측 = `train-main-v2.parquet` (82행) · 우리 = 93행 프로브 학습셋의 라벨 JSON
(pidx 를 특징 npz 와 맞춰 **같은 93행만** 쓴다 — 다른 행을 섞으면 그림이 본문과 어긋난다).

실행: .venv/Scripts/python.exe analysis/cr_fig_maxdrop.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                        # noqa: E402
import pandas as pd                       # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "experiments" / "results" / "probe"
LG = ROOT / "experiments" / "results" / "runpod" / "labelgen32k"
#  93행 프로브 학습셋과 **같은** 라벨 출처 (#DS-RELABEL 이후 깨끗한 파일)
OURS = [("Skywork-OR1-Math-7B_gen2048.npz",
         LG / "pj7vh1qllei51i/out/Skywork-OR1-Math-7B_off40_v2_labels.json"),
        ("Olmo-3-7B-Think_gen2048.npz",
         LG / "i6hxd8z437eas4/out/Olmo-3-7B-Think_off40_v2_labels.json"),
        ("DeepSeek-R1-0528-Qwen3-8B_gen2048_supp.npz",
         LG / "mbpc29h3v7um64/out/DeepSeek-R1-0528-Qwen3-8B_off40_v2_labels.json")]
ALT = {"Olmo-3-7B-Think_gen2048.npz": LG / "ofclt769pgvn6u/out/Olmo-3-7B-Think_v3_labels.json"}
OUT = []


def say(m=""):
    print(m, flush=True)
    OUT.append(m)


def main():
    #  주최측
    org = pd.read_parquet(ROOT / "experiments/results/train-main-v2.parquet")
    o_md = np.asarray(org["max_drop"].dropna(), float)
    say("# 그림 1 — max_drop 분포와 라벨 임계 (0.10 / 0.25)")
    say("=" * 92)
    say(f"주최측 train-main-v2: {len(o_md)}행 · 서로 다른 값 **{len(set(np.round(o_md, 4)))}개** "
        f"· 범위 [{o_md.min():+.3f}, {o_md.max():+.3f}]")
    gaps = np.diff(np.unique(np.round(o_md, 4)))
    say(f"   값 사이 최소 간격 {gaps.min():.3f}  → 격자 0.01")

    #  우리 93행 — pidx 로 맞춘다
    mine, per = [], {}
    for npz_name, lab in OURS:
        z = np.load(P / npz_name, allow_pickle=True)
        k8 = np.asarray(z["gen_k"], int) == 8
        pid = set(int(p) for p in np.asarray(z["pidx"])[k8])
        src = lab
        rows = json.loads(Path(src).read_text(encoding="utf-8"))
        got = {int(r["pidx"]): r for r in rows if r.get("max_drop") is not None}
        hit = sorted(pid & set(got))
        if len(hit) < len(pid) and npz_name in ALT:
            rows2 = json.loads(ALT[npz_name].read_text(encoding="utf-8"))
            got.update({int(r["pidx"]): r for r in rows2 if r.get("max_drop") is not None})
            hit = sorted(pid & set(got))
            src = f"{lab.name} + {ALT[npz_name].name}"
        v = [float(got[p]["max_drop"]) for p in hit]
        per[npz_name.split("_gen")[0]] = v
        mine += v
        say(f"우리 {npz_name.split('_gen')[0]:<26} npz {len(pid)}행 · max_drop 매칭 **{len(v)}** "
            f"· 출처 {src if isinstance(src, str) else src.name}")
    m_md = np.asarray(mine, float)
    say(f"우리 합계 {len(m_md)}행 · 서로 다른 값 **{len(set(np.round(m_md, 4)))}개** "
        f"· 범위 [{m_md.min():+.3f}, {m_md.max():+.3f}]")
    gm = np.diff(np.unique(np.round(m_md, 4)))
    if len(gm):
        say(f"   값 사이 최소 간격 {gm.min():.3f}  → 격자 0.125 (= 1/8)")
    say(f"   중간대역(0.10, 0.25) 안의 행: 주최측 {int(((o_md > 0.10) & (o_md < 0.25)).sum())} "
        f"· 우리 {int(((m_md > 0.10) & (m_md < 0.25)).sum())} (우리 라벨은 그 대역을 **제외**해 만들었다)")

    #  ── 그림
    fig, axes = plt.subplots(2, 1, figsize=(5.4, 3.5), sharex=True,
                             gridspec_kw=dict(height_ratios=[1, 1], hspace=0.18))
    bins = np.arange(-0.125, 1.0001, 0.025)
    for ax, data, title, col in ((axes[0], o_md, f"organisers' labels ($n={len(o_md)}$, grid 0.01)", "#3b6ea5"),
                                 (axes[1], m_md, f"our labels, $k=8$ ($n={len(m_md)}$, grid 0.125)", "#b5651d")):
        ax.hist(data, bins=bins, color=col, edgecolor="white", linewidth=0.3)
        ax.axvspan(0.10, 0.25, color="0.85", zorder=0)
        for x in (0.10, 0.25):
            ax.axvline(x, color="0.35", lw=0.8, ls="--")
        ax.set_title(title, fontsize=8, pad=2)
        ax.tick_params(labelsize=7)
        ax.set_ylabel("rows", fontsize=8)
    axes[0].text(0.175, axes[0].get_ylim()[1] * 0.72, "withheld", fontsize=6.5,
                 ha="center", color="0.25")
    axes[1].set_xlabel(r"$\mathrm{max\_drop} = \mathrm{base\_acc} - \min_t \mathrm{var\_acc}_t$"
                       "\n" r"robust $\leq 0.10$        $\geq 0.25$ spurious", fontsize=8)
    axes[1].set_xlim(-0.14, 1.0)
    fig.tight_layout(pad=0.4)
    fig.savefig(ROOT / "reports" / "fig_maxdrop.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "reports" / "fig_maxdrop.png", dpi=200, bbox_inches="tight")
    say("")
    say("저장 reports/fig_maxdrop.pdf · .png")

    rep = ROOT / "experiments" / "results" / "cr_fig_maxdrop.txt"
    rep.write_text("\n".join(OUT) + "\n", encoding="utf-8")
    (ROOT / "experiments" / "results" / "cr_fig_maxdrop.json").write_text(json.dumps(
        dict(org_n=len(o_md), org_distinct=len(set(np.round(o_md, 4))),
             ours_n=len(m_md), ours_distinct=len(set(np.round(m_md, 4))),
             org_midband=int(((o_md > 0.10) & (o_md < 0.25)).sum()),
             ours_midband=int(((m_md > 0.10) & (m_md < 0.25)).sum()),
             per_model={k: len(v) for k, v in per.items()}),
        ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
