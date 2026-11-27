"""#M5-REVAL 보조 분석 — 동결 프로브 점수 vs **연속 `max_drop`** 의 Spearman rho.

**탐색적이다.** 명세·사유·시각 증거는 `audit/probe_mechanism/M5_SECONDARY_SPEC.md`
(커밋 e610559). 요약: 변형 산출물(15:34:33)이 명세 커밋(15:39:50)보다 앞서고,
나는 이미 연속 `max_drop` 의 주변분포를 봤다. 관계는 안 봤지만 사전등록 자격은 없다.

고정된 것 (결과 보고 뒤집지 않는다):
  * 대상 = 채택 55문제 전부 (**중간대역 10 포함**). 미완주 처리는 주 분석과 동일.
  * 주보조 rho(프로브 점수, max_drop) — **단측 rho < 0** (발견셋 -0.4082, p 0.025)
  * 비교용 rho(base_acc,   max_drop) — **단측 rho > 0** (발견셋 +0.2067;
    `max_drop = base_acc - min(var_acc)` 이므로 기계적으로 양수 = 예측자가 아니라 교란 크기)
  * 문제 단위 permutation **10,000** 단측 p · 부트스트랩 95% CI **10,000**
  * 부호가 서로 반대라 비교는 **|rho| 와 단측 p** 로 한다.

중간대역 행은 `probe_gen.py` 의 `label_map` 이 걸러내므로(bool 라벨만 통과) 특징이
`_m5` npz 에 없다. 그래서 `_m5all` npz(라벨 필터를 우회해 55행 전부 추출한 것)를 쓴다.
**`_m5all` 의 `y`/`y_fin`/`y_major` 는 무효다** — 이 스크립트는 `h{층}`·`pidx`·`base_acc`
만 읽고 라벨은 원본 JSON 에서 가져온다.

실행: .venv/Scripts/python.exe analysis/m5_secondary_rho.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, pearsonr

ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / "audit/probe_mechanism"
RES = ROOT / "experiments/results"
LAB = RES / "vast/labelgen32k/61580046/out/Skywork-OR1-Math-7B_v2_labels.json"
NPERM = 10000
NBOOT = 10000
#  발견셋에서 고정한 단측 방향 (M5_SECONDARY_SPEC.md)
DIR = {"probe": -1, "base_acc": +1}
DISC = {"probe": -0.4082, "base_acc": +0.2067}

OUT = []


def say(m=""):
    print(m, flush=True)
    OUT.append(m)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rho_tests(x, y, side, rng):
    """Spearman rho + 단측 permutation p + 부트스트랩 CI. side = -1 또는 +1."""
    r = float(spearmanr(x, y).statistic)
    #  permutation: y 를 행 단위로 섞는다 (문제 단위 = 행 단위, 각 행이 한 문제다)
    null = np.empty(NPERM)
    for i in range(NPERM):
        null[i] = spearmanr(x, rng.permutation(y)).statistic
    #  단측: 고정 방향으로 '관측만큼 또는 더 극단'
    if side < 0:
        p = (int((null <= r).sum()) + 1) / (NPERM + 1)
        n95 = float(np.percentile(null, 5))          # 그 방향의 null 5% 하단
    else:
        p = (int((null >= r).sum()) + 1) / (NPERM + 1)
        n95 = float(np.percentile(null, 95))
    #  부트스트랩: 문제 재추출
    n = len(x)
    bs = np.empty(NBOOT)
    for i in range(NBOOT):
        idx = rng.integers(0, n, n)
        if len(np.unique(x[idx])) < 3 or len(np.unique(y[idx])) < 3:
            bs[i] = np.nan
            continue
        bs[i] = spearmanr(x[idx], y[idx]).statistic
    bs = bs[~np.isnan(bs)]
    lo, hi = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if len(bs) else (np.nan, np.nan)
    pr = float(pearsonr(x, y).statistic)
    return dict(rho=r, p_one=p, null_tail=n95, ci=[lo, hi], pearson=pr, n=n, nboot=len(bs))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-all", default="", help="_m5all npz 경로(저장소 밖). 주 글롭과 충돌을 피한다")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    say("#M5-REVAL 보조 분석 — 연속 max_drop Spearman rho  [**탐색적**]")
    say("=" * 92)
    say("명세 audit/probe_mechanism/M5_SECONDARY_SPEC.md (커밋 e610559) · 탐색적 사유는 그 파일에.")
    say("")

    #  ── 동결 프로브
    wz = AUD / "direction_w.npz"
    z = np.load(wz, allow_pickle=True)
    lay = int(z["layer"][0])
    w = np.asarray(z["w_descriptive"], float)
    b = float(z["b_descriptive"][0])
    say("동결 프로브 %s" % wz.name)
    say("  sha256 %s" % sha(wz))
    say("  층 %d · |w| %.4f · b %.4f · dim %d  (재적합 없음)"
        % (lay, float(np.linalg.norm(w)), b, w.size))

    #  ── 특징: _m5all 우선, 없으면 _m5 (행 수를 명시)
    cand = ([Path(a.npz_all)] if a.npz_all else []) + \
           [RES / "probe/Skywork-OR1-Math-7B_gen2048_m5all.npz",
            RES / "probe/Skywork-OR1-Math-7B_gen2048_m5.npz"]
    npz = next((p for p in cand if p.is_file()), None)
    if npz is None:
        raise SystemExit("특징 npz 가 없다 — probe_gen.py 를 먼저 돌려라")
    d = np.load(npz, allow_pickle=True)
    say("")
    say("특징 %s" % npz.name)
    say("  sha256 %s" % sha(npz))
    full = "m5all" in npz.name
    say("  행 %d · %s" % (len(d["pidx"]),
                          "**중간대역 포함(55 목표)**" if full
                          else "**중간대역 제외 45행 — 명세의 '55문제 전부' 와 다르다**"))

    #  ── 라벨 JSON 에서 연속 max_drop 조인 (npz 에는 max_drop 이 없다)
    rows = json.loads(LAB.read_text(encoding="utf-8"))
    md = {int(r["pidx"]): float(r["max_drop"]) for r in rows if r.get("max_drop") is not None}
    say("")
    say("라벨 %s" % LAB.name)
    say("  sha256 %s" % sha(LAB))
    say("  max_drop 보유 %d행" % len(md))

    pid = [int(p) for p in d["pidx"]]
    keep = [i for i, p in enumerate(pid) if p in md]
    s = d["h%d" % lay][keep] @ w + b
    y = np.array([md[pid[i]] for i in keep])
    ba = np.asarray(d["base_acc"], float)[keep]
    say("  조인 성공 %d행 (특징 %d · max_drop %d)" % (len(keep), len(pid), len(md)))
    uniq = dict(sorted(__import__("collections").Counter(np.round(y, 3)).items()))
    say("  대상 max_drop 분포: %s" % {float(k): int(v) for k, v in uniq.items()})

    #  ── 두 칸
    say("")
    say("=" * 92)
    res = {}
    for name, x, side in (("probe", s, DIR["probe"]), ("base_acc", ba, DIR["base_acc"])):
        r = rho_tests(np.asarray(x, float), y, side, rng)
        res[name] = r
        lab = "프로브 점수" if name == "probe" else "base_acc  "
        say("%s  (단측 방향 고정 rho %s 0 · 발견셋 %+.4f)"
            % (lab, "<" if side < 0 else ">", DISC[name]))
        say("   rho = **%+.4f**  |rho| %.4f  · 단측 permutation p = **%.4f**  (perm %d)"
            % (r["rho"], abs(r["rho"]), r["p_one"], NPERM))
        say("   null %s%% 꼬리 = %+.4f   부트스트랩 95%% CI = [%+.4f, %+.4f]  (유효 %d)"
            % (5 if side < 0 else 95, r["null_tail"], r["ci"][0], r["ci"][1], r["nboot"]))
        say("   Pearson r = %+.4f · n = %d" % (r["pearson"], r["n"]))
        hit = (r["rho"] <= r["null_tail"]) if side < 0 else (r["rho"] >= r["null_tail"])
        say("   -> 고정 방향에서 null 꼬리 %s" % ("**넘음**" if hit else "못 넘음"))
        say("")

    #  ── 비교 (|rho|)
    say("=" * 92)
    pa, bb = res["probe"], res["base_acc"]
    say("비교 (부호가 반대라 |rho| 로 본다):  프로브 %.4f  vs  base_acc %.4f  → 차 %+.4f"
        % (abs(pa["rho"]), abs(bb["rho"]), abs(pa["rho"]) - abs(bb["rho"])))
    say("단측 p:  프로브 %.4f  vs  base_acc %.4f" % (pa["p_one"], bb["p_one"]))
    say("")
    say("읽는 법 (명세에 박아 둔 그대로):")
    say("  * 이 수치로 주 분석 3단계 판정을 바꾸지 않는다.")
    say("  * rho 가 유의해도 '효과 크기 재현' 으로 적지 않는다 — 다른 타깃(연속)·다른 통계량이다.")
    say("  * base_acc 쪽은 예측자 기준선이 아니라 **교란의 크기**다"
        " (max_drop = base_acc - min(var_acc) 이므로 양수가 기계적이다).")
    if not full:
        say("  * **경고**: 중간대역 10행이 빠진 45행으로 계산했다 — 명세와 다르다.")

    rep = RES / "m5_secondary_rho.txt"
    rep.write_text("\n".join(OUT) + "\n", encoding="utf-8")
    (RES / "m5_secondary_rho.json").write_text(
        json.dumps(dict(npz=npz.name, npz_sha256=sha(npz), labels_sha256=sha(LAB),
                        probe_sha256=sha(wz), layer=lay, n=int(len(keep)),
                        full_55=bool(full), nperm=NPERM, nboot=NBOOT,
                        direction=DIR, discovery_rho=DISC, result=res),
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n저장 %s · %s" % (rep, RES / "m5_secondary_rho.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
