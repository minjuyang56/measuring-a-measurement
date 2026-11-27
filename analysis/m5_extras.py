"""#M5-REVAL 보고 보완 둘 — 채점기 출력에 **없던** 칸을 채운다.

왜 필요한가 (둘 다 지휘가 보고 항목으로 지정했는데 `validate_m5.py` 가 내지 않았다):

**(A) base_acc 와의 차이 CI.** 채점기는 `base_acc_auc` 를 숫자로만 적는다(0.7895).
  프로브 0.7143 보다 **높다**. "프로브가 base_acc 이상인가" 는 점추정치로 단정할 수 없으므로
  **문제 단위 paired bootstrap** 으로 차이의 95% CI 와 P(base_acc > 프로브) 를 낸다.

**(B) 항목 6 제외 민감도가 공허하게 통과했다.** 채점기 283줄이
  `채점 29행 밖의 중간대역/라벨없음 행: 0개` 를 찍었는데
   * `29` 는 **하드코딩 문자열**(AIME 검증 29행 시절의 잔재)이고 실제 n 은 45다 — 표시 버그.
   * `0개` 는 계산상 맞다: 중간대역 10행은 `probe_gen.py` 의 `label_map` 이 걸러
     `_m5` npz 에 **특징이 없다**. 즉 민감도를 **계산할 재료가 없었다.**
  그래서 `_m5all` npz(55행, 중간대역 포함)로 그 칸을 채운다 —
  중간대역 10행을 **전부 robust** / **전부 spurious** 로 놓고 AUC 를 다시 낸다.

`auc`·`exact_null` 은 기존 스크립트에서 import 한다(공식을 베껴 적지 않는다).
`_m5all` 은 주 채점기 글롭(`*2048*m5*`)과 충돌하므로 **저장소 밖**에서 읽는다.

실행: .venv/Scripts/python.exe analysis/m5_extras.py [--npz-all <경로>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / "audit/probe_mechanism"
RES = ROOT / "experiments/results"
sys.path.insert(0, str(ROOT / "analysis"))
from validate_0981_audit import auc, exact_null   # noqa: E402

LAB = RES / "vast/labelgen32k/61580046/out/Skywork-OR1-Math-7B_v2_labels.json"
NPZ = RES / "probe/Skywork-OR1-Math-7B_gen2048_m5.npz"
NBOOT = 20000
NMC = 200000          # 전수 열거가 불가능할 때의 몬테카를로 순열 수 (주 채점기와 같은 값)
EXACT_MAX = 5_000_000  # 조합 수 상한 — 넘으면 몬테카를로로 내려간다
OUT = []
NL = chr(10)


def null_p95(n_pos, n_neg, rng):
    """AUC 의 라벨 permutation null 95% 상단. **조합 수를 먼저 재고** 전수/MC 를 고른다.

    왜 필요한가 (2026-11-20 내 설계 오류): `exact_null` 을 조합 수 점검 없이 불렀다가
    '중간대역 전부 spurious' 칸에서 n_neg = 17 -> **C(55,17) ≈ 1.2e14** 가 되어
    `np.empty` 가 페타바이트를 요구하고 영원히 끝나지 않았다(8분 뒤 끊었다).
    AUC 의 순열 null 은 (n_pos, n_neg) 만으로 정해지므로 MC 로도 정확히 같은 분포를 근사한다.
    """
    import math
    nc = math.comb(n_pos + n_neg, n_neg)
    if nc <= EXACT_MAX:
        nv = exact_null(n_pos, n_neg)
        return float(np.percentile(nv, 95)), "전수 %d조합" % nc, nv
    y = np.r_[np.ones(n_pos, bool), np.zeros(n_neg, bool)]
    x = np.arange(n_pos + n_neg, dtype=float)       # 점수는 순위만 쓰므로 0..n-1 로 둔다
    vals = np.empty(NMC)
    for i in range(NMC):
        vals[i] = auc(rng.permutation(y), x)
    return float(np.percentile(vals, 95)), "몬테카를로 %d회 (전수 %.3g조합은 불가)" % (NMC, nc), vals


def say(m=""):
    print(m, flush=True)
    OUT.append(m)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def norm(t):
    return " ".join(str(t).split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-all", default="")
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    z = np.load(AUD / "direction_w.npz", allow_pickle=True)
    lay = int(z["layer"][0])
    w = np.asarray(z["w_descriptive"], float)
    b = float(z["b_descriptive"][0])
    d = np.load(NPZ, allow_pickle=True)
    s = d["h%d" % lay] @ w + b
    y = d["y"].astype(bool)
    ba = np.asarray(d["base_acc"], float)

    say("#M5-REVAL 보고 보완 — 차이 CI + 항목 6 제외 민감도")
    say("=" * 92)
    say("동결 프로브 sha256 %s · 층 %d" % (sha(AUD / "direction_w.npz"), lay))
    say("주 특징 %s" % NPZ.name)
    say("  sha256 %s · 행 %d (robust %d / spurious %d)"
        % (sha(NPZ), len(y), int(y.sum()), int((~y).sum())))
    say("")

    # ── (A) paired bootstrap: 프로브 vs base_acc ──────────────────────────
    say("## (A) base_acc 와의 차이 — 문제 단위 paired bootstrap %d회" % NBOOT)
    a_p, a_b = float(auc(y, s)), float(auc(y, ba))
    say("  프로브 AUC %.4f  ·  base_acc AUC %.4f  ·  점추정 차 **%+.4f**" % (a_p, a_b, a_p - a_b))
    n = len(y)
    dif, pp, bb = [], [], []
    for _ in range(NBOOT):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.sum() == 0 or (~yy).sum() == 0:
            continue
        x1, x2 = float(auc(yy, s[idx])), float(auc(yy, ba[idx]))
        pp.append(x1)
        bb.append(x2)
        dif.append(x1 - x2)
    dif = np.array(dif)
    say("  유효 재추출 %d / %d" % (len(dif), NBOOT))
    lo, hi = float(np.percentile(dif, 2.5)), float(np.percentile(dif, 97.5))
    say("  차(프로브 − base_acc) 95%% CI = **[%+.4f, %+.4f]**  ·  0 포함 %s"
        % (lo, hi, "**예**" if lo <= 0 <= hi else "아니오"))
    say("  P(base_acc > 프로브) = **%.3f**  ·  P(프로브 > base_acc) = %.3f"
        % (float((dif < 0).mean()), float((dif > 0).mean())))
    say("  각 AUC 의 95%% CI: 프로브 [%.3f, %.3f] · base_acc [%.3f, %.3f]"
        % (np.percentile(pp, 2.5), np.percentile(pp, 97.5),
           np.percentile(bb, 2.5), np.percentile(bb, 97.5)))
    say("  -> 읽는 법: 점추정치로 우월·열등을 단정하지 않는다. CI 가 0 을 포함하면 구분 불가다.")
    say("")

    # ── (B) 항목 6 제외 민감도 ───────────────────────────────────────────
    say("## (B) 항목 6 제외 민감도 — 중간대역 10행을 전부 robust / 전부 spurious 로")
    say("  채점기 283줄은 이 칸을 **공허하게 통과**했다: '채점 29행 밖의 … 0개'")
    say("    · '29' 는 하드코딩 문자열(AIME 29행 시절 잔재) — 실제 n 은 45다 (표시 버그)")
    say("    · '0개' 는 계산상 맞다 — 중간대역 특징이 `_m5` npz 에 **없다**(label_map 이 걸렀다)")
    cand = Path(a.npz_all) if a.npz_all else None
    res_b = None
    if not (cand and cand.is_file()):
        say("  -> `_m5all` npz 가 없어 **여전히 계산 불가**. --npz-all 로 경로를 준다.")
    else:
        da = np.load(cand, allow_pickle=True)
        sa = da["h%d" % lay] @ w + b
        pa = [norm(x) for x in da["problems"]]
        rows = json.loads(LAB.read_text(encoding="utf-8"))
        lab_by_text = {norm(r["problem"]): r for r in rows}
        say("  보완 특징 %s" % cand.name)
        say("    sha256 %s · 행 %d" % (sha(cand), len(pa)))
        main_txt = {norm(x) for x in d["problems"]}
        mid, miss = [], 0
        for i, t2 in enumerate(pa):
            r = lab_by_text.get(t2)
            if r is None:
                miss += 1
            elif r.get("label") is None:
                mid.append(i)
        say("    중간대역 행 **%d개** 식별 (라벨 JSON 매칭 실패 %d)" % (len(mid), miss))
        keep_main = [i for i, t2 in enumerate(pa) if t2 in main_txt]
        say("    주 45행과 겹치는 행 %d개" % len(keep_main))
        y_main = np.array([bool(lab_by_text[pa[i]]["label"]) for i in keep_main])
        a_rep = float(auc(y_main, sa[keep_main]))
        say("    재현 점검: 보완 파일의 주 45행 AUC %.4f  (주 분석 %.4f · 차 %+.2e)"
            % (a_rep, a_p, a_rep - a_p))
        res_b = dict(auc_reproduced=a_rep, n_mid=len(mid), n_main_overlap=len(keep_main))
        for lab_val, nm in ((True, "전부 robust"), (False, "전부 spurious")):
            idx = keep_main + mid
            yy = np.r_[y_main, np.full(len(mid), lab_val)]
            aa = float(auc(yy, sa[idx]))
            n95, how, nv = null_p95(int(yy.sum()), int((~yy).sum()), rng)
            p1 = float((nv >= aa).mean())
            say("    중간대역 %s -> n %d (robust %d / spurious %d) · AUC **%.4f**"
                % (nm, len(yy), int(yy.sum()), int((~yy).sum()), aa))
            say("        null95 %.4f (%s) · 단측 p %.5f %s"
                % (n95, how, p1, "**넘음**" if aa > n95 else "못 넘음"))
            res_b["all_" + ("robust" if lab_val else "spurious")] = dict(
                n=int(len(yy)), n_pos=int(yy.sum()), n_neg=int((~yy).sum()), auc=aa,
                null_p95=n95, null_how=how, p_one_sided=p1)
        say("    -> 이 두 칸은 **보고용**이다. 중간대역의 참 라벨은 '제외' 이고 둘 다 가정이다.")
    say("")
    say("=" * 92)
    say("주 판정은 `validate_m5.py` 의 3단계 규칙으로만 한다 — 이 보완 수치로 바꾸지 않는다.")

    rep = RES / "m5_extras.txt"
    rep.write_text(NL.join(OUT) + NL, encoding="utf-8")
    (RES / "m5_extras.json").write_text(json.dumps(dict(
        probe_sha256=sha(AUD / "direction_w.npz"), npz=NPZ.name, npz_sha256=sha(NPZ),
        layer=lay, n=int(len(y)), auc_probe=a_p, auc_base_acc=a_b,
        diff_point=a_p - a_b, diff_ci=[lo, hi],
        p_base_gt_probe=float((dif < 0).mean()), nboot_valid=int(len(dif)),
        item6=res_b), ensure_ascii=False, indent=1), encoding="utf-8")
    print(NL + "저장 %s · %s" % (rep, RES / "m5_extras.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
