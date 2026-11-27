"""#M5-REVAL 사전지정 민감도 **S1 · S2** — 제외 후 AUC 와 그 n 의 정확 permutation null.

명세·제외 pidx 목록은 `audit/probe_mechanism/M5_SENSITIVITY_SPEC.md` (커밋 df9dbb0,
**프로브 점수 보기 전**에 고정). 이 스크립트는 그 파일에서 목록을 **읽어서** 쓴다 —
여기에 숫자를 다시 적으면 두 곳이 어긋날 수 있다.

고정된 것:
  * 같은 동결 프로브 · 같은 층 · 같은 점수식(`w·x + b`). **재적합 없음.**
  * 각 칸마다 그 (n_pos, n_neg) 의 **정확 permutation null**(전수 열거) 95% 상단.
  * **주 판정을 바꾸지 않는다.** 주 분석은 `m5_markers.json` 의 `rule` 로만 판정한다.
  * S2 는 spurious 를 3 으로 줄여 주 분석의 정지 규칙(<=3 판정 불가) 영역에 들어간다
    -> 숫자만 적고 결론에 쓰지 않는다.

`auc` 와 `exact_null` 은 기존 스크립트에서 **import** 한다(공식을 베껴 적지 않는다).

실행: .venv/Scripts/python.exe analysis/m5_sensitivity_s1s2.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / "audit/probe_mechanism"
RES = ROOT / "experiments/results"
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(AUD))

from validate_0981_audit import auc, exact_null, resid   # noqa: E402

SPEC = AUD / "M5_SENSITIVITY_SPEC.md"
NPZ = RES / "probe/Skywork-OR1-Math-7B_gen2048_m5.npz"
OUT = []


def say(m=""):
    print(m, flush=True)
    OUT.append(m)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_spec_lists():
    """명세 파일에서 제외 pidx 목록을 읽는다 — 손으로 다시 적지 않는다."""
    t = SPEC.read_text(encoding="utf-8")
    out = {}
    for key, pat in (("S1", r"## S1 .*?\*\*제외 pidx = \[([0-9,\s]+)\]"),
                     ("S2", r"## S2 .*?\*\*제외 pidx = \[([0-9,\s]+)\]")):
        m = re.search(pat, t, re.S)
        if not m:
            raise SystemExit("명세에서 %s 목록을 못 읽었다" % key)
        out[key] = sorted(int(x) for x in m.group(1).split(",") if x.strip())
    return out


def one(tag, y, s, wl, note=""):
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    a = float(auc(y, s))
    nv = exact_null(n_pos, n_neg)
    n95 = float(np.percentile(nv, 95))
    p = float((nv >= a).mean())
    ra = float(auc(y, resid(s, wl)))
    say("%-28s n %2d (robust %2d / spurious %2d)" % (tag, len(y), n_pos, n_neg))
    say("    AUC **%.4f**  ·  정확 null 95%% 상단 %.4f  ·  정확 단측 p %.5f  %s"
        % (a, n95, p, "**넘음**" if a > n95 else "못 넘음"))
    say("    log(단어수) 잔차 AUC %.4f   (게이트 아님 — 주 분석이 병기한다)" % ra)
    if note:
        say("    %s" % note)
    say("")
    return dict(tag=tag, n=len(y), n_pos=n_pos, n_neg=n_neg, auc=a,
                null_p95=n95, p_exact=p, auc_resid_words=ra, note=note)


def main():
    say("#M5-REVAL 사전지정 민감도 S1 · S2")
    say("=" * 92)
    say("명세 %s" % SPEC.name)
    say("  sha256 %s  (커밋 df9dbb0 · 프로브 점수 보기 전)" % sha(SPEC))
    ex = read_spec_lists()
    say("  명세에서 읽은 제외 목록: S1 %s · S2 %s" % (ex["S1"], ex["S2"]))

    z = np.load(AUD / "direction_w.npz", allow_pickle=True)
    lay = int(z["layer"][0])
    w = np.asarray(z["w_descriptive"], float)
    b = float(z["b_descriptive"][0])
    say("")
    say("동결 프로브 sha256 %s · 층 %d · |w| %.4f · b %.4f"
        % (sha(AUD / "direction_w.npz"), lay, float(np.linalg.norm(w)), b))

    d = np.load(NPZ, allow_pickle=True)
    say("특징 %s" % NPZ.name)
    say("  sha256 %s · 행 %d" % (sha(NPZ), len(d["pidx"])))
    s_all = d["h%d" % lay] @ w + b
    y_all = d["y"].astype(bool)
    pid = np.array([int(p) for p in d["pidx"]])
    wl_all = np.log(np.maximum(1, np.asarray(d["words"], float)))
    say("")
    say("=" * 92)

    res = [one("전체 (주 분석과 같은 행)", y_all, s_all, wl_all)]
    for key in ("S1", "S2"):
        keep = ~np.isin(pid, ex[key])
        dropped = sorted(set(pid[~keep].tolist()))
        miss = sorted(set(ex[key]) - set(pid.tolist()))
        note = "제외 %s" % dropped
        if miss:
            note += " · **명세 목록 중 특징에 없던 pidx %s**" % miss
        if key == "S2":
            note += " · spurious 3 -> **주 분석 정지 규칙 영역**, 결론에 쓰지 않는다"
        res.append(one("%s (%s 제외)" % (key, "미완주 결정" if key == "S1" else "경계 0.25"),
                       y_all[keep], s_all[keep], wl_all[keep], note))

    say("=" * 92)
    say("읽는 법: 세 칸 모두 **같은 동결 가중치**로 AUC 만 다시 계산했다(재적합 없음).")
    say("spurious 가 줄면 정확 null 상단이 올라간다 — 그래서 AUC 가 올라도 통과가 아닐 수 있다.")
    say("**주 판정은 `validate_m5.py` 의 3단계 규칙으로만 한다.**")

    rep = RES / "m5_sensitivity_s1s2.txt"
    rep.write_text("\n".join(OUT) + "\n", encoding="utf-8")
    (RES / "m5_sensitivity_s1s2.json").write_text(
        json.dumps(dict(spec_sha256=sha(SPEC), npz=NPZ.name, npz_sha256=sha(NPZ),
                        layer=lay, exclude=ex, cells=res), ensure_ascii=False, indent=1),
        encoding="utf-8")
    print("\n저장 %s" % rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
