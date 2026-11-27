"""#M5-REVAL 보조 — 잔차 AUC·표지제외 AUC 에 **그 n 의 null 95% 상단과 p** 를 붙인다 (**탐색적**).

왜: 채점기는 잔차 AUC(base_acc 제거 0.632 · 길이 제거 0.669)와 표지 없는 35문제 AUC(0.669)를
**숫자만** 적고 null 을 붙이지 않았다. AUC 의 라벨 permutation null 은 (n_pos, n_neg) 만으로
정해지므로 추가 생성 없이 계산된다. 지휘 지시(2026-11-20)로 **탐색적**으로 보고한다.

주의 — 잔차 AUC 의 null 에 대하여:
  라벨을 섞는 null 은 **점수를 고정**한다. 잔차화는 점수 쪽 변환이므로 null 분포는 원점수와
  **같다**(같은 n_pos/n_neg). 즉 잔차 AUC 를 같은 밴드에 대고 읽는 것은 정당하다.
  다만 잔차화가 신호를 같이 깎을 수 있다는 반론은 여전히 유효하다(#H23 에 적어 둔 그 한계).

주 판정은 바꾸지 않는다. `validate_m5.py` 의 3단계 규칙이 유일한 판정이다.

실행: .venv/Scripts/python.exe analysis/m5_resid_nulls.py
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / "audit/probe_mechanism"
RES = ROOT / "experiments/results"
sys.path.insert(0, str(ROOT / "analysis"))
from validate_0981_audit import auc, exact_null, resid   # noqa: E402

NPZ = RES / "probe/Skywork-OR1-Math-7B_gen2048_m5.npz"
MK = AUD / "m5_markers.json"
OUT = []
NL = chr(10)


def say(m=""):
    print(m, flush=True)
    OUT.append(m)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def norm(t):
    return " ".join(str(t).split())


_CACHE = {}


def band(n_pos, n_neg, a):
    """정확 permutation null 95% 상단과 단측 p.

    **(n_pos, n_neg) 로 캐시한다** — 2026-11-20 에 캐시 없이 돌려 C(45,7)=45.4M 열거를
    세 줄에서 세 번 반복해 10분 넘게 걸렸다(끊고 고쳤다). null 은 점수와 무관하고
    (n_pos, n_neg) 만으로 정해지므로 한 번만 만들면 된다.
    """
    nc = math.comb(n_pos + n_neg, n_neg)
    key = (n_pos, n_neg)
    if key not in _CACHE:
        _CACHE[key] = exact_null(n_pos, n_neg)
    nv = _CACHE[key]
    return float(np.percentile(nv, 95)), float((nv >= a).mean()), nc


def main():
    z = np.load(AUD / "direction_w.npz", allow_pickle=True)
    lay = int(z["layer"][0])
    w = np.asarray(z["w_descriptive"], float)
    b = float(z["b_descriptive"][0])
    d = np.load(NPZ, allow_pickle=True)
    s = d["h%d" % lay] @ w + b
    y = d["y"].astype(bool)
    ba = np.asarray(d["base_acc"], float)
    wl = np.log(np.maximum(1, np.asarray(d["words"], float)))

    say("#M5-REVAL 잔차·표지제외 AUC 의 null (**탐색적**)")
    say("=" * 92)
    say("특징 %s" % NPZ.name)
    say("  sha256 %s" % sha(NPZ))
    say("동결 프로브 sha256 %s · 층 %d" % (sha(AUD / "direction_w.npz"), lay))
    say("")
    say("null 은 **라벨을 섞고 점수를 고정**하므로 (n_pos, n_neg) 만으로 정해진다")
    say("-> 잔차 AUC 도 원점수와 **같은 밴드**에 대고 읽는다. 전부 전수 열거다.")
    say("")

    res = {}
    say("## 전체 45행 (robust 38 / spurious 7) — 같은 밴드")
    rows = [("원점수 (주 결과)", s),
            ("base_acc 제거 잔차", resid(s, ba)),
            ("log(단어수) 제거 잔차", resid(s, wl))]
    for nm, sc in rows:
        a = float(auc(y, sc))
        n95, p, nc = band(int(y.sum()), int((~y).sum()), a)
        hit = "**넘음**" if a > n95 else "못 넘음"
        say("  %-22s AUC **%.4f** · null95 %.4f · 단측 p **%.5f** %s"
            % (nm, a, n95, p, hit))
        res[nm] = dict(auc=a, null_p95=n95, p_one_sided=p, n=int(len(y)),
                       n_pos=int(y.sum()), n_neg=int((~y).sum()), n_comb=nc, crosses=a > n95)
    say("  밴드 전수 조합 %d — 세 줄 모두 같은 null 을 쓴다"
        % res["원점수 (주 결과)"]["n_comb"])
    say("")

    #  ── 표지 없는 문제만 ────────────────────────────────────────────────
    say("## 표지 없는 문제만 (사전등록 표지 · m5_markers.json)")
    mk = json.loads(MK.read_text(encoding="utf-8"))
    say("  표지 파일 sha256 %s" % sha(MK))
    #  표지 파일에는 `problem` 필드가 **없다** — 채점기와 같게 **pidx 로 조인**한다
    #  (2026-11-20: 문제 텍스트로 조인해 45행 전부 매칭 실패했다).
    mrows = mk["rows"] if isinstance(mk, dict) and "rows" in mk else mk
    mark = {int(r["pidx"]): bool(r["marker"]) for r in mrows}
    pid = [int(p) for p in d["pidx"]]
    miss = sum(1 for p in pid if p not in mark)
    has = np.array([mark.get(p, False) for p in pid])
    say("  표지 매칭 실패 %d행 · 표지 보유 %d / %d" % (miss, int(has.sum()), len(has)))
    for nm, sel in (("표지 없는 문제만", ~has), ("표지 보유 문제만", has)):
        yy, ss = y[sel], s[sel]
        if yy.sum() == 0 or (~yy).sum() == 0:
            say("  %-22s n %d — 한 클래스뿐이라 **측정 불가**" % (nm, len(yy)))
            continue
        a = float(auc(yy, ss))
        n95, p, nc = band(int(yy.sum()), int((~yy).sum()), a)
        say("  %-22s n %2d (**n_pos %d / n_neg %d**) · AUC **%.4f** · null95 %.4f · 단측 p **%.5f** %s"
            % (nm, len(yy), int(yy.sum()), int((~yy).sum()), a, n95, p,
               "**넘음**" if a > n95 else "못 넘음"))
        say("      (전수 조합 %d)" % nc)
        res[nm] = dict(auc=a, null_p95=n95, p_one_sided=p, n=int(len(yy)),
                       n_pos=int(yy.sum()), n_neg=int((~yy).sum()), n_comb=nc, crosses=a > n95)
    say("")
    say("=" * 92)
    say("주 판정은 `validate_m5.py` 의 3단계 규칙으로만 한다 — 이 수치로 바꾸지 않는다.")
    say("spurious 가 줄면 null 상단이 올라간다(S1·S2 에서 본 그 구조).")

    rep = RES / "m5_resid_nulls.txt"
    rep.write_text(NL.join(OUT) + NL, encoding="utf-8")
    (RES / "m5_resid_nulls.json").write_text(
        json.dumps(dict(npz=NPZ.name, npz_sha256=sha(NPZ), markers_sha256=sha(MK),
                        layer=lay, cells=res), ensure_ascii=False, indent=1), encoding="utf-8")
    print(NL + "저장 %s" % rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
