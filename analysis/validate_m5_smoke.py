"""`validate_m5.py` 의 **새 코드 경로를 합성 데이터로** 검증한다. GPU 0 · $0 · 저장소 무오염.

왜 필요한가: 그 채점기의 판정 3단계·정지 규칙·표지 분석·제외 민감도는 **한 번도 실행된 적이
없다**. 실제 라벨이 18시경 도착해 그때 처음 돌리면 터져도 고칠 시간이 없다.

어떻게 오염을 막나: `validate_m5` 의 모듈 상수 `RES`·`AUD` 를 **스크래치 디렉터리로 바꿔치기**
한다. 실제 `experiments/results/probe/` 에 합성 npz 를 심지 않는다 — 심으면 나중에 진짜 채점기의
글롭(`*2048*` 중 'm5' 포함)이 그걸 집어 **조용히 가짜를 채점**한다. 그 사고를 만들지 않는다.

검증하는 것 (각 케이스마다 **기대 판정을 미리 적고** 그대로 나오는지 본다):
  1. spurious 3 -> **정지 규칙** 발동(rc=5) · 판정 문구 '판정불가'
  2. 강한 신호(AUC≈1.0) -> **(a) 크기 재현** · CI 가 0.981 포함
  3. 중간 신호 -> **(b) 신호 있음 · 크기 미재현** · 'CI 상단 < 0.981 -> 기각' 이 켜지는지
  4. 신호 없음(AUC≈0.5) -> **(c) 확인 불가** · '효과 부재 아님' 문구
  5. 표지 분석 (i)(ii)(iii) 와 제외 민감도가 수치로 나오는지

실행: .venv/Scripts/python.exe analysis/validate_m5_smoke.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / "audit/probe_mechanism"
sys.path.insert(0, str(AUD))

FAILS = []


def plant(tmp, n_rob, n_spur, sep, mark_frac=0.3, n_mid=5):
    """합성 입력을 스크래치에 심는다. `sep` 로 신호 세기를 조절한다(0=없음, 큼=완전분리)."""
    aud, res = tmp / "aud", tmp / "res"
    (res / "probe").mkdir(parents=True, exist_ok=True)
    (res / "vast/labelgen32k/SYNTH/out").mkdir(parents=True, exist_ok=True)
    aud.mkdir(parents=True, exist_ok=True)
    for f in ["direction_w.npz", "math5_reval_sel.json", "m5_markers.json"]:
        shutil.copy(AUD / f, aud / f)

    sel = json.loads((aud / "math5_reval_sel.json").read_text(encoding="utf-8"))
    mk = {int(r["pidx"]): bool(r["marker"]) for r in
          json.loads((aud / "m5_markers.json").read_text(encoding="utf-8"))["rows"]}
    dz = np.load(aud / "direction_w.npz", allow_pickle=True)
    lay = int(dz["layer"][0])
    w = np.asarray(dz["w_descriptive"], float)
    b = float(dz["b_descriptive"][0])
    wn = w / (w @ w)                      # x = t*wn 이면 w@x = t

    n = n_rob + n_spur + n_mid
    idx = list(range(n))
    rng = np.random.default_rng(0)
    labels = [True] * n_rob + [False] * n_spur + [None] * n_mid
    rows, X = [], np.zeros((n, w.size))
    for i in idx:
        lab = labels[i]
        #  robust 는 +sep/2, spurious 는 -sep/2 쪽으로. 중간대역은 0 근처.
        t = (sep / 2 if lab is True else (-sep / 2 if lab is False else 0.0))
        t += rng.normal(0, 1.0)
        X[i] = (t - b) * wn               # w@X[i] + b = t
        pidx = int(sel["pidx"][i])
        nw, nu = (0, 0) if lab is True else ((3, 1) if lab is False else (1, 0))
        rows.append(dict(
            problem=sel["problems"][i], gold=int(sel["gold"][i]), pidx=pidx,
            subject=sel["subject"][i], level="Level 5",
            base_acc=0.875 if lab is not False else 0.75,
            n_fin=8, n_hit=7, accepted=True,
            var_acc={"rename": 0.875, "typos": 0.75 if lab is False else 1.0,
                     "distract": 1.0},
            var_detail={"rename": {"n_fin": 8, "n_hit": 8, "n_unfin": 0, "n_wrong": 0},
                        "typos": {"n_fin": 8 - nu, "n_hit": 8 - nu - nw,
                                  "n_unfin": nu, "n_wrong": nw},
                        "distract": {"n_fin": 8, "n_hit": 8, "n_unfin": 0, "n_wrong": 0}},
            max_drop=0.0 if lab is True else (0.375 if lab is False else 0.125),
            label=lab, label_fin=lab, gen_cap=32768, gen_k=8,
            _marker=mk.get(pidx, False)))
    (res / "vast/labelgen32k/SYNTH/out/SYNTH_v2_labels.json").write_text(
        json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    np.savez(res / "probe/SYNTH_gen2048_m5.npz",
             **{("h%d" % lay): X.astype(np.float32)},
             problems=np.array([r["problem"] for r in rows], dtype=object),
             layers=np.array([lay]))
    return aud, res


def run_case(name, n_rob, n_spur, sep, expect_rc, expect_in):
    tmp = Path(tempfile.mkdtemp(prefix="m5smoke_"))
    try:
        aud, res = plant(tmp, n_rob, n_spur, sep)
        for m in [k for k in list(sys.modules) if k in ("validate_m5",)]:
            del sys.modules[m]
        import validate_m5 as V
        V.AUD, V.RES = aud, res
        V.NBOOT, V.NPERM = 2000, 20000
        rc = V.main()
        txt = (aud / "validate_m5.txt").read_text(encoding="utf-8")
        ok = (rc == expect_rc)
        miss = [s for s in expect_in if s not in txt]
        if not ok:
            FAILS.append("%s: rc %s (기대 %s)" % (name, rc, expect_rc))
        if miss:
            FAILS.append("%s: 문구 누락 %s" % (name, miss))
        print("  %-34s rc=%-2s %s%s" % (name, rc, "OK" if ok and not miss else "**FAIL**",
                                        (" 누락 %s" % miss) if miss else ""))
        return txt
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    print("validate_m5.py 합성 스모크 — 저장소에 아무것도 심지 않는다")
    print("=" * 96)
    print("\n[케이스] 기대 판정을 미리 적고 그대로 나오는지 본다")
    run_case("1. spurious 3 -> 정지 규칙", 30, 3, 8.0, 5,
             ["판정 불가 · 여기서 종료", "추가 문제 투입 금지"])
    t2 = run_case("2. 강한 신호 -> (a) 크기 재현", 34, 6, 60.0, 0,
                  ["**판정 = (a) 크기 재현"])
    #  sep 보정(2026-11-20): sep=3.0 은 AUC 0.990 · CI [0.957,1.000] 로 사실상 완전 분리라
    #  (a) 가 맞게 떴다 — 규칙이 아니라 **내 합성값이 중간이 아니었다**. AUC = Phi(sep/sqrt2)
    #  이므로 AUC ~0.82 를 노려 sep=1.3 으로 내린다(그러면 AUC<0.90 -> (b) 경로를 탄다).
    t3 = run_case("3. 중간 신호 -> (b)", 34, 6, 1.3, 0, ["**판정 = (b)"])
    t4 = run_case("4. 신호 없음 -> (c)", 34, 6, 0.0, 0,
                  ["**판정 = (c)", "효과 부재' 가 아니다"])
    print("\n[부수 블록이 실제로 수치를 냈는지]")
    for nm, t in [("강한신호", t2), ("중간", t3), ("무신호", t4)]:
        if t is None:
            continue
        for key, lab in [("(i)  프로브 AUC", "표지 (i)"), ("(ii) **표지 없는", "표지 (ii)"),
                         ("(iii) 점수 ~ 표지", "표지 (iii)"),
                         ("전부 robust", "제외 민감도"),
                         ("결정 변형 유형의 실패", "실패 분해")]:
            if key not in t:
                FAILS.append("%s: 블록 미출력 %s" % (nm, lab))
        print("  %-10s 표지 i/ii/iii · 제외민감도 · 실패분해 출력 %s"
              % (nm, "OK" if all(k in t for k in
                                 ["(i)  프로브 AUC", "(ii) **표지 없는", "(iii) 점수 ~ 표지",
                                  "전부 robust", "결정 변형 유형의 실패"]) else "**일부 누락**"))
    print("\n[케이스 3 의 '기존 크기 기각' 보고 여부]")
    if t3 and "기존 0.981 크기 기각" in t3:
        print("  OK — CI 상단이 0.981 미만일 때 기각 문구가 켜진다")
    else:
        FAILS.append("케이스3: '기존 0.981 크기 기각' 문구 없음")
        print("  **FAIL**")
    print("\n" + "=" * 96)
    if FAILS:
        print("실패 %d건:" % len(FAILS))
        for f in FAILS:
            print("  -", f)
        return 1
    print("**전부 통과** — 실제 라벨이 오면 그대로 1회 돌린다")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
