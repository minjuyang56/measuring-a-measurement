"""AAAI M1~M5 공통 데이터 로더 — **검증 게이트가 붙은** 표 조립 (GPU 0).

왜 따로 만드나: M1(soft label)·M2(신뢰도 가중)·M3(길이 제거) 가 전부 같은 표를 쓰는데,
그 표를 각 실험에서 다시 조립하면 **어느 실행의 라벨인지** 가 조용히 섞인다.
실제로 섞였다: 텍스트로만 붙이면 Skywork 의 max_drop 이 **0.25 격자(k=4)** 로 나왔다 —
#77 주분석이 쓴 k=8 라벨이 아니다. 그래서 (모델 → pod → 파일) 을 **명시**하고
붙인 뒤 **네 가지를 계측으로 확인**한다. 하나라도 어긋나면 예외로 멈춘다.

  G1  npz 행 전부가 라벨 JSON 에 텍스트로 매칭된다 (pidx 로 붙이지 않는다 —
      pidx 는 풀 크기 n 에 따라 달라져 같은 번호가 다른 문제다)
  G2  gen_k == 8  (Amendment 2: 주분석은 k=8 라벨만)
  G3  max_drop 격자가 0.125 의 배수 (k=8 의 해상도)
  G4  주라벨 규칙이 npz 의 y 를 재현한다: max_drop <= 0.10 → 1 · >= 0.25 → 0

시험지 A(주최측 33문제)는 특징 `*_org33.npz`(창 2048, 층 L//2) + 라벨
`h21_uncertainty.problems()`(train-main-v2.parquet 의 문제단위 다수결)로 조립하고
**학습셋과의 텍스트 겹침이 0 임을 매번 확인**한다.

사용(자체 검사): .venv/Scripts/python.exe analysis/aaai_data.py
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "experiments/results"
PROBE = RES / "probe"

MODELS = ["Skywork-OR1-Math-7B", "Olmo-3-7B-Think", "DeepSeek-R1-0528-Qwen3-8B"]

#  층 L//2 — sub2048·org33 과 같은 지점 (리포트의 0.872 / 0.610 / 0.573 이 쓴 층)
MID = {"Skywork-OR1-Math-7B": "h14",
       "Olmo-3-7B-Think": "h16",
       "DeepSeek-R1-0528-Qwen3-8B": "h18"}

#  학습 특징 npz (창 2048 · 풀이 도중 · 로컬 4bit) — #CMP4 가 재현 게이트로 쓴 그 파일
TRAIN_NPZ = {"Skywork-OR1-Math-7B": "Skywork-OR1-Math-7B_gen2048.npz",
             "Olmo-3-7B-Think": "Olmo-3-7B-Think_gen2048.npz",
             "DeepSeek-R1-0528-Qwen3-8B": "DeepSeek-R1-0528-Qwen3-8B_gen2048_supp.npz"}

#  k=8 라벨의 **출처를 못 박는다** (pod 이름 = 그 생성 실행). CLAUDE.md 기록과 대조해 고정:
#   Skywork off40 k=8 = pod pj7vh1qllei51i · DeepSeek off40 k=8(재라벨) = mbpc29h3v7um64
#   Olmo k=8 = ofclt769pgvn6u  (CLAUDE.md 에 "라벨 JSON 이 없다" 고 적혀 있었으나 이 pod 에 있다)
LABEL_SRC = {
    "Skywork-OR1-Math-7B": [("pj7vh1qllei51i", "Skywork-OR1-Math-7B_off40_v2_labels.json")],
    "Olmo-3-7B-Think": [("ofclt769pgvn6u", "Olmo-3-7B-Think_v3_labels.json")],
    "DeepSeek-R1-0528-Qwen3-8B": [
        ("mbpc29h3v7um64", "DeepSeek-R1-0528-Qwen3-8B_off40_v2_labels.json"),
        ("9svqsw8dzrtjsv", "DeepSeek-R1-0528-Qwen3-8B_off80_v2_labels.json")],
}

LO, HI = 0.10, 0.25          # 주라벨 임계 (train-main-v2 에서 역추정, #ORG-LABEL 로 82/82 재현)


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip()


class GateError(AssertionError):
    pass


def _label_index(model):
    """그 모델의 **지정된 실행**에서만 (문제텍스트 → 라벨행) 색인을 만든다."""
    idx = {}
    for pod, fname in LABEL_SRC[model]:
        hits = [p for p in RES.rglob(fname) if pod in p.parts]
        if not hits:
            raise GateError("라벨 파일 없음: %s / %s" % (pod, fname))
        rows = json.loads(hits[0].read_text(encoding="utf-8"))
        for r in rows:
            if not isinstance(r, dict) or "problem" not in r:
                continue
            idx.setdefault(norm(r["problem"]), dict(r, _src="%s/%s" % (pod, fname)))
    return idx


def load_train(model, layer=None):
    """자체 라벨 학습 표. 반환: dict(X, y, soft, w_words, pidx, text, meta)."""
    z = np.load(PROBE / TRAIN_NPZ[model], allow_pickle=True)
    layer = layer or MID[model]
    if layer not in z:
        raise GateError("%s 에 층 %s 없음 (있는 키 %s)" % (model, layer, sorted(z.keys())))
    txt = [norm(t) for t in z["problems"]]
    idx = _label_index(model)

    miss = [t for t in txt if t not in idx]
    if miss:                                                            # G1
        raise GateError("%s: 라벨 미매칭 %d/%d" % (model, len(miss), len(txt)))

    rows = [idx[t] for t in txt]
    ks = {r.get("gen_k") for r in rows}
    if ks != {8}:                                                        # G2
        raise GateError("%s: gen_k 가 {8} 이 아니다 → %s" % (model, sorted(ks)))

    md = np.array([float(r["max_drop"]) for r in rows])
    grid = np.abs(md / 0.125 - np.round(md / 0.125))
    if grid.max() > 1e-9:                                                # G3
        raise GateError("%s: max_drop 격자가 0.125 가 아니다 (최대 어긋남 %.3g)" % (model, grid.max()))

    y = np.asarray(z["y"]).astype(int)
    rule = np.where(md <= LO, 1, np.where(md >= HI, 0, -1))
    bad = int(np.sum((rule >= 0) & (rule != y)))
    if bad:                                                              # G4
        raise GateError("%s: 임계 규칙이 y 를 재현하지 않는다 — 불일치 %d행" % (model, bad))

    base = np.array([float(r["base_acc"]) for r in rows])
    #  soft target: '변형에서 정답을 유지한 비율' = base_acc − max_drop 을 [0,1] 로 자른다.
    #  (max_drop 이 음수면 변형이 원본보다 정확했다는 뜻이라 1.0 을 넘을 수 있다)
    soft = np.clip(base - md, 0.0, 1.0)
    return dict(
        model=model, layer=layer,
        X=np.asarray(z[layer], dtype=np.float64),
        y=y,
        max_drop=md, base_acc=base, soft=soft,
        words=np.asarray(z["words"], dtype=float),
        pidx=np.asarray(z["pidx"]),
        text=txt,
        n_fin=np.array([float(r.get("n_fin") or 0) for r in rows]),
        n_hit=np.array([float(r.get("n_hit") or 0) for r in rows]),
        var_acc=[r.get("var_acc") for r in rows],
        src=sorted({r["_src"] for r in rows}),
    )


def official_labels():
    """주최측 문제단위 다수결 라벨 33 — train-main-v2.parquet 에서."""
    sys.path.insert(0, str(ROOT / "experiments"))
    from h21_uncertainty import problems
    return {norm(r["problem"]): int(r["y"]) for r in problems()}


def load_testA(model):
    """시험지 A = 주최측 라벨 33문제 (창 2048 특징 `*_org33.npz`)."""
    z = np.load(PROBE / ("%s_org33.npz" % model), allow_pickle=True)
    txt = [norm(t) for t in z["problems"]]
    lab = official_labels()
    miss = [t for t in txt if t not in lab]
    if miss:
        raise GateError("%s: 공식 라벨 미매칭 %d/%d" % (model, len(miss), len(txt)))
    return dict(
        model=model,
        X=np.asarray(z["X"], dtype=np.float64),
        y=np.array([lab[t] for t in txt], dtype=int),
        words=np.array([len(t.split()) for t in txt], dtype=float),
        pidx=np.asarray(z["pidx"]),
        text=txt,
        layer=str(z["layer"]) if "layer" in z else MID[model],
    )


def check_no_leak(tr, te):
    n = len(set(tr["text"]) & set(te["text"]))
    if n:
        raise GateError("%s: 학습 ∩ 시험지A = %d건 (누출)" % (tr["model"], n))
    return 0


def main():
    print("aaai_data 자체 검사 — 게이트 G1~G4 + 누출")
    print("=" * 78)
    for m in MODELS:
        tr = load_train(m)
        te = load_testA(m)
        check_no_leak(tr, te)
        md = tr["max_drop"]
        print("%-28s 학습 n=%-3d robust %d/spur %d · 출처 %s"
              % (m, len(tr["y"]), int(tr["y"].sum()), int((1 - tr["y"]).sum()), tr["src"]))
        print("%28s  max_drop 값 %d종 %s" % ("", len(set(md)), sorted(set(md))))
        print("%28s  soft 범위 [%.3f, %.3f] · 서로 다른 값 %d개"
              % ("", tr["soft"].min(), tr["soft"].max(), len(set(tr["soft"]))))
        print("%28s  words 중앙 %.0f · 층 %s · X %s"
              % ("", np.median(tr["words"]), tr["layer"], tr["X"].shape))
        print("%28s  시험지A n=%d robust %d/spur %d · X %s · 누출 0건"
              % ("", len(te["y"]), int(te["y"].sum()), int((1 - te["y"]).sum()), te["X"].shape))
    print()
    print("게이트 전부 통과 (G1 매칭 · G2 gen_k=8 · G3 격자 0.125 · G4 임계규칙 == y · 누출 0)")


if __name__ == "__main__":
    main()
