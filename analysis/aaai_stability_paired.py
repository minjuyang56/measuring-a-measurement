"""지표 4 의 짝 비교 — 같은 seed·같은 재라벨에서 (방법 − B0) 차이. [탐색]

`aaai_stability.py` 는 k2 마다 같은 seed 로 라벨을 다시 만들므로 변종들이 **같은 라벨**을
본다. 그러면 평균±표준편차를 맞대는 것보다 **행별 짝 차이**가 훨씬 센 검정이 된다
(seed 간 라벨 변동이 공통항으로 빠진다).

사전등록 판정은 바꾸지 않는다 — COMMON.md 의 통과 기준은 시험지 A 모델평균 AUC 가
B0+0.05 이상이고 자기 null 상단을 넘는 것이고, 그건 이미 네 방법 전부 미달이다.
이 스크립트는 "그래도 부호가 일관되나" 와 "k2 가 낮을수록 M1 이 유리해지나" 만 본다.

실행: .venv/Scripts/python.exe analysis/aaai_stability_paired.py
출력: experiments/results/aaai_stability_paired.txt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import aaai_data as D          # noqa: E402

J = ROOT / "experiments/results/aaai/stability.json"
OUT = ROOT / "experiments/results/aaai_stability_paired.txt"
KS = [2, 4, 6, 8]
VS = ["m1", "m2", "m3", "m5"]


def main():
    d = json.loads(J.read_text(encoding="utf-8"))["auc"]
    L = []

    def say(s=""):
        print(s, flush=True)
        L.append(s)

    say("지표 4 짝 비교 — 같은 seed·같은 재라벨에서 (방법 − B0)   [탐색]")
    say("3모델 × seed 를 모두 묶어 짝 차이의 평균 · 표준오차 · 부호 일치 비율")
    say("=" * 96)
    say()
    say("%-5s %-6s %10s %10s %10s %8s" % ("k2", "방법", "평균차", "표준오차", "평균차/SE", "차>0 비율"))
    say("-" * 62)
    rows = {}
    for kk in KS:
        for v in VS:
            diffs = []
            for m in D.MODELS:
                kb, kv = "b0|%s|%d" % (m, kk), "%s|%s|%d" % (v, m, kk)
                if kb not in d or kv not in d:
                    continue
                a, b = d[kb]["aucs"], d[kv]["aucs"]
                n = min(len(a), len(b))
                diffs += [b[i] - a[i] for i in range(n)]
            if not diffs:
                continue
            x = np.array(diffs)
            se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
            rows[(kk, v)] = (float(x.mean()), float(se), float((x > 0).mean()), len(x))
            say("%-5d %-6s %+10.4f %10.4f %10.2f %7.0f%%  (n=%d)"
                % (kk, v.upper(), x.mean(), se, x.mean() / se if se else float("nan"),
                   100 * (x > 0).mean(), len(x)))
        say()

    say("## 읽는 법과 한계")
    say()
    say("* '평균차/표준오차' 가 ±2 를 넘으면 그 부호는 seed 변동으로 설명되지 않는다.")
    say("  다만 **같은 33문제 시험지**를 반복해서 보므로 seed 들이 독립이 아니다 —")
    say("  표준오차는 과소추정이고, 이 칸은 유의성 주장이 아니라 **부호 일관성**으로 읽는다.")
    say("* 사전등록 통과 기준(B0+0.05 그리고 자기 null 상단 초과)은 네 방법 전부 미달이다.")
    say("  여기서 ±0.01 수준의 차이가 보여도 그 판정은 바뀌지 않는다.")
    say("* k2=8 은 라벨이 결정적이라 seed 가 1개다 → 짝이 3개(모델 수)뿐이고 표준오차가 없다.")
    say()

    #  k2 에 따른 추세: M1·M2 가 낮은 해상도에서 더 유리해지나
    say("## 해상도에 따른 추세 — 낮은 k2 에서 더 유리해지나")
    say()
    say("%-6s %s" % ("방법", "".join("%14s" % ("k2=%d" % k) for k in KS)))
    say("-" * 62)
    for v in VS:
        cells = []
        for kk in KS:
            r = rows.get((kk, v))
            cells.append("%+.4f" % r[0] if r else "—")
        say("%-6s %s" % (v.upper(), "".join("%14s" % c for c in cells)))
    say()
    say("M1(부드러운 라벨)·M2(신뢰도 가중)는 라벨 잡음을 겨냥한 방법이므로 **k2 가 낮을수록**")
    say("B0 대비 이득이 커져야 한다. 그 추세가 있으면 '방향은 맞지만 크기가 작다' 이고,")
    say("없으면 '겨냥한 잡음을 실제로 못 잡는다' 다.")

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
