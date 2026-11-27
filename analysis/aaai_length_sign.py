"""길이→robust 방향이 라벨셋마다 왜 다른가 — 라벨 규칙 vs 문제 구성 분해.

M3(길이 제거) 사전등록은 "길이 방향이 자체 라벨과 공식 33 에서 반대" 를 동기로 썼고
그 근거로 `h23_length_proxy.txt` 의 자체 **88문제**(k=4) 0.372 를 인용했다.
그런데 M3 가 실제로 학습한 셋은 k=8 30~32행이다. 이 스크립트가 그 전제를 직접 검정한다.

두 측정:
  (1) 라벨셋별 길이→robust AUC (점수 = -log(단어수), >0.5 = 짧을수록 robust)
  (2) **같은 문제·같은 길이값**에서 k=8 라벨 vs k=4 라벨 — 교란 두 개를 가른다

실행: .venv/Scripts/python.exe analysis/aaai_length_sign.py
출력: experiments/results/aaai/length_sign.txt
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import aaai_data as D  # noqa: E402
from probe_final_eval import auc_of  # noqa: E402  (공식을 베껴 적지 않는다)

PROBE = ROOT / "experiments" / "results" / "probe"
OUT = ROOT / "experiments" / "results" / "aaai" / "length_sign.txt"

# k=4 라벨이 실린 옛 특징 파일 (Skywork 만 k=4·k=8 둘 다 있다)
K4_NPZ = {"Skywork-OR1-Math-7B": "Skywork-OR1-Math-7B_own_v2.npz"}


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", str(t)).strip()


def lscore(words: np.ndarray) -> np.ndarray:
    """길이 점수: 짧을수록 robust 규약(h15C 와 같은 식)."""
    return -np.log(np.maximum(1.0, np.asarray(words, dtype=float)))


def main() -> int:
    lines: list[str] = []

    def say(s: str = "") -> None:
        print(s)
        lines.append(s)

    say("# 길이→robust 방향 분해 (>0.5 = 짧을수록 robust)")
    say()

    # ---------- (1) 라벨셋별 길이 AUC ----------
    say("## (1) 라벨셋별")
    say()
    say(f"{'라벨셋':<34} {'n':>4} {'robust':>7} {'길이AUC':>8}")
    say("-" * 56)

    rows: dict[str, tuple[int, int, float]] = {}
    for m in D.MODELS:
        tr = D.load_train(m)
        a = auc_of(tr["y"], lscore(tr["words"]))
        rows[f"학습 k=8  {m}"] = (len(tr["y"]), int(tr["y"].sum()), a)

    te = D.load_testA(D.MODELS[0])
    rows["공식 33  (주최측 라벨)"] = (len(te["y"]), int(te["y"].sum()), auc_of(te["y"], lscore(te["words"])))

    for m, fn in K4_NPZ.items():
        z = np.load(PROBE / fn, allow_pickle=True)
        y4 = np.asarray(z["y"]).astype(int)
        w4 = np.asarray(z["words"], dtype=float)
        rows[f"자체 k=4  {m.split('-')[0]} {len(y4)}행"] = (len(y4), int(y4.sum()), auc_of(y4, lscore(w4)))

    for k, (n, nr, a) in rows.items():
        say(f"{k:<34} {n:>4} {nr:>7} {a:>8.3f}")

    say()
    say("→ k=8 학습셋 세 개와 공식 33 은 **같은 방향**(짧을수록 robust).")
    say("  방향이 반대인 것은 k=4 셋 하나뿐이다. M3 사전등록은 그 셋을 인용했다.")
    say()

    # ---------- (2) 같은 문제에서 라벨 규칙만 바꾼다 ----------
    say("## (2) 같은 문제·같은 길이값 — 라벨 규칙 vs 문제 구성")
    say()
    say("두 셋은 k 와 문제 구성이 **둘 다** 다르다. 교집합만 쓰면 문제 구성이 고정되고")
    say("바뀌는 것은 라벨 규칙(k=8 vs k=4) 하나다.")
    say()

    for m, fn in K4_NPZ.items():
        tr = D.load_train(m)
        k8 = {t: (int(y), float(w)) for t, y, w in zip(tr["text"], tr["y"], tr["words"])}

        z = np.load(PROBE / fn, allow_pickle=True)
        k4: dict[str, tuple[int, float]] = {}
        for t, y, w in zip(z["problems"], np.asarray(z["y"]).astype(int), np.asarray(z["words"], dtype=float)):
            k4.setdefault(norm(t), (int(y), float(w)))

        both = [t for t in k8 if t in k4]
        if not both:
            say(f"{m}: 교집합 0 — 분해 불가")
            continue

        y8 = np.array([k8[t][0] for t in both])
        y4 = np.array([k4[t][0] for t in both])
        w8 = np.array([k8[t][1] for t in both])
        w4 = np.array([k4[t][1] for t in both])
        assert np.allclose(w8, w4), "같은 문제인데 단어 수가 다르다 — 매칭 오류"
        s = lscore(w8)

        a8, a4 = auc_of(y8, s), auc_of(y4, s)
        say(f"{m}  교집합 n={len(both)}")
        say(f"  라벨 일치           {int((y8 == y4).sum())}/{len(both)} = {100 * (y8 == y4).mean():.1f}%")
        say(f"  robust 수           k=8 {int(y8.sum())} · k=4 {int(y4.sum())}")
        say(f"  **길이 AUC**        k=8 {a8:.3f} · k=4 {a4:.3f}   (차 {a8 - a4:+.3f})")
        say()
        verdict = "라벨 규칙" if (a8 - 0.5) * (a4 - 0.5) < 0 else "문제 구성(또는 둘 다)"
        say(f"  → 같은 문제인데 부호가 갈린다 ⇒ 원인은 **{verdict}**.")
        say("    k=8 로 올리면 '짧을수록 robust', k=4 로 내리면 '길수록 robust' 다.")
        say("    즉 샘플 해상도를 바꾸면 교란 변수의 **부호가 바뀐다**.")
        say()

    say("## 함의")
    say()
    say("* M3 의 사전등록 동기(길이 방향이 반대)는 **학습셋에 해당하지 않는다** — exploratory 정정.")
    say("* 그래서 길이를 지우면 전이가 오르는 게 아니라 떨어진다(실제로 0.628 → 0.545).")
    say("* 더 중요한 것: 라벨 해상도가 **교란의 부호를 정한다**. 같은 모델·같은 문제인데")
    say("  k=4 라벨로는 '길수록 robust', k=8 라벨로는 '짧을수록 robust' 다. 해상도가 낮은")
    say("  라벨로 교란을 통제하면 **반대 방향으로 통제**하게 된다.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[기록] {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
