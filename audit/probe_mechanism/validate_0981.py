"""0.981 독립 검증 — **동결 프로브**를 새 라벨에 1회 적용한다. 로컬 · GPU 0 · $0.

요구사항 (지휘, 생성 전 고정):
  (5) 층·전처리·PCA·C·가중치를 **발견셋에서만** 고정하고 완전히 동결 -> `direction_w.npz`
      (`w_descriptive`·`b_descriptive`, 층 **14**, C **0.1**, 발견 30행 전체로 적합)
  (6) 새 문제의 **원본 2048토큰 hidden state** 로 점수를 내 독립 생성 라벨과 비교
  (7) AUC · 문제 단위 CI · 실패 항목 순위 · base_acc 와 길이 대조군
  (8) 검증 결과를 본 뒤 모델·토큰창·하이퍼파라미터를 **다시 고르지 않는다**

**이 스크립트는 점수를 한 번만 낸다.** 설정 인자가 없다 — 바꿀 것이 없게 만들었다.

실행: .venv/Scripts/python.exe audit/probe_mechanism/validate_0981.py
입력: direction_w.npz · 새 특징 npz(2048창·층14) · 새 라벨 json
출력: validate_0981.txt · .json
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AUD = Path(__file__).resolve().parent
RES = ROOT / "experiments/results"
sys.path.insert(0, str(ROOT / "analysis"))

DISC_AUC = 0.9808          # 발견셋 탐색 AUC (30행, robust 26 / spurious 4)
NPERM = 1000
NBOOT = 1000


def auc(y, s):
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, float)
    p, n = s[y], s[~y]
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    r = np.argsort(np.argsort(np.r_[p, n])) + 1
    return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


def resid(s, x):
    """x 로 선형 잔차화한 점수."""
    X = np.c_[np.ones(len(x)), np.asarray(x, float)]
    b, *_ = np.linalg.lstsq(X, np.asarray(s, float), rcond=None)
    return np.asarray(s, float) - X @ b


def main():
    L, J = [], {}

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("0.981 독립 검증 — 동결 프로브 1회 적용")
    say("=" * 96)

    z = np.load(AUD / "direction_w.npz", allow_pickle=True)
    w, b = np.asarray(z["w_descriptive"], float), float(z["b_descriptive"][0])
    lay, C = int(z["layer"][0]), float(z["C"][0])
    say("동결 프로브: 층 **%d** · C **%.3f** · |w| **%.4f** · b **%.4f** · 차원 %d"
        % (lay, C, np.linalg.norm(w), b, w.size))
    say("발견셋 탐색 AUC **%.4f** (30행 · robust 26 / spurious 4) — 이 값이 재현되는지가 질문이다"
        % DISC_AUC)
    say()

    #  ── 입력 찾기 ───────────────────────────────────────────────
    #  **순서에 의존하지 않게 고친다** (2026-11-20 잠재결함): `probe_gen.py` 의 출력은
    #  `{별칭}_gen2048{접미}.npz` 라서 접미를 "valid" 로 주면 "2048" **뒤**에 온다.
    #  옛 글롭 `*valid*2048*` 은 그 파일을 못 잡고 **조용히 "특징 없음"** 으로 읽었다.
    feat = sorted(q for q in glob.glob(str(RES / "probe" / "*2048*.npz"))
                  if "valid" in Path(q).name.lower())
    #  **후보가 둘 이상이면 멈춘다** (2026-11-20 추가 · 통계량은 바꾸지 않는다).
    #  왜: 아래에서 `feat[0]` 를 쓴다. MATH L5 재검증(#M5-REVAL)이 같은 규칙으로 이름 붙은
    #  두 번째 파일을 만들면 **정렬 순서에 따라 조용히 엉뚱한 셋을 채점한다** — 이 저장소에서
    #  글롭이 조용히 틀린 답을 낸 사고가 이미 세 번 있었다(라벨 경로 2회·특징 순서 1회).
    #  그래서 '하나뿐일 때만 돈다' 로 바꾼다. 선택 인자를 더하지 않으므로 요구사항 8 은 그대로다.
    if len(feat) > 1:
        print("[중단] 2048창 'valid' 특징 파일이 **%d개**다. 어느 셋을 채점할지 모호하다:" % len(feat))
        for q in feat:
            print("   " + q)
        print("  -> 채점할 셋 하나만 남기고 나머지는 옮겨라(지우지 말 것). "
              "MATH L5 재검증은 `validate_m5.py` 로 따로 채점한다.")
        raise SystemExit(4)
    #  **라벨은 두 경로에서 나온다** (2026-11-20 결함): RunPod 잡은
    #  `results/runpod/labelgen32k/<pod>/out/` 에 쓰고 Kaggle 커널은
    #  `results/h10b/<slug>/genlab/` 에 쓴다. 앞쪽만 보면 캐글 라벨 8건을
    #  조용히 0건으로 읽는다 — 읽는 위치 수정이고 통계량은 바뀌지 않는다.
    labs = sorted(
        glob.glob(str(RES / "runpod" / "labelgen32k" / "*" / "out" / "*_v2_labels.json"))
        #  **세 번째 경로** (2026-11-20): Vast 런처는 `results/vast/<job>/<iid>/out/` 에 쓴다.
        #  RunPod·Kaggle 둘만 넣어 뒀더니 새 라벨 21건을 조용히 0건으로 읽었다.
        + glob.glob(str(RES / "vast" / "labelgen32k" / "*" / "out" / "*_v2_labels.json"))
        + glob.glob(str(RES / "h10b" / "*" / "genlab" / "*_v2_labels.json")))
    sel = json.loads((AUD / "validation_sel70.json").read_text(encoding="utf-8"))
    valid_txt = {re.sub(r"\s+", " ", t).strip() for t in sel["problems"]}

    #  **벤치 실행은 제외하고, 문제 텍스트로 중복을 없앤다** (2026-11-20 결함).
    #  왜 필요한가: 3문제 벤치(`*valbench*`)가 va 와 pidx 0·1·3 을 공유하는데
    #  같은 설정(cap 32768 · k=8)에서 **독립 실행이 다른 라벨을 줬다** —
    #  pidx 1·3 이 벤치 max_drop 0.0(robust) vs va 0.125(중간대역 제외)로 갈렸다
    #  (k=8 의 1샘플 = 0.125 만큼 움직인 것이다). 그대로 두면 같은 문제가 두 번
    #  점수에 들어가고, 어느 쪽을 쓰느냐가 라벨 수를 바꾼다.
    #  **규칙은 라벨을 보기 전에 정한다**: 벤치는 시간 측정용이고 N=60 설계의
    #  일부가 아니므로 **계통 실행만 쓴다**. 같은 문제가 계통 실행 둘에 또 나오면
    #  (지금은 없다) 그 사실을 적고 **그 문제를 버린다** — 임의로 고르지 않는다.
    BENCH_MARK = "valbench"
    newlab, dropped_bench, conflicts = [], 0, []
    seen = {}
    for p in labs:
        src = Path(p).parent.parent.name
        if BENCH_MARK in src:
            dropped_bench += sum(
                1 for r in json.loads(Path(p).read_text(encoding="utf-8"))
                if re.sub(r"\s+", " ", r["problem"]).strip() in valid_txt)
            continue
        for r in json.loads(Path(p).read_text(encoding="utf-8")):
            key = re.sub(r"\s+", " ", r["problem"]).strip()
            if key not in valid_txt:
                continue
            if key in seen:
                conflicts.append((r.get("pidx"), seen[key], src))
                continue
            seen[key] = src
            newlab.append(dict(r, _src=src))
    say("## 입력 상태")
    say()
    say("  검증 문제 풀(선정) %d개 · 그중 라벨이 생긴 것 **%d개**" % (len(valid_txt), len(newlab)))
    say("  벤치 실행에서 제외한 행 %d개 (시간 측정용이고 N=60 설계 밖)" % dropped_bench)
    if conflicts:
        say("  !! 계통 실행 간 중복 %d건 — 버렸다: %s" % (len(conflicts), conflicts[:6]))
    say("  2048창 특징 파일: %s" % (feat if feat else "**없음**"))
    if newlab:
        ys = [r.get("label") for r in newlab]
        say("  라벨 분포: robust %d · spurious %d · 중간대역(None) %d"
            % (sum(1 for y in ys if y is True), sum(1 for y in ys if y is False),
               sum(1 for y in ys if y is None)))
    say()

    if not newlab or not feat:
        say("## 차단 — 아직 검증을 돌릴 수 없다")
        say()
        say("  남은 단계 (순서대로):")
        say("   1. **라벨 생성**: RunPod N=60 (재시도 루프 가동 중). 산출 `*_v2_labels.json`")
        say("   2. **greedy 재생성**: 지금 잡은 `do_traj=False` 라 풀이 텍스트를 저장하지 않는다")
        say("      (`jobs/labelgen32k.py:202` 에서 확인). 라벨된 문제만 greedy 1회 생성 —")
        say("      #GEN-PROBE 실측으로 102시퀀스 $2.19 이므로 60시퀀스 1모델이면 **약 $0.6**")
        say("   3. **로컬 forward**: 프롬프트+greedy 풀이 -> 층 %d · 풀이 앞 2048토큰 평균 (GPU 0원)" % lay)
        say("   4. **이 스크립트 1회 실행** — 설정 인자가 없다(요구사항 8)")
        say()
        say("  주의: 특징 추출은 발견셋과 **글자 하나까지 같아야** 한다 —")
        say("        4bit nf4 · chat template · `SOLVE_PROMPT` · 풀이 토큰 앞 2048 평균 · 층 %d." % lay)
        (AUD / "validate_0981.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n[기록] %s" % (AUD / "validate_0981.txt"))
        return 2

    #  ── 채점 (입력이 갖춰졌을 때만) ─────────────────────────────
    Z = np.load(feat[0], allow_pickle=True)
    X = np.asarray(Z["h%d" % lay], float)
    pid = [re.sub(r"\s+", " ", t).strip() for t in np.asarray(Z["problems"])]
    by = {re.sub(r"\s+", " ", r["problem"]).strip(): r for r in newlab}
    keep = [i for i, t in enumerate(pid) if t in by and by[t].get("label") is not None]
    X, rows = X[keep], [by[pid[i]] for i in keep]
    y = np.array([bool(r["label"]) for r in rows])
    s = X @ w + b
    a = auc(y, s)
    say("## 결과 (1회 실행)")
    say()
    say("  n **%d** (robust %d / spurious %d) · **AUC %.4f** (발견 %.4f · 차 %+.4f)"
        % (len(y), y.sum(), (~y).sum(), a, DISC_AUC, a - DISC_AUC))

    rng = np.random.default_rng(0)
    null = np.array([auc(rng.permutation(y), s) for _ in range(NPERM)])
    lo, hi = np.percentile(null, [2.5, 97.5])
    say("  셔플 null 95%% [%.3f, %.3f] -> %s" % (lo, hi, "**초과**" if a > hi else "null 안"))
    bs = []
    for _ in range(NBOOT):
        ix = rng.integers(0, len(y), len(y))
        if y[ix].all() or (~y[ix]).all():
            continue
        bs.append(auc(y[ix], s[ix]))
    blo, bhi = np.percentile(bs, [2.5, 97.5])
    say("  부트스트랩 95%% CI [%.3f, %.3f] (문제 재추출 %d회)" % (blo, bhi, len(bs)))

    ba = np.array([float(r.get("base_acc", np.nan)) for r in rows])
    wl = np.log([max(1, len(re.findall(r"[A-Za-z]+", r["problem"]))) for r in rows])
    say("  대조군: base_acc 단독 AUC **%.3f** · log(단어수) 단독 **%.3f**"
        % (auc(y, ba), auc(y, -wl)))
    say("  잔차 AUC: base_acc 제거 **%.3f** · 길이 제거 **%.3f**"
        % (auc(y, resid(s, ba)), auc(y, resid(s, wl))))
    say()
    say("  ### 실패 항목 순위 (점수 낮은 쪽이 spurious 예측)")
    o = np.argsort(s)
    say("  %-5s %-9s %-9s %-9s %s" % ("순위", "점수", "라벨", "base_acc", "max_drop"))
    for rk, i in enumerate(o, 1):
        mark = "  <= 오분류" if (y[i] and rk <= (~y).sum()) or ((not y[i]) and rk > (~y).sum()) else ""
        say("  %-5d %-9.3f %-9s %-9.3f %s%s"
            % (rk, s[i], "robust" if y[i] else "**spur**", ba[i], rows[i].get("max_drop"), mark))

    J.update(n=len(y), auc=float(a), disc_auc=DISC_AUC, null=[float(lo), float(hi)],
             boot=[float(blo), float(bhi)])
    (AUD / "validate_0981.json").write_text(json.dumps(J, ensure_ascii=False, indent=1), encoding="utf-8")
    (AUD / "validate_0981.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "validate_0981.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
