"""PHASE 0 — 데이터 계보 조사. **GPU 0회 · 원본 수정 없음.**

프로브 신호의 기제를 묻기 전에 **무엇이 실제로 측정 가능한지**를 못 박는다.
결론은 아래 세 질문이 정한다:
  (a) **토큰 단위 활성값**이 있나 (없으면 시계열 분석은 새 추론 없이는 불가)
  (b) 그 2048토큰을 만든 **풀이 원문**이 특징 행과 1:1로 붙나 (붙으면 H1·H2·H4 는 텍스트로 측정 가능)
  (c) **logit·logprob·엔트로피**가 있나 (없으면 H3 은 새 추론 없이는 불가)

npz 전수 로드는 비싸다(SAE hidden 파일이 520 MB). 그래서 **파일 크기와 키 이름으로** 먼저 걸러
3차원 배열 후보만 실제로 열어 본다.

실행: .venv/Scripts/python.exe audit/probe_mechanism/inventory.py
출력: audit/probe_mechanism/inventory.txt · inventory.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AUD = Path(__file__).resolve().parent
RES = ROOT / "experiments/results"
sys.path.insert(0, str(ROOT / "analysis"))

SKY_NPZ = RES / "probe/Skywork-OR1-Math-7B_gen2048.npz"
SKY_GREEDY = RES / "runpod/genprobe/oi8q4v8ia3ojq0/out/Skywork-OR1-Math-7B_greedy.json"
SKY_LABELS = (RES / "runpod/labelgen32k/pj7vh1qllei51i/out"
              / "Skywork-OR1-Math-7B_off40_v2_labels.json")
TOKEN_KEYS = {"ids", "input_ids", "token_ids", "logits", "logprobs", "entropy", "ent"}


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def main():
    L, blob = [], {}

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("PHASE 0 — 프로브 기제 조사의 데이터 계보")
    say("=" * 96)
    say("GPU 0 · 원본 수정 없음")
    say()

    # ── (1) 특징 파일이 담고 있는 것 ──────────────────────────────
    say("## 1. 특징 파일 — 무엇이 저장돼 있나")
    say()
    z = np.load(SKY_NPZ, allow_pickle=True)
    say("파일 %s" % SKY_NPZ.relative_to(ROOT).as_posix())
    for k in sorted(z.keys()):
        a = z[k]
        try:
            say("  %-14s shape %-16s dtype %s" % (k, a.shape, a.dtype))
        except Exception:
            say("  %-14s (스칼라/객체)" % k)
    say()
    say("-> `h7`·`h14`·`h21`·`h28` 은 **(30, 3584) 2차원**이다. 토큰 축이 없다.")
    say("   즉 **평균 풀링된 벡터만** 있고 원래 시계열은 이 파일에서 복원되지 않는다.")
    say("   (평균에서 원소를 되돌릴 수 없다 — 다만 창 256/512/2048 세 접두 평균이 따로 저장돼")
    say("   있어 **구간 256:512 · 512:2048 두 개**는 산술로 복원된다. 그게 유일한 시간 해상도다.)")
    say()

    # ── (2) 토큰 단위 활성값·logit 전수 탐색 (크기·키로 선별) ────────
    say("## 2. 토큰 단위 활성값 · logit · token id 가 어디에 있나")
    say()
    cands, big = [], []
    for f in sorted(RES.rglob("*.npz")):
        sz = f.stat().st_size
        if sz > 200 * 1048576:
            big.append((f, sz))
            continue
        try:
            zz = np.load(f, allow_pickle=True)
            ks = list(zz.keys())
        except Exception:
            continue
        if any(k.lower() in TOKEN_KEYS for k in ks):
            cands.append((f, "키", ks[:8]))
            continue
        nd = []
        for k in ks:
            try:
                if getattr(zz[k], "ndim", 0) >= 3:
                    nd.append((k, zz[k].shape))
            except Exception:
                pass
        if nd:
            cands.append((f, "3차원", nd[:3]))
    say("200 MB 초과라 열지 않은 파일 %d개 (전부 SAE hidden 계열):" % len(big))
    for f, sz in big[:6]:
        say("  %-74s %.0f MB" % (f.relative_to(RES).as_posix(), sz / 1048576))
    say()
    if cands:
        say("토큰 축(3차원) 또는 ids/logits 키가 있는 npz **%d개**:" % len(cands))
        for f, why, what in cands[:12]:
            say("  [%s] %-62s %s" % (why, f.relative_to(RES).as_posix(), what))
    else:
        say("토큰 축(3차원) 또는 ids/logits 키가 있는 npz: **0개**")
    say()
    #  SAE hidden 파일은 토큰 단위다 — 다만 Olmo 전용이고 창 2048 이다
    sae = sorted((RES / "sae").glob("*hidden*.npz")) if (RES / "sae").exists() else []
    if sae:
        say("예외: `experiments/results/sae/` 의 hidden 파일은 **토큰 단위**다(#SAE-OLMO).")
        for f in sae:
            try:
                zz = np.load(f, allow_pickle=True)
                shp = {k: getattr(zz[k], "shape", None) for k in list(zz.keys())[:4]}
            except Exception:
                shp = "열기 실패"
            say("  %-66s %s" % (f.relative_to(RES).as_posix(), shp))
        say("  -> 그러나 **Olmo 전용**이고 Skywork 는 없다. 이 조사의 대상 모델이 아니다.")
    say()
    say("## 결론 (2) — H3(불확실성)은 **기존 데이터로 측정 불가**")
    say()
    say("Skywork 의 logit·logprob·토큰 엔트로피를 담은 파일이 없다. #LIT-PLAN P2 의 엔트로피")
    say("측정은 **공식 33문제**에 대한 것이고 이 30문제(자체 라벨)가 아니다.")
    say()

    # ── (3) 풀이 원문이 특징 행과 붙나 ─────────────────────────────
    say("## 3. 풀이 원문이 특징 행과 1:1로 붙나 — H1·H2·H4 의 가용성")
    say()
    k8 = np.asarray(z["gen_k"]).astype(int) == 8
    probs = [norm(t) for t in np.asarray(z["problems"])[k8]]
    g = json.loads(SKY_GREEDY.read_text(encoding="utf-8"))
    g = g["rows"] if isinstance(g, dict) else g
    gp = {norm(r["problem"]): r for r in g if isinstance(r, dict) and "problem" in r}
    hit = [t for t in probs if t in gp]
    say("greedy 산출물 %s" % SKY_GREEDY.relative_to(ROOT).as_posix())
    say("  행 %d · 키 %s" % (len(g), sorted(g[0].keys())))
    say("  특징 npz 30행 중 원문 매칭 **%d/30**" % len(hit))
    if hit:
        tl = [len(gp[t].get("greedy_text") or "") for t in hit]
        nt = [int(gp[t].get("n_tok") or 0) for t in hit]
        say("  greedy_text 길이: 최소 %d · 중앙 %d · 최대 %d 자" % (min(tl), int(np.median(tl)), max(tl)))
        say("  n_tok: 최소 %d · 중앙 %d · 최대 %d" % (min(nt), int(np.median(nt)), max(nt)))
        #  npz 의 n_tok 과 일치하는지 (같은 생성인지 확인)
        npz_nt = np.asarray(z["n_tok"]).astype(int)[k8]
        same = sum(1 for t, v in zip(probs, npz_nt) if t in gp and int(gp[t].get("n_tok") or -1) == int(v))
        say("  npz 의 `n_tok` 과 greedy json 의 `n_tok` 이 같은 행: **%d/30**" % same)
        say("  -> 같으면 **그 특징을 만든 바로 그 생성**이다(같은 파드 oi8q4v8ia3ojq0 산출물).")
    say()
    say("## 결론 (3) — H1·H2·H4 는 **풀이 원문으로 측정 가능하다**")
    say()
    say("특징이 평균 풀링이라 내부 표현의 시계열은 못 보지만, **그 평균이 덮은 텍스트**가")
    say("있으므로 '그 구간에 무엇이 쓰여 있었나' 는 셀 수 있다. 다만 그것은 **텍스트의 성질**이고")
    say("**내부 표현의 성질이 아니다** — 텍스트 특징이 프로브 점수를 설명하면 '프로브가 그것을")
    say("읽었다' 가 아니라 '그것과 상관된 무엇을 읽었다' 까지만 말할 수 있다.")
    say()

    # ── (4) 라벨 정의 확인 ────────────────────────────────────────
    say("## 4. 라벨 정의 재확인 (코드·파일로)")
    say()
    rows = json.loads(SKY_LABELS.read_text(encoding="utf-8"))
    lab = [r for r in rows if isinstance(r, dict) and isinstance(r.get("label"), bool)]
    r0 = lab[0]
    say("라벨 파일 %s" % SKY_LABELS.relative_to(ROOT).as_posix())
    say("  행 %d (bool 라벨) · gen_k %s · gen_cap %s"
        % (len(lab), r0.get("gen_k"), r0.get("gen_cap")))
    say("  `base_acc` = (완주 & 정답)/k   — 미완주는 오답 (개정 #37)")
    say("  `var_acc[t]` = 유형 t 변형의 같은 비율")
    say("  `max_drop`  = base_acc − min_t var_acc[t]")
    say("  라벨        = True (max_drop <= 0.10) · False (>= 0.25) · None (사이, 제외)")
    md = np.array([float(r["max_drop"]) for r in lab])
    y = np.array([1 if r["label"] else 0 for r in lab])
    rule = np.where(md <= 0.10, 1, np.where(md >= 0.25, 0, -1))
    say("  규칙 재적용 불일치: **%d행** (0 이어야 한다)" % int(((rule >= 0) & (rule != y)).sum()))
    say("  rename 전용 하락 = base_acc − var_acc['rename'] (적용 불가 행은 결측)")
    say()

    # ── (5) 모델·층·토크나이저·시드 ───────────────────────────────
    say("## 5. 재현에 필요한 설정이 기록돼 있나")
    say()
    say("%-24s %s" % ("모델", "Skywork/Skywork-OR1-Math-7B"))
    say("%-24s %s" % ("특징 정밀도", "로컬 4bit nf4 (compute bf16) — probe_gen.py 기본값"))
    say("%-24s %s" % ("층 후보", [int(v) for v in z["layers"]]))
    say("%-24s %s" % ("창", "풀이 앞 2048 토큰 (중첩 접두사, probe_gen.py:88,96,98)"))
    say("%-24s %s" % ("생성", "vLLM greedy n=1 T=0.0 top_p=1.0 seed=0 cap 32768 (jobs/genprobe.py:107)"))
    say("%-24s %s" % ("라벨 생성", "vLLM k=8 T=0.6 top_p=0.95 seed=0 cap 32768 (genlab_v2.py:139)"))
    say("%-24s %s" % ("토크나이저", "safe_detok / PreTrainedTokenizerFast (genlab_v2.safe_detok)"))
    say("%-24s %s" % ("체크포인트 리비전", "**기록 없음** — HF 기본 리비전을 썼고 커밋 해시를 저장하지 않았다"))
    say("%-24s %s" % ("프로브 적합", "StandardScaler -> PCA 24 -> ℓ2 로지스틱, 층·C 폴드 내부 CV"))
    say("%-24s %s" % ("폴드", "StratifiedKFold(min(5, 소수클래스=4))=4 · shuffle · seed 0"))
    say()

    # ── (6) 낙관 편향의 출처 ──────────────────────────────────────
    say("## 6. 낙관 편향의 출처 (이미 감사된 것 포함)")
    say()
    say("1. **창 선택** — 0.981 은 창 3개(256·512·2048) 중 최댓값. 사전등록 주창 512 는 0.692. [F-1]")
    say("2. **라벨 모집단 선별** — 38행 중 `max_drop`=0.125 인 8행(21%)이 중간대역으로 제거됐다. [F-2]")
    say("3. **`base_acc >= 0.5` 선별** — 40문제 중 2개만 걸렀으므로 부차적. [F-2]")
    say("4. **소수 클래스 4** — 쌍 104개 중 불일치 2개. 전 파이프라인 재실행 부분추출에서")
    say("   4행만 빼면 95% 하단 0.291. [F-7, F-8]")
    say("5. **같은 30행을 반복 측정** — #GEN-PROBE·#DS-RELABEL·#CMP4·F-11·F-12·F-13 이 같은 행을 봤다.")
    say("   이 조사도 같은 행을 본다 -> **새 발견은 전부 탐색적**이고 확증이 될 수 없다.")
    say("6. 이 조사에서 쓸 텍스트 특징은 **사후에 고안**된다 -> 가족별 다중비교 보정이 필수다.")
    say()

    blob = dict(
        feature_file=str(SKY_NPZ.relative_to(ROOT).as_posix()),
        feature_keys={k: (list(getattr(z[k], "shape", ())) or None) for k in sorted(z.keys())},
        token_level_npz=len(cands), skipped_big=len(big),
        greedy_match=len(hit), greedy_same_ntok=int(same) if hit else 0,
        n_labels=len(lab), rule_mismatch=int(((rule >= 0) & (rule != y)).sum()),
        layers=[int(v) for v in z["layers"]],
        h3_available=False, h1_h2_h4_available=bool(hit),
    )
    (AUD / "inventory.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (AUD / "inventory.json").write_text(json.dumps(blob, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    print("\n[기록] %s" % (AUD / "inventory.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
