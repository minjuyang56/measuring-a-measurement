"""Skywork AUC 0.981 재현 + 감사 계산. **원본 파일을 고치지 않는다** (읽기만).

원본 경로:
  특징  experiments/results/probe/Skywork-OR1-Math-7B_gen2048.npz   (h7·h14·h21·h28)
  평가  analysis/probe_gen_eval.py  ->  analysis/probe_final_eval.py (make_plan·nested_scores)
  보고  experiments/results/probe_gen_report_w2048.txt  (AUC 0.981 · null [0.16, 0.80])

이 스크립트가 하는 것 (GPU 없음, 모델 추론 없음):
  1  원래 파이프라인을 **그 함수들을 import 해서** 다시 돌려 0.981 을 재현한다
  2  폴드 밖(OOF) 점수·라벨·폴드번호·메타데이터를 CSV 로 덜어낸다
  3  **풀링 AUC vs 폴드내 AUC** — 폴드마다 다른 (층, C) 로 적합한 decision_function 을
     그대로 모아 하나의 AUC 를 내므로 폴드 간 스케일이 섞인다. 음성이 폴드당 1개뿐이라
     이 섞임이 점수를 올릴 수도 내릴 수도 있다. 분리해서 잰다.
  4  일치/불일치/동점 쌍 수 (AUC 를 분해한다)
  5  대리 예측자 비교 (같은 라벨·같은 행)
  6  독립 라벨 검정: OOF 점수를 **고정**하고 다른 라벨 정의·다른 생성 실행의 라벨로 재채점

실행: .venv/Scripts/python.exe audit/skywork_auc/skywork_auc_repro.py [--perms 1000] [--jobs 10]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
AUD = Path(__file__).resolve().parent

NPZ = ROOT / "experiments/results/probe/Skywork-OR1-Math-7B_gen2048.npz"
RECORDED = 0.981                      # probe_gen_report_w2048.txt 에 적힌 값

import aaai_data as D                                        # noqa: E402
from probe_final_eval import (CS, NPC, auc_of, bacc_of,      # noqa: E402
                              make_plan, nested_scores, null_band, resid)

MODEL = "Skywork-OR1-Math-7B"


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def pair_counts(y, s):
    """양·음 쌍을 일치/불일치/동점으로 센다. AUC = (일치 + 0.5*동점)/전체."""
    pos = np.where(np.asarray(y) == 1)[0]
    neg = np.where(np.asarray(y) == 0)[0]
    c = d = t = 0
    worst = []
    for i in pos:
        for j in neg:
            if s[i] > s[j]:
                c += 1
            elif s[i] < s[j]:
                d += 1
                worst.append((int(i), int(j), float(s[i]), float(s[j])))
            else:
                t += 1
    return c, d, t, len(pos) * len(neg), worst


def k4_labels():
    """같은 문제의 **k=4** 라벨 (옛 Skywork 실행). 설정이 다르므로 '순수 재샘플' 이 아니다."""
    p = ROOT / "experiments/results/probe/Skywork-OR1-Math-7B_own_v2.npz"
    if not p.exists():
        return {}
    z = np.load(p, allow_pickle=True)
    out = {}
    for t, y in zip(z["problems"], np.asarray(z["y"]).astype(int)):
        out.setdefault(norm(t), int(y))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perms", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()

    L = []

    def say(s=""):
        print(s, flush=True)
        L.append(s)

    say("Skywork AUC 0.981 — 재현과 분해 (원본 수정 없음)")
    say("=" * 96)

    z = np.load(NPZ, allow_pickle=True)
    layers = [int(x) for x in z["layers"]]
    y = np.asarray(z["y"]).astype(int)
    gk = np.asarray(z["gen_k"]).astype(int)
    k8 = gk == 8
    feats = {l: z["h%d" % l][k8] for l in layers}
    y = y[k8]
    words = np.asarray(z["words"], dtype=float)[k8]
    meta = {k: np.asarray(z[k])[k8] for k in
            ("base_acc", "correct", "finished", "n_tok", "n_sol_used", "pidx",
             "y_fin", "y_major", "gen_cap")}
    probs = [norm(t) for t in np.asarray(z["problems"])[k8]]

    say()
    say("## Phase 1 — 설정과 재현")
    say()
    say("특징 파일   %s" % NPZ.relative_to(ROOT).as_posix())
    say("층 후보     %s  (hidden_states 인덱스; L//4·L//2·3L//4·L)" % layers)
    say("행          n=%d · robust %d / spurious %d" % (len(y), int(y.sum()), int((1 - y).sum())))
    say("gen_k       %s · gen_cap %s" % (sorted(set(gk.tolist())), sorted(set(meta["gen_cap"].tolist()))))
    say("특징 차원   %d  (h%d 등 4개 층, 전부 (%d, %d))"
        % (feats[layers[0]].shape[1], layers[0], *feats[layers[0]].shape))
    say("X 에 들어간 것: **hidden state 뿐** (probe_gen_eval.py:82 `feats = {l: z[f\"h{l}\"][k8] ...}`)")
    say("  -> base_acc·correct·finished·n_tok·words 는 특징이 아니다 (메타로만 저장)")

    plan = make_plan(feats, y, layers, 5, 0)
    if plan is None:
        say("!! 폴드를 만들 수 없다"); return 1
    nfold = len(plan["outer"])
    s, picks = nested_scores(y, layers, plan)
    auc = auc_of(y, s)
    bacc = bacc_of(y, s)

    say()
    say("폴드        StratifiedKFold(min(5, 소수클래스=%d)) = **%d 폴드** · shuffle · seed 0"
        % (int(min(np.bincount(y))), nfold))
    say("내부 CV     StratifiedKFold(min(4, max(2, 폴드내 소수클래스))) · seed 0")
    say("전처리      StandardScaler -> PCA %d, **폴드 학습분으로만 적합** (probe_final_eval.py:71-76)" % NPC)
    say("분류기      LogisticRegression(class_weight='balanced', max_iter=5000), C in %s" % (CS,))
    say("고른 (층,C) %s" % picks)
    say()
    say("재현 결과   AUC **%.4f**  (기록 %.3f)  -> %s"
        % (auc, RECORDED, "일치" if abs(auc - RECORDED) < 5e-4 else "**불일치**"))
    say("            balanced accuracy %.4f" % bacc)
    say("OOF 여부    점수는 전부 폴드 밖이다 — nested_scores 가 fold 별로 `m.fit(Ztr)` 뒤")
    say("            `score[te] = m.decision_function(Zte)` 만 채운다 (probe_final_eval.py:105-114)")
    if abs(auc - RECORDED) >= 5e-4:
        say()
        say("!! 재현 실패 — 이후 분석을 멈추고 보고한다")
        (AUD / "skywork_auc_repro.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        return 1

    # ── 폴드 번호 ────────────────────────────────────────────────────
    fold = np.full(len(y), -1)
    for fi, (tr, te) in enumerate(plan["outer"]):
        fold[te] = fi

    # ── Phase 6: 쌍 분해 ────────────────────────────────────────────
    c, d, t, tot, worst = pair_counts(y, s)
    say()
    say("## Phase 6 — AUC 분해")
    say()
    say("양성 %d × 음성 %d = **쌍 %d개**" % (int(y.sum()), int((1 - y).sum()), tot))
    say("일치 %d · 불일치 **%d** · 동점 %d  ->  AUC = (%d + 0.5*%d)/%d = %.4f"
        % (c, d, t, c, t, tot, (c + 0.5 * t) / tot))
    say()
    say("즉 **0.981 은 불일치 쌍 %d개**를 뜻한다. 음성이 %d개뿐이므로 음성 한 개가 자리를"
        % (d, int((1 - y).sum())))
    say("바꾸면 AUC 가 최대 %.3f 움직인다 (= 양성 수 / 전체 쌍)."
        % (int(y.sum()) / tot))
    if worst:
        say()
        say("불일치 쌍 (양성 점수 < 음성 점수):")
        for i, j, si, sj in worst:
            say("  양성 행 %2d (점수 %+.3f, 폴드 %d) < 음성 행 %2d (점수 %+.3f, 폴드 %d)"
                % (i, si, fold[i], j, sj, fold[j]))

    # ── Phase 3b: 풀링 vs 폴드내 ────────────────────────────────────
    say()
    say("## Phase 3b — 풀링 AUC 가 폴드 간 스케일 섞임에 기대고 있나")
    say()
    say("폴드마다 **다른 층·다른 C·다른 PCA 기저**로 적합한 decision_function 을 그대로 모아")
    say("하나의 AUC 를 낸다. 음성이 폴드당 ~1개라 이 섞임이 점수를 좌우할 수 있다.")
    say()
    say("%-6s %5s %5s %12s %12s %10s" % ("폴드", "양성", "음성", "점수 중앙", "점수 범위", "폴드내 AUC"))
    say("-" * 60)
    inside = []
    for fi in range(nfold):
        m = fold == fi
        ys, ss = y[m], s[m]
        a_in = auc_of(ys, ss) if len(set(ys.tolist())) > 1 else float("nan")
        inside.append((a_in, int((1 - ys).sum()) * int(ys.sum())))
        say("%-6d %5d %5d %12.3f %12s %10s"
            % (fi, int(ys.sum()), int((1 - ys).sum()), float(np.median(ss)),
               "[%+.2f, %+.2f]" % (ss.min(), ss.max()),
               ("%.3f" % a_in) if not np.isnan(a_in) else "—"))
    wsum = sum(a * w for a, w in inside if not np.isnan(a))
    wn = sum(w for a, w in inside if not np.isnan(a))
    say()
    say("폴드내 쌍 가중 평균 AUC = **%.4f**  (쌍 %d개) vs 풀링 **%.4f** (쌍 %d개)"
        % (wsum / wn if wn else float("nan"), wn, auc, tot))
    #  폴드별 z 표준화 후 풀링 — 스케일 섞임을 제거한 판
    sz = s.astype(float).copy()
    for fi in range(nfold):
        m = fold == fi
        mu, sd = s[m].mean(), s[m].std()
        sz[m] = (s[m] - mu) / (sd if sd > 1e-12 else 1.0)
    say("폴드별 z 표준화 후 풀링 AUC = **%.4f**" % auc_of(y, sz))
    say("폴드별 순위(0~1) 변환 후 풀링 AUC = **%.4f**"
        % auc_of(y, np.concatenate([
            (np.argsort(np.argsort(s[fold == fi])) / max(1, (fold == fi).sum() - 1))
            for fi in range(nfold)]) if False else
            np.array([float(np.mean(s[fold == fold[i]] < s[i])) for i in range(len(s))])))

    # ── Phase 4: 대리 예측자 ────────────────────────────────────────
    say()
    say("## Phase 4 — 대리 예측자 (같은 행·같은 라벨, 학습 없음)")
    say()
    lw = np.log(np.maximum(1, words))
    cands = {
        "문제 길이 -log(단어수)": -lw,
        "문제 단어수": words.astype(float),
        "생성 토큰수 n_tok": meta["n_tok"].astype(float),
        "-생성 토큰수": -meta["n_tok"].astype(float),
        "base_acc (k=8)": meta["base_acc"].astype(float),
        "greedy 정답여부 correct": meta["correct"].astype(float),
        "greedy 완주 finished": meta["finished"].astype(float),
        "쓴 풀이토큰 n_sol_used": meta["n_sol_used"].astype(float),
    }
    say("%-26s %8s %10s" % ("예측자", "AUC", "서로다른값"))
    say("-" * 48)
    ctrl = {}
    for k, v in cands.items():
        aa = auc_of(y, v)
        ctrl[k] = float(aa)
        say("%-26s %8.3f %10d" % (k, aa, len(set(np.round(v, 6).tolist()))))
    say("%-26s %8.3f %10d" % ("**프로브 OOF 점수**", auc, len(set(np.round(s, 6).tolist()))))
    say()
    say("프로브 점수의 길이 잔차 AUC = %.3f · n_tok 잔차 AUC = %.3f"
        % (auc_of(y, resid(s, lw)), auc_of(y, resid(s, meta["n_tok"].astype(float)))))
    say("rho(프로브, log단어수) = %+.3f · rho(프로브, n_tok) = %+.3f"
        % (np.corrcoef(s, lw)[0, 1], np.corrcoef(s, meta["n_tok"].astype(float))[0, 1]))

    # ── Phase 4b: base_acc >= 0.5 선별이 만든 라벨 모집단 ───────────
    say()
    say("## Phase 4b — base_acc >= 0.5 선별이 라벨 모집단을 좁혔나")
    say()
    say("base_acc 분포: %s" % dict(zip(*[x.tolist() for x in np.unique(
        np.round(meta["base_acc"], 3), return_counts=True)])))
    say("라벨별 base_acc 평균: robust %.3f (n=%d) · spurious %.3f (n=%d)"
        % (meta["base_acc"][y == 1].mean(), int(y.sum()),
           meta["base_acc"][y == 0].mean(), int((1 - y).sum())))
    say("robust <=> max_drop=0 <=> 변형 24샘플 전부 정답. 이 셋에서 base_acc=1.0 인 행은 %d/%d."
        % (int((meta["base_acc"] >= 0.999).sum()), len(y)))

    # ── Phase 5: 독립 라벨 ──────────────────────────────────────────
    say()
    say("## Phase 5 — OOF 점수를 고정하고 다른 라벨로 재채점")
    say()
    alt = {}
    k4 = k4_labels()
    both = [i for i, t in enumerate(probs) if t in k4]
    if both:
        yk4 = np.array([k4[probs[i]] for i in both])
        agree = int((yk4 == y[both]).sum())
        a_orig = auc_of(y[both], s[both])
        a_new = auc_of(yk4, s[both])
        alt["k4"] = dict(n=len(both), agree=agree, auc_orig=float(a_orig), auc_new=float(a_new))
        say("(a) **k=4 라벨** — 같은 문제, 같은 모델, 그러나 **샘플 수가 다르다**")
        say("    겹치는 문제 %d/%d · 라벨 일치 %d/%d = %.1f%%"
            % (len(both), len(y), agree, len(both), 100.0 * agree / len(both)))
        say("    robust/spurious: 원본 %d/%d -> k=4 %d/%d"
            % (int(y[both].sum()), int((1 - y[both]).sum()),
               int(yk4.sum()), int((1 - yk4).sum())))
        say("    **같은 점수**의 AUC: 원본 라벨 %.3f -> k=4 라벨 **%.3f**  (변화 %+.3f)"
            % (a_orig, a_new, a_new - a_orig))
        flip = np.array(both)[yk4 != y[both]]
        if len(flip):
            say("    뒤집힌 행 %s" % flip.tolist())
            say("    뒤집힌 행의 점수: %s"
                % ["%+.2f" % s[i] for i in flip])
            say("    뒤집힌 행 제외 시 원본라벨 AUC %.3f"
                % auc_of(np.delete(y, flip), np.delete(s, flip)))
        say("    **주의**: 이것은 '순수 재샘플' 이 아니다 — k 가 8 에서 4 로 바뀌면 md 격자가")
        say("    0.125 에서 0.25 로 거칠어지고 라벨 정의의 분해능 자체가 달라진다.")
    else:
        say("(a) k=4 라벨: 겹치는 문제 없음")
    say()
    for nm, key, note in [("y_fin (완주 샘플만 분모)", "y_fin", "같은 생성·**다른 라벨 규칙**"),
                          ("y_major (섭동 과반 규칙)", "y_major", "같은 생성·**다른 라벨 규칙**")]:
        yy = meta[key].astype(int)
        ok = yy >= 0
        if ok.sum() < 8 or len(set(yy[ok].tolist())) < 2:
            say("(b) %s: 적용 불가 (유효 %d행 · 클래스 %s)"
                % (nm, int(ok.sum()), sorted(set(yy[ok].tolist()))))
            continue
        aa = auc_of(yy[ok], s[ok])
        alt[key] = dict(n=int(ok.sum()), auc=float(aa),
                        agree=int((yy[ok] == y[ok]).sum()))
        say("(b) %s — %s" % (nm, note))
        say("    유효 %d행 (robust %d / spurious %d) · 원본 라벨과 일치 %d/%d"
            % (int(ok.sum()), int(yy[ok].sum()), int((1 - yy[ok]).sum()),
               int((yy[ok] == y[ok]).sum()), int(ok.sum())))
        say("    **같은 점수**의 AUC = **%.3f**" % aa)

    # ── Phase 3: 순열검정 + 문제단위 재추출 ────────────────────────
    say()
    say("## Phase 3 — 순열검정과 불확실성")
    say()
    #  null_band 는 **밴드가 아니라 순열 AUC 리스트 둘**(원점수·길이잔차)을 돌려준다.
    #  처음엔 (lo, hi) 로 읽어 첫 두 순열값을 찍었고 순열을 두 번 돌렸다 — 고쳤다.
    raw, rsd = null_band(y, layers, plan, words, a.perms, a.jobs)
    vals = np.array([v for v in raw if v is not None and not np.isnan(v)], dtype=float)
    rv = np.array([v for v in rsd if v is not None and not np.isnan(v)], dtype=float)
    lo, hi = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
    pval = float((1 + int((vals >= auc).sum())) / (1 + len(vals)))
    say("순열 null (라벨 섞고 **층·C 선택까지 다시**, 요청 %d회 · 유효 %d회)" % (a.perms, len(vals)))
    say("  원점수 null: 95%% [%.3f, %.3f] · 평균 %.3f · 최대 %.3f" % (lo, hi, vals.mean(), vals.max()))
    say("  관측 %.4f 이상인 순열 %d개  ->  **단측 p = %.4f**"
        % (auc, int((vals >= auc).sum()), pval))
    a_res = auc_of(y, resid(s, lw))
    rlo, rhi = float(np.percentile(rv, 2.5)), float(np.percentile(rv, 97.5))
    rp = float((1 + int((rv >= a_res).sum())) / (1 + len(rv)))
    say("  길이잔차: 관측 %.3f · null 95%% [%.3f, %.3f] · 단측 p = %.4f"
        % (a_res, rlo, rhi, rp))
    say()
    say("  **선택 보정**: 이 칸은 창 3개(256·512·2048) 중 최댓값이고 사전등록 주창은 512 다.")
    say("  창 3개를 독립으로 보는 보수적 보정은 p x 3 = %.4f (Bonferroni)." % min(1.0, 3 * pval))
    say("  더 정직한 서술: 사전등록 주창(512)의 AUC 는 0.692 로 자기 null 상단 0.79 **미달**이었다.")
    #  문제 단위 부트스트랩
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(2000):
        b = rng.integers(0, len(y), len(y))
        if len(set(y[b].tolist())) > 1:
            bs.append(auc_of(y[b], s[b]))
    bs = np.array(bs)
    say("문제 재추출 부트스트랩 2000회: 중앙 %.3f · 95%% [%.3f, %.3f]"
        % (np.median(bs), np.percentile(bs, 2.5), np.percentile(bs, 97.5)))
    #  문제 단위 부분추출: **전 파이프라인을 다시 돌린다** (점수 재추출이 아니다)
    say()
    say("문제 단위 부분추출 — 행 %d개 중 %d개만 남기고 **폴드·PCA·층·C 선택까지 다시**:" % (len(y), len(y) - 4))
    sub_stat = {}
    for drop in (2, 4, 6):
        keep_n = len(y) - drop
        vv = []
        rs2 = np.random.default_rng(7)
        for _ in range(100):
            idx = rs2.choice(len(y), keep_n, replace=False)
            ys2 = y[idx]
            if len(set(ys2.tolist())) < 2 or int(min(np.bincount(ys2))) < 2:
                continue
            f2 = {l: feats[l][idx] for l in layers}
            p2 = make_plan(f2, ys2, layers, 5, 0)
            if p2 is None:
                continue
            s2, _ = nested_scores(ys2, layers, p2)
            aa = auc_of(ys2, s2)
            if not np.isnan(aa):
                vv.append(float(aa))
        if vv:
            vv = np.array(vv)
            sub_stat["drop%d" % drop] = dict(n=len(vv), median=float(np.median(vv)),
                                             lo=float(np.percentile(vv, 2.5)),
                                             hi=float(np.percentile(vv, 97.5)),
                                             above=float((vv >= auc).mean()))
            say("  %d행 제거 (n=%d, 유효 %d회): 중앙 %.3f · 95%% [%.3f, %.3f] · 관측(%.3f) 이상 %.0f%%"
                % (drop, keep_n, len(vv), np.median(vv), np.percentile(vv, 2.5),
                   np.percentile(vv, 97.5), auc, 100 * (vv >= auc).mean()))
    say()
    say()
    say("음성 1개를 제외했을 때의 AUC (민감도):")
    for j in np.where(y == 0)[0]:
        keep = np.arange(len(y)) != j
        say("  행 %2d 제외 -> %.3f" % (j, auc_of(y[keep], s[keep])))

    # ── 산출물 ──────────────────────────────────────────────────────
    with open(AUD / "skywork_auc_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row", "pidx", "fold", "label_orig", "oof_score", "label_k4",
                    "label_fin", "label_major", "base_acc", "greedy_correct",
                    "greedy_finished", "n_tok", "n_sol_used", "words"])
        for i in range(len(y)):
            w.writerow([i, int(meta["pidx"][i]), int(fold[i]), int(y[i]), "%.6f" % s[i],
                        k4.get(probs[i], ""), int(meta["y_fin"][i]), int(meta["y_major"][i]),
                        "%.4f" % meta["base_acc"][i], int(meta["correct"][i]),
                        int(meta["finished"][i]), int(meta["n_tok"][i]),
                        int(meta["n_sol_used"][i]), int(words[i])])
    with open(AUD / "skywork_auc_controls.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["predictor", "auc", "note"])
        w.writerow(["probe_oof_pooled", "%.4f" % auc, "원래 보고된 값"])
        w.writerow(["probe_oof_withinfold_weighted", "%.4f" % (wsum / wn if wn else float("nan")),
                    "폴드 간 스케일 섞임 제거"])
        w.writerow(["probe_oof_zperfold", "%.4f" % auc_of(y, sz), "폴드별 z 표준화 후 풀링"])
        w.writerow(["probe_resid_logwords", "%.4f" % auc_of(y, resid(s, lw)), "길이 잔차"])
        for k, v in ctrl.items():
            w.writerow([k, "%.4f" % v, "학습 없음 · 원 변수"])
    (AUD / "skywork_auc_repro.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (AUD / "skywork_auc_numbers.json").write_text(json.dumps(dict(
        auc_pooled=float(auc), bacc=float(bacc), n=int(len(y)),
        n_pos=int(y.sum()), n_neg=int((1 - y).sum()), folds=int(nfold), picks=picks,
        pairs=dict(concordant=c, discordant=d, tied=t, total=tot),
        within_fold_weighted=float(wsum / wn) if wn else None,
        z_perfold=float(auc_of(y, sz)),
        null95=[lo, hi], perm_p=pval, perm_n=int(len(vals)),
        resid_auc=float(a_res), resid_null95=[rlo, rhi], resid_p=rp,
        subsample=sub_stat,
        boot95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
        controls=ctrl, alt_labels=alt), ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n[기록] %s" % (AUD / "skywork_auc_repro.txt"))
    print("[기록] %s" % (AUD / "skywork_auc_predictions.csv"))
    print("[기록] %s" % (AUD / "skywork_auc_controls.csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
