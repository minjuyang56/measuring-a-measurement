"""#M5-REVAL — **동결 프로브**를 새 MATH Level 5 문제에 1회 적용한다. 로컬 · GPU 0 · $0.

목표(지휘 2026-11-20): **0.981 을 재현하는 것이 아니라, 새 MATH L5 문제에서 고정된 프로브의
실제 예측력을 추정하는 것**이다.

기존 `validate_0981.py` 와의 관계
  * 프로브·층·창·PCA·C·라벨 정의·생성 설정은 **한 글자도 바꾸지 않는다**(조건 3).
    동결 방향은 같은 `direction_w.npz`(층 14 · C 0.1)를 쓰고, 통계 함수 `auc`·`resid` 는
    그 파일에서 **import** 한다(공식을 베껴 적지 않는다).
  * 다른 것은 **읽는 입력뿐**이다: 선정 `math5_reval_sel.json` · 라벨은 이번 실행의 산출물.
    같은 스크립트에 셋 선택 인자를 더하면 요구사항 8(설정 인자 0개)이 깨지므로 파일을 나눴다.

모집단 명시 (조건 1)
  검증 대상은 **MATH Level 5 전체가 아니다.** 발견셋과 **분야 구성이 일치하는** L5 문제다
  (int_alg 22 · prealg 16 · NT 10 · geom 10 · precalc 2). 발견셋에 `algebra`(후보 185개)와
  `counting_and_probability`(53개)가 구조적으로 0 이므로 그 둘은 모집단에서 **제외돼 있다**.
  따라서 결론의 일반화 범위는 '발견셋과 같은 분야 구성의 L5' 까지다.

주 결과 (조건 4) — 셋뿐이다
  (1) 동결 프로브 AUC  (2) **문제 단위 부트스트랩 95% CI**  (3) **표준 라벨 permutation p-value**
  p-value 는 C(n, spurious) 가 열거 가능하면 **전수 열거(정확)**, 아니면 몬테카를로로 낸다.

해석 규칙 (조건 5·6·7 — 결과 보기 전 고정)
  * '유의하다' 와 '0.9808 의 효과 크기가 재현됐다' 는 **다른 주장**이다. 후자는
    **CI 가 0.9808 을 포함하는가**로만 판단하고, 전자는 p-value 로만 판단한다. 섞어 쓰지 않는다.
  * 유의하지 않아도 **'일반화 실패가 증명됐다' 고 쓰지 않는다.** CI 를 '가능한 효과 범위' 로 보고한다.
  * spurious 가 적으면 그 수에서 **도달 가능한 최소 p** 와 검정력을 같이 적어 검정력 부족을 명시한다.
  * 결과를 본 뒤 표본·라벨 규칙·부호를 바꾸지 않는다.

실행: .venv/Scripts/python.exe audit/probe_mechanism/validate_m5.py
출력: validate_m5.txt · validate_m5.json
"""
from __future__ import annotations

import glob
import json
import math
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AUD = Path(__file__).resolve().parent
RES = ROOT / "experiments/results"
sys.path.insert(0, str(AUD))

from validate_0981 import auc, resid                      # noqa: E402  공식 재사용

DISC_AUC = 0.9808
DISC_N = (26, 4)
NBOOT = 20000
NPERM = 200000
RNG = np.random.default_rng(0)
WS = re.compile("[ \t\r\n]+")
WORD = re.compile("[A-Za-z]+")

L, J = [], {}


def say(x=""):
    print(x, flush=True)
    L.append(x)


def norm(t):
    return WS.sub(" ", str(t)).strip()


def null_dist(n_pos, n_neg):
    """점수 고정·라벨 셔플 AUC null. 열거 가능하면 **정확**, 아니면 몬테카를로."""
    tot = math.comb(n_pos + n_neg, n_neg)
    if tot <= 400000:
        n = n_pos + n_neg
        off = n_neg * (n_neg + 1) / 2.0
        v = np.empty(tot)
        for i, c in enumerate(combinations(range(1, n + 1), n_neg)):
            v[i] = 1.0 - (sum(c) - off) / (n_pos * n_neg)
        v.sort()
        return v, "정확 열거 C(%d,%d)=%d" % (n, n_neg, tot)
    y = np.r_[np.ones(n_pos, bool), np.zeros(n_neg, bool)]
    s = np.arange(n_pos + n_neg, dtype=float)
    v = np.array([auc(RNG.permutation(y), s) for _ in range(NPERM)])
    v.sort()
    return v, "몬테카를로 %d회" % NPERM


def main():
    say("#M5-REVAL — 동결 프로브를 **새 MATH Level 5 문제**에 1회 적용")
    say("=" * 100)
    say("목표: 0.9808 의 재현이 아니라 **새 L5 문제에서 고정 프로브의 실제 예측력 추정**")
    say()

    z = np.load(AUD / "direction_w.npz", allow_pickle=True)
    w, b = np.asarray(z["w_descriptive"], float), float(z["b_descriptive"][0])
    lay, C = int(z["layer"][0]), float(z["C"][0])
    say("동결 프로브: 층 **%d** · C **%.3f** · |w| **%.4f** · b **%.4f** · %d차원 (변경 없음)"
        % (lay, C, np.linalg.norm(w), b, w.size))
    say("발견셋 탐색 AUC **%.4f** (30행 · robust %d / spurious %d)"
        % (DISC_AUC, *DISC_N))
    say()

    sel = json.loads((AUD / "math5_reval_sel.json").read_text(encoding="utf-8"))
    valid = {norm(t) for t in sel["problems"]}
    say("## 모집단 (조건 1) — **MATH L5 전체가 아니다**")
    say("  검증 대상 = **발견셋과 분야 구성이 일치하는 MATH Level 5** 문제 %d개" % len(valid))
    from collections import Counter
    say("  분야: %s" % dict(Counter(sel["subject"])))
    say("  발견셋에 없어 **모집단에서 구조적으로 제외된 분야**: algebra(후보 185) · "
        "counting_and_probability(53)")
    say("  -> 결론의 일반화 범위는 '발견셋과 같은 분야 구성의 L5' 까지다. L5 전체로 넓히지 않는다.")
    say("  발견셋과의 8-그램 자카드: 후보 풀 최댓값 %.4f · **선정 60 최댓값 0.0270** (수동 검토 완료)"
        % float(sel.get("jac_max_vs_discovery") or 0))
    say()

    #  이번 실행의 라벨만 읽는다 (AIME 검증 산출물과 섞이지 않게 선정 텍스트로 교집합)
    labs = sorted(glob.glob(str(RES / "vast" / "labelgen32k" / "*" / "out" / "*_v2_labels.json"))
                  + glob.glob(str(RES / "runpod" / "labelgen32k" / "*" / "out" / "*_v2_labels.json"))
                  + glob.glob(str(RES / "h10b" / "*" / "genlab" / "*_v2_labels.json")))
    rows, seen, conflicts = [], {}, []
    for p in labs:
        src = Path(p).parent.parent.name
        for r in json.loads(Path(p).read_text(encoding="utf-8")):
            k = norm(r["problem"])
            if k not in valid:
                continue
            if k in seen:
                conflicts.append((r.get("pidx"), seen[k], src))
                continue
            seen[k] = src
            rows.append(dict(r, _src=src))
    feat = sorted(q for q in glob.glob(str(RES / "probe" / "*2048*.npz"))
                  if "m5" in Path(q).name.lower())
    say("## 입력 상태")
    say("  라벨 파일 %d개 스캔 · 선정 60 과 겹치는 행 **%d개**" % (len(labs), len(rows)))
    if conflicts:
        say("  !! 중복 %d건 — 버렸다: %s" % (len(conflicts), conflicts[:6]))
    if rows:
        ys = [r.get("label") for r in rows]
        say("  라벨 분포: robust %d · spurious %d · 중간대역(None) %d"
            % (sum(1 for y in ys if y is True), sum(1 for y in ys if y is False),
               sum(1 for y in ys if y is None)))
    say("  2048창 m5 특징 파일: %s" % (feat if feat else "**없음**"))
    if len(feat) > 1:
        say("  !! m5 특징 파일이 %d개다 — 어느 셋인지 모호하다. 하나만 남겨라." % len(feat))
        (AUD / "validate_m5.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        return 4
    say()
    if not rows or not feat:
        say("## 차단 — 아직 돌릴 수 없다")
        say("  남은 단계: 라벨 생성 -> greedy 재생성 -> 로컬 forward(창 2048 · 층 %d · 접미 'm5')" % lay)
        say("  -> 그 뒤 이 스크립트를 **1회** 실행한다. 설정 인자는 없다.")
        (AUD / "validate_m5.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        return 2

    Z = np.load(feat[0], allow_pickle=True)
    X = np.asarray(Z["h%d" % lay], float)
    pid = [norm(t) for t in np.asarray(Z["problems"])]
    by = {norm(r["problem"]): r for r in rows}
    keep = [i for i, t in enumerate(pid) if t in by and by[t].get("label") is not None]
    X, rr = X[keep], [by[pid[i]] for i in keep]
    y = np.array([bool(r["label"]) for r in rr])
    s = X @ w + b
    a = auc(y, s)
    npos, nneg = int(y.sum()), int((~y).sum())

    say("## 주 결과 (조건 4) — 셋뿐이다. 1회 실행")
    say()
    say("  n **%d** (robust %d / spurious %d)" % (len(y), npos, nneg))
    say("  (1) 동결 프로브 **AUC = %.4f**" % a)
    bs = []
    for _ in range(NBOOT):
        ix = RNG.integers(0, len(y), len(y))
        if y[ix].all() or (~y[ix]).all():
            continue
        bs.append(auc(y[ix], s[ix]))
    bs = np.array(bs)
    blo, bhi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    say("  (2) 문제 단위 부트스트랩 **95%% CI = [%.3f, %.3f]** (유효 %d회)" % (blo, bhi, len(bs)))
    nv, how = null_dist(npos, nneg)
    p1 = float((nv >= a - 1e-12).mean())
    pmin = float((nv >= 1.0 - 1e-12).mean())
    say("  (3) 표준 라벨 permutation **단측 p = %.5f** (%s)" % (p1, how))
    say("      null 95%% 상단 %.4f · 97.5%% %.4f · 중앙 %.4f"
        % (float(np.percentile(nv, 95)), float(np.percentile(nv, 97.5)), float(np.percentile(nv, 50))))
    say()

    #  ── 사전등록 판정 (감독관 항목 2·3 · `analysis/m5_prereg.py` 에 커밋됨) ─────
    pre = json.loads((AUD / "m5_markers.json").read_text(encoding="utf-8"))
    RU = pre["rule"]
    n95 = float(np.percentile(nv, 95))
    say("## 사전등록 판정 (항목 2·3 — m5_markers.json 의 rule 을 읽어 적용한다)")
    say()
    say("  정지 규칙: spurious <= 3 이면 판정 불가. 실측 spurious **%d** -> %s"
        % (nneg, "**판정 불가 · 여기서 종료**" if nneg <= 3 else "판정 진행"))
    if nneg <= 3:
        say("  추가 문제 투입 금지(항목 3). AUC %.4f · CI [%.3f, %.3f] 는 참고로만 적는다."
            % (a, blo, bhi))
        J.update(verdict="판정불가(spurious<=3)", n=len(y), spurious=nneg, auc=float(a),
                 ci=[blo, bhi], p_one_sided=p1)
        (AUD / "validate_m5.json").write_text(json.dumps(J, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
        (AUD / "validate_m5.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n[기록] %s" % (AUD / "validate_m5.txt"))
        return 5
    #  **A안(2026-11-20 감독관 승인)**: 원안 `blo <= 0.981 <= bhi` 는 AUC 1.0 에서
    #  CI 가 퇴화([1.000,1.000])해 0.981 을 포함하지 못하고 (b) 로 떨어졌다(합성 스모크).
    #  상단 조건으로 바꾸면 그 구멍이 닫히고 아래 별도 보고와 상호배타가 된다.
    inside = bhi >= DISC_AUC
    cond_a = (a >= RU["auc_gate_a"]) and inside
    cond_b = (a >= n95) and not cond_a
    verdict = ("(a) 크기 재현" if cond_a else
               "(b) 신호 있음 · 크기 미재현" if cond_b else
               "(c) 이 표본으로 신호 확인 불가 (효과 부재 아님)")
    say("  (a) AUC >= %.2f AND CI 상단 >= %.4f : AUC %.4f %s · CI 상단 조건 %s -> %s"
        % (RU["auc_gate_a"], DISC_AUC, a, ">=" if a >= RU["auc_gate_a"] else "<",
           "예" if inside else "아니오", "충족" if cond_a else "불충족"))
    say("  (b) null95 %.4f 이상이나 (a) 아님    : %s" % (n95, "충족" if cond_b else "불충족"))
    say("  (c) null95 미만                      : %s" % ("충족" if not (cond_a or cond_b) else "불충족"))
    say()
    say("  **판정 = %s**" % verdict)
    say()
    rej = bhi < DISC_AUC
    say("  별도 보고: CI 상단 %.3f %s %.4f -> **기존 0.981 크기 %s**"
        % (bhi, "<" if rej else ">=", DISC_AUC, "기각" if rej else "기각 못 함"))
    if not (cond_a or cond_b):
        say("  (c) 해석 주의: '효과 부재' 가 아니다. 가능한 효과 범위는 CI **[%.3f, %.3f]** 다."
            % (blo, bhi))
    say()
    say("  **검정력 (조건 7)**: spurious %d건에서 도달 가능한 **최소 p = %.5f**" % (nneg, pmin))
    if nneg < 5:
        say("    -> spurious 5건 미만이다. 사전지정 판정불가 조건에 걸리므로 **숫자를 주장하지 않는다.**")
    for t in (0.75, 0.85, 0.95):
        #  참 AUC t 에서 null95 를 넘을 확률 — 순위 뒤섞기 근사(부트스트랩 대칭 이동)
        shift = t - a
        pw = float((bs + shift >= float(np.percentile(nv, 95))).mean())
        say("    참 AUC %.2f 가정 시 null95 초과 확률(부트스트랩 이동 근사) **%.2f**" % (t, pw))
    say()

    say("## 대조군·보조 (판정에 쓰지 않는다 — 조건 4 는 주 결과 3개다)")
    ba = np.array([float(r.get("base_acc", np.nan)) for r in rr], float)
    wl = np.log([max(1, len(WORD.findall(r["problem"]))) for r in rr])
    say("  base_acc 단독 AUC %.3f · -log(단어수) 단독 %.3f" % (auc(y, ba), auc(y, -wl)))
    say("  잔차 AUC: base_acc 제거 %.3f · 길이 제거 %.3f"
        % (auc(y, resid(s, ba)), auc(y, resid(s, wl))))
    say("  (잔차는 상관이 낮으면 공허하다 — ρ 를 같이 본다: base_acc %.3f · 길이 %.3f)"
        % (float(np.corrcoef(np.argsort(np.argsort(s)), np.argsort(np.argsort(ba)))[0, 1]),
           float(np.corrcoef(np.argsort(np.argsort(s)), np.argsort(np.argsort(wl)))[0, 1])))
    say()
    #  ── 항목 4: 표지 분석 (사전등록 · m5_markers.json 의 표지를 그대로 쓴다) ────
    say("## 항목 4 — 표지 분석 (보조. 표지는 라벨 보기 전에 커밋됐다)")
    mk = {int(r["pidx"]): bool(r["marker"]) for r in pre["rows"]}
    hit = np.array([mk.get(int(r["pidx"]), False) for r in rr])
    say("  표지 보유 %d/%d (사전등록 전체 60 중 %d)" % (hit.sum(), len(hit), pre["n_marker"]))
    if 0 < hit.sum() < len(hit):
        a_mk = auc(y, -hit.astype(float))
        say("  (i)  프로브 AUC **%.3f** vs 표지 단독 AUC **%.3f** (표지 없음 = robust)" % (a, a_mk))
        m0 = ~hit
        if y[m0].any() and (~y[m0]).any():
            say("  (ii) **표지 없는 문제만** 프로브 AUC **%.3f** (n %d · robust %d / spurious %d)"
                % (auc(y[m0], s[m0]), m0.sum(), int(y[m0].sum()), int((~y[m0]).sum())))
        else:
            say("  (ii) 표지 없는 부분집합이 한 클래스 -> **판정 불가**")
        X2 = np.c_[np.ones(len(s)), hit.astype(float), wl]
        coef, *_ = np.linalg.lstsq(X2, s, rcond=None)
        fit = X2 @ coef
        r2 = 1 - ((s - fit) ** 2).sum() / ((s - s.mean()) ** 2).sum()
        dof = max(1, len(s) - 3)
        se = np.sqrt(((s - fit) ** 2).sum() / dof * np.diag(np.linalg.pinv(X2.T @ X2)))
        say("  (iii) 점수 ~ 표지 + log(단어수) 회귀: 절편 %+.3f · **표지 %+.3f (SE %.3f)** · "
            "길이 %+.3f (SE %.3f) · R^2 %.3f"
            % (coef[0], coef[1], se[1], coef[2], se[2], r2))
        say("        그 회귀 잔차로 낸 AUC **%.3f**" % auc(y, s - fit))
    else:
        say("  표지가 0 또는 전수 -> (i)(ii)(iii) **측정 불가**")
    say()
    #  ── 항목 6: 제외 민감도 ──────────────────────────────────────────────
    say("## 항목 6 — 제외 민감도 (중간대역·라벨없음을 전부 robust / 전부 spurious 로)")
    allrows = {norm(r["problem"]): r for r in rows}
    extra = [(t, allrows[t]) for t in pid if t in allrows and allrows[t].get("label") is None]
    #  2026-11-20: '29행' 하드코딩을 실제 n 으로 고쳤다(AIME 검증 29행 시절의 잔재).
    #  **표시 문자열만 바뀐다** — `extra` 의 계산은 그대로이고 재실행 해시로 확인했다.
    #  중간대역 행은 `probe_gen.py` 의 `label_map` 이 걸러 이 npz 에 특징이 없으므로
    #  여기서는 0 이 정상이다. 그 칸은 `analysis/m5_extras.py --npz-all` 이 _m5all 로 채운다.
    say("  채점 %d행 밖의 중간대역/라벨없음 행: **%d개** "
        "(0 이면 이 파일에 특징이 없다는 뜻 — m5_extras.py 가 _m5all 로 채운다)"
        % (len(y), len(extra)))
    if extra:
        idx = {t: i for i, t in enumerate(pid)}
        Xall = np.asarray(np.load(feat[0], allow_pickle=True)["h%d" % lay], float)
        sx = Xall @ w + b
        ii = [idx[t] for t, _ in extra]
        for lab, nm2 in [(True, "전부 robust"), (False, "전부 spurious")]:
            y2 = np.r_[y, np.full(len(ii), lab)]
            s2 = np.r_[s, sx[ii]]
            say("    %-14s n %d (robust %d / spurious %d) -> AUC **%.3f**"
                % (nm2, len(y2), int(y2.sum()), int((~y2).sum()), auc(y2, s2)))
        say("  -> 두 극단이 주 결과와 같은 판정 구간에 있으면 제외가 결론을 만들지 않았다는 뜻이다.")
    say()
    say("## 실패 원인 분해 (조건 8 — 채점 근거 보존)")
    au = aw = ru = rw = 0
    for r, yy in zip(rr, y):
        vd = r.get("var_detail") or {}
        va = r.get("var_acc") or {}
        if not va:
            continue
        worst = min(va, key=lambda t: va[t])
        d = vd.get(worst, {})
        if yy:
            ru += int(d.get("n_unfin", 0)); rw += int(d.get("n_wrong", 0))
        else:
            au += int(d.get("n_unfin", 0)); aw += int(d.get("n_wrong", 0))
    say("  결정 변형 유형의 실패: spurious 미완주 %d + 완주오답 %d · robust 미완주 %d + 완주오답 %d"
        % (au, aw, ru, rw))
    if au + aw:
        say("  spurious 쪽 미완주 비중 **%.0f%%** (높으면 '예산을 넘겼다' 를 읽은 것이다)"
            % (100 * au / (au + aw)))
    say()
    say("## 실패 항목 순위 (점수 낮은 쪽이 spurious 예측)")
    o = np.argsort(s)
    say("  %-5s %-9s %-9s %-9s %-9s %s" % ("순위", "점수", "라벨", "base_acc", "max_drop", "분야"))
    for rk, i in enumerate(o, 1):
        mark = "  <= 오분류" if (y[i] and rk <= nneg) or ((not y[i]) and rk > nneg) else ""
        say("  %-5d %-9.3f %-9s %-9.3f %-9s %s%s"
            % (rk, s[i], "robust" if y[i] else "**spur**", ba[i],
               rr[i].get("max_drop"), rr[i].get("subject", "?"), mark))

    J.update(n=len(y), robust=npos, spurious=nneg, auc=float(a), ci=[blo, bhi],
             p_one_sided=p1, p_min=pmin, null95=float(np.percentile(nv, 95)),
             null_how=how, disc_auc=DISC_AUC,
             verdict=verdict, cond_a=bool(cond_a), cond_b=bool(cond_b),
             size_rejected=bool(rej), ci_upper_ge_disc=bool(inside),
             base_acc_auc=float(auc(y, ba)),
             len_auc=float(auc(y, -wl)))
    (AUD / "validate_m5.json").write_text(json.dumps(J, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    (AUD / "validate_m5.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "validate_m5.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
