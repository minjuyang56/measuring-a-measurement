"""TASK 4 — 특이성 검정. 짝지은 예시로 다섯 쌍을 가른다.

지시한 다섯 쌍과 이 데이터에서의 **측정 가능 여부**:
  (1) 기호 철자 vs 기호 역할        -> **측정 불가**(풀이의 rename 판이 없다). GPU 계획 §3.
  (2) 수학적 추론 vs 수학적 서식     -> 측정 가능(구간 범주 블록 비교)
  (3) 진짜 오류 수정 vs 수사적 자기수정 -> 측정 가능(사건 구간의 **처분**을 센다) + 저자 육안
  (4) 문제 구조 vs 주제 라벨         -> subject 는 F-12 에서 이미 배제 · `level` 은 분산 0
  (5) 토큰화 효과 vs 의미 효과       -> 측정 가능(구간 문자수·위치 지표)

**"같은 예시로 발명하고 같은 예시로 확인" 금지에 대한 처리**: 이 절은 후보를 **확인**하는
단계가 아니라 **범주를 서로 가르는** 단계다. 확인용 홀드아웃 설계는 보고서 4번에 적고,
이 30문제에서는 실행하지 않는다(문제 15/15 로 쪼개면 검정력이 0 이다).

실행: .venv/Scripts/python.exe audit/probe_mechanism/specificity.py
출력: specificity.txt · specificity.json · specificity_waits.json(처분별 구간 원문)
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AUD = Path(__file__).resolve().parent
RES = ROOT / "experiments/results"
sys.path.insert(0, str(ROOT / "analysis"))

NPZ = RES / "probe/Skywork-OR1-Math-7B_gen2048.npz"
SPANS = AUD / "hypotheses_spans.json"
SEGCSV = AUD / "exemplars_seg.csv"

#  `wait` 류 뒤에 무엇이 오는지 — **처분(disposition)** 분류. 자동이고 대리지표다.
CONFIRM = re.compile(r"\b(correct|right|yes|same|consistent|indeed|confirms?|matches)\b", re.I)
CORRECT = re.compile(r"\b(mistake|wrong|incorrect|error|actually it|no,|that'?s not|"
                     r"I (made|should|need to) (a |fix|redo)|let me redo|miscalc\w*)\b", re.I)
PLAN = re.compile(r"\b(let me (compute|calculate|try|see|think|consider|check|write|define)|"
                  r"first|next|now|so,|recall)\b", re.I)


def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 4 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(np.argsort(np.argsort(a)).astype(float),
                             np.argsort(np.argsort(b)).astype(float))[0, 1])


def main():
    L = []

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("TASK 4 — 특이성 검정 (Skywork · 128토큰 구간 해상도)")
    say("=" * 98)
    say()

    # ── (3) 진짜 오류 수정 vs 수사적 자기수정 ────────────────────
    say("## (3) 진짜 오류 수정 vs 수사적 자기수정 — **처분을 센다**")
    say()
    d = json.loads(SPANS.read_text(encoding="utf-8"))
    kinds = Counter(h["kind"] for v in d.values() for h in v)
    say("저장된 사건 구간: 문제 %d개 · 총 %d건 · 종류 %s"
        % (len(d), sum(len(v) for v in d.values()), dict(kinds)))
    say()
    say("각 구간의 **마커 이후 텍스트**에 무엇이 오는지로 처분을 분류한다(자동·대리지표):")
    disp = Counter()
    keep = {"confirm": [], "correct": [], "plan": [], "none": []}
    for k, v in d.items():
        for h in v:
            s = h["span"]
            #  마커가 구간 중앙 부근에 오도록 저장했으므로 뒤쪽 절반을 본다
            after = s[len(s) // 2:]
            if CORRECT.search(after):
                lab = "correct"
            elif CONFIRM.search(after):
                lab = "confirm"
            elif PLAN.search(after):
                lab = "plan"
            else:
                lab = "none"
            disp[(h["kind"], lab)] += 1
            if len(keep[lab]) < 6:
                keep[lab].append(dict(pidx=k, kind=h["kind"], span=s))
    say()
    say("%-10s %9s %9s %8s %7s %8s" % ("마커", "수정", "확인", "계획", "기타", "합"))
    say("-" * 60)
    for kd in ["wait", "hmm", "retry", "recheck", "mistake"]:
        r = [disp[(kd, x)] for x in ["correct", "confirm", "plan", "none"]]
        say("%-10s %9d %9d %8d %7d %8d" % (kd, r[0], r[1], r[2], r[3], sum(r)))
    tot = [sum(disp[(kd, x)] for kd in kinds) for x in ["correct", "confirm", "plan", "none"]]
    say("%-10s %9d %9d %8d %7d %8d" % ("합계", tot[0], tot[1], tot[2], tot[3], sum(tot)))
    say()
    say("-> `mistake` 패턴 자체가 30문제에서 **%d건**뿐이다. 즉 '진짜 오류 수정' 은"
        % kinds.get("mistake", 0))
    say("   이 데이터에서 **사건 수가 부족해 측정 자체가 어렵다**.")
    say("   `wait` 는 %d건으로 가장 많은데 처분이 '계획·확인' 쪽으로 쏠린다 ->"
        % kinds.get("wait", 0))
    say("   **담화 표지(discourse marker)**로 쓰이고 있다는 쪽이다.")
    say()
    say("### 저자 육안 판독 — **내 읽기이고 검증된 사실이 아니다.** 원문을 같이 적는다")
    say("(지시: 생성 AI 판정을 ground truth 로 쓰지 말 것. 나도 생성 AI이므로 원문을 남긴다.)")
    say()
    for ex in keep["confirm"][:2] + keep["plan"][:2] + keep["correct"][:2]:
        say("  [%s · pidx %s] %s" % (ex["kind"], ex["pidx"], repr(ex["span"])[:230]))
    say()

    # ── 구간 지표 기반 (2)(5) ───────────────────────────────────
    if not SEGCSV.exists():
        say("## (2)(5) — `exemplars_seg.csv` 가 없다. exemplars.py 를 먼저 돌려야 한다.")
        (AUD / "specificity.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        return 1
    import csv as _csv
    rows = list(_csv.DictReader(SEGCSV.open(encoding="utf-8")))
    nrow = len({int(r["row"]) for r in rows})
    nseg = len({int(r["seg"]) for r in rows})
    D = np.zeros((nrow, nseg))
    cols = [k for k in rows[0] if k not in
            ("row", "pidx", "seg", "tok_lo", "tok_hi", "contrib", "within_centered")]
    V = {c: np.zeros((nrow, nseg)) for c in cols}
    V["seg_index"] = np.tile(np.arange(nseg, dtype=float), (nrow, 1))
    for r in rows:
        i, s = int(r["row"]), int(r["seg"])
        D[i, s] = float(r["within_centered"])
        for c in cols:
            V[c][i, s] = float(r[c])

    def within_rho(name):
        per = [sp(V[name][i], D[i]) for i in range(nrow)]
        per = [v for v in per if not np.isnan(v)]
        return (float(np.median(per)) if per else float("nan"),
                (sum(1 for v in per if v > 0) / len(per)) if per else float("nan"),
                sp(V[name].ravel(), D.ravel()))

    say("## (2) 수학적 추론 vs 수학적 서식 — 두 블록을 나란히")
    say()
    REASON = ["eq_sign", "arith_op", "num_lit", "define", "reference", "sym_distinct", "span_frac"]
    FORMAT = ["fmt_newline", "fmt_boxed", "fmt_latexcmd"]
    POS = ["seg_index", "nchar"]
    say("%-9s %-16s %11s %13s %11s" % ("블록", "지표", "ρ(d) 전체", "문제내 ρ 중앙", "부호일치"))
    say("-" * 70)
    out = {}
    for blk, names in [("추론", REASON), ("서식", FORMAT), ("위치/토큰화", POS)]:
        for c in names:
            if c not in V:
                continue
            med, agr, allr = within_rho(c)
            out[c] = dict(block=blk, rho_all=None if np.isnan(allr) else allr,
                          rho_within_median=None if np.isnan(med) else med,
                          sign_agree=None if np.isnan(agr) else agr)
            say("%-9s %-16s %11s %13s %11s"
                % (blk, c,
                   "%+.3f" % allr if not np.isnan(allr) else "-",
                   "%+.3f" % med if not np.isnan(med) else "-",
                   "%.2f" % agr if not np.isnan(agr) else "-"))
    say()
    best_r = max((abs(out[c]["rho_all"] or 0) for c in REASON if c in out), default=0)
    best_f = max((abs(out[c]["rho_all"] or 0) for c in FORMAT if c in out), default=0)
    best_p = max((abs(out[c]["rho_all"] or 0) for c in POS if c in out), default=0)
    say("블록별 최대 |ρ|: 추론 **%.3f** · 서식 **%.3f** · 위치/토큰화 **%.3f**"
        % (best_r, best_f, best_p))
    say("-> 서식·위치 쪽이 추론 쪽만큼 크면 '수학적 추론에 반응한다' 는 주장은 성립하지 않는다.")
    say()

    say("## (5) 토큰화 효과 vs 의미 효과")
    say()
    say("구간은 **토큰 수가 거의 같고 문자 수는 다르다**(디코드 길이가 토큰당 가변).")
    say("구간 문자수: 중앙 %d · 사분범위 [%d, %d]"
        % (int(np.median(V["nchar"])), int(np.percentile(V["nchar"], 25)),
           int(np.percentile(V["nchar"], 75))))
    med, agr, allr = within_rho("nchar")
    say("ρ(d, 구간 문자수) 전체 %+.3f · 문제내 중앙 %+.3f · 부호일치 %.2f" % (allr, med, agr))
    med2, agr2, allr2 = within_rho("seg_index")
    say("ρ(d, 구간 번호) 전체 %+.3f · 문제내 중앙 %+.3f · 부호일치 %.2f" % (allr2, med2, agr2))
    say("-> 구간 번호가 설명력을 가지면 그것은 **위치 효과**이고 의미가 아니다.")
    say()

    say("## (1) 기호 철자 vs 기호 역할 — **측정 불가**")
    say()
    say("가르려면 같은 문제의 **풀이**를 rename 판에서도 받아야 한다(철자만 바뀌고 역할은 같은 짝).")
    say("우리에게 있는 rename 판은 **문제 텍스트** 쪽뿐이고(`probe_variants.py`), 그건 이 방향이")
    say("사는 공간(풀이 도중 벡터)이 아니다. -> `probe_mechanism_gpu_plan.md` §3 의 통제 실험이")
    say("바로 이 칸을 채우는 실험이다(최소형 480시퀀스 · 0.48h · 약 $1.4). **실행하지 않았다.**")
    say()

    say("## (4) 문제 구조 vs 주제 라벨 — 이미 배제됨")
    say()
    say("subject: F-12 에서 **동점 쌍 AUC 1.000**(21쌍 · 셔플 p=0.0020) -> 주제로 환원되지 않는다.")
    say("level: 30행 전부 Level 5 -> **분산 0 으로 검정 불가**.")
    say("다만 '문제 구조'(연산 종류·수식 중첩·문제 가족)는 **일부만** 쟀다 — 위 (2) 블록이 그것이고")
    say("'유사 템플릿 문제 가족' 은 라벨이 없어 못 쟀다.")

    (AUD / "specificity_waits.json").write_text(json.dumps(keep, ensure_ascii=False, indent=1),
                                                encoding="utf-8")
    (AUD / "specificity.json").write_text(json.dumps(
        dict(kinds=dict(kinds),
             disposition={"%s|%s" % k: v for k, v in disp.items()},
             metrics=out, best_reason=best_r, best_format=best_f, best_position=best_p),
        ensure_ascii=False, indent=1), encoding="utf-8")
    (AUD / "specificity.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "specificity.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
