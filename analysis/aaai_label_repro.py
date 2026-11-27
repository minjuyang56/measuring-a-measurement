"""라벨 재현성 — **같은 설정의 두 독립 실행**이 같은 문제에 같은 라벨을 주나.

논문 §3(ii) 의 근거. 자체 점검(`aaai_selfcheck.py`)이 "이 숫자가 AAAI 결과 파일에 없다" 고
잡아서 다시 생성한 것이다(종전에는 CLAUDE.md 기록에만 있었다 — 논문의 산출물 체인 밖).

측정 방법: 라벨 JSON 을 전수로 읽어 (모델, gen_k, gen_cap) 가 **같은** 실행끼리만 맞댄다.
설정이 다른 실행을 맞대면 재현성이 아니라 설정 비교가 되므로 그건 따로 적는다.
문제는 **텍스트 정규화** 기준으로 묶는다(pidx 는 풀 크기에 따라 다른 문제를 가리킨다 —
`load_pool(n)` 이 permutation 앞 n 개를 정렬해 번호를 붙이므로).

실행: .venv/Scripts/python.exe analysis/aaai_label_repro.py
출력: experiments/results/aaai/label_repro.txt
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import aaai_data as D          # noqa: E402

RES = ROOT / "experiments/results"
OUT = RES / "aaai" / "label_repro.txt"

#  Ġ 디토큰화 손상 실행은 제외한다 (#TOK-AUDIT: DeepSeek 만 영향, 라벨 집계까지 번졌다)
BAD_PODS = {"67elv2je7wzefw", "1f7jul0dgk7o9s", "luvw8yu3mkxsza", "x04ghnc52b6dll"}
#  디코딩 설정이 다른 실행 (#TEMP-SENS: T=1.0) — 재현성이 아니라 설정 효과다
DIFF_DECODE = {"i6hxd8z437eas4"}


def runs():
    """라벨 JSON 전수 -> [(실행 이름, 모델 추정, k, cap, {텍스트: 라벨})]"""
    out = []
    for p in sorted(RES.rglob("*_labels*.json")):
        parts = set(p.parts)
        if parts & BAD_PODS or parts & DIFF_DECODE:
            continue
        try:
            rows = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(rows, list):
            continue
        lab, ks, caps = {}, set(), set()
        for r in rows:
            if not isinstance(r, dict) or "problem" not in r:
                continue
            y = r.get("label")
            if not isinstance(y, bool):
                continue
            lab[D.norm(r["problem"])] = y
            ks.add(r.get("gen_k"))
            caps.add(r.get("gen_cap"))
        if len(lab) < 5:
            continue
        k = ks.pop() if len(ks) == 1 else None
        cap = caps.pop() if len(caps) == 1 else None
        #  메타가 없는 옛 실행은 base_acc 격자로 k 를 **추론해 검증**한다 (0.25 -> k=4).
        k_inf = None
        accs = sorted({round(float(r["base_acc"]), 4) for r in rows
                       if isinstance(r, dict) and isinstance(r.get("base_acc"), (int, float))})
        for cand in (4, 8):
            if accs and all(abs(a * cand - round(a * cand)) < 1e-6 for a in accs):
                k_inf = cand
                break
        model = p.name.split("_")[0]
        rel = p.relative_to(RES).as_posix()
        out.append(dict(name=rel, model=model, k=k, cap=cap, k_inf=k_inf, lab=lab,
                        meta=(k is not None and cap is not None)))
    return out


#  메타가 없지만 **같은 설정임이 생성 기록으로 확인된** 쌍 (CLAUDE.md #73: N=40 슬라이스,
#  k=4 · cap 16384, 풀 오프셋만 다름). 메타가 없으므로 '기록 근거' 로 따로 표시한다.
DOCUMENTED_SAME = [("aimo-lg-run0-skywork-or1-math-7b", "aimo-lg-run50-skywork-or1-math-7b",
                    "k=4 · cap 16384 (CLAUDE.md #73: N=40 슬라이스, 오프셋만 다름)")]


def main():
    L = []

    def say(s=""):
        print(s, flush=True)
        L.append(s)

    rs = runs()
    say("라벨 재현성 — 같은 설정의 두 독립 실행이 같은 문제에 같은 라벨을 주나")
    say("=" * 100)
    say()
    say("읽은 라벨 실행 %d개 (Ġ 손상 실행·T=1.0 실행 제외)" % len(rs))
    say()
    say("%-62s %-22s %4s %7s %5s" % ("파일", "모델", "k", "cap", "라벨"))
    say("-" * 104)
    for r in rs:
        say("%-62s %-22s %4s %7s %5d"
            % (r["name"][-62:], r["model"][:22], r["k"], r["cap"], len(r["lab"])))
    say()

    say("## 같은 (모델, k, cap) 쌍의 겹치는 문제")
    say()
    say("%-24s %4s %7s %6s %10s %s" % ("모델", "k", "cap", "겹침", "일치", "두 실행"))
    say("-" * 104)
    best = {}
    for a, b in combinations(rs, 2):
        #  **메타가 있는 실행끼리만** 맞댄다. 없는 것을 None==None 으로 묶으면
        #  cap 8192 실행과 cap 16384 실행이 한 묶음이 되어 재현성이 아니라 설정 비교가 된다
        #  (자체 점검에서 이 버그를 잡았다).
        if not (a["meta"] and b["meta"]):
            continue
        if a["model"] != b["model"] or a["k"] != b["k"] or a["cap"] != b["cap"]:
            continue
        both = set(a["lab"]) & set(b["lab"])
        if len(both) < 5:
            continue
        agree = sum(1 for t in both if a["lab"][t] == b["lab"][t])
        pct = 100.0 * agree / len(both)
        say("%-24s %4s %7s %6d %5d/%-4d %5.1f%%  %s  vs  %s"
            % (a["model"][:24], a["k"], a["cap"], len(both), agree, len(both), pct,
               a["name"].split("/")[-3] if "/" in a["name"] else a["name"],
               b["name"].split("/")[-3] if "/" in b["name"] else b["name"]))
        key = (a["model"], a["k"])
        if key not in best or len(both) > best[key][1]:
            best[key] = (pct, len(both), agree)
    say()

    say("## 메타가 없는 실행 — 생성 기록으로 같은 설정임이 확인된 쌍만")
    say()
    say("옛 라벨 파일에는 gen_k·gen_cap 이 없다. 그 실행들을 None==None 으로 묶으면")
    say("서로 다른 cap 을 맞대게 되므로 위 표에서 빼고, **기록으로 확인된 쌍만** 여기 적는다.")
    say("k 는 base_acc 격자로 데이터에서 추론해 검증한다(0.25 간격 -> k=4).")
    say()
    for an, bn, note in DOCUMENTED_SAME:
        ra = next((r for r in rs if an in r["name"]), None)
        rb = next((r for r in rs if bn in r["name"]), None)
        if not ra or not rb:
            say("  %s vs %s — 파일 없음" % (an, bn))
            continue
        both = set(ra["lab"]) & set(rb["lab"])
        agree = sum(1 for t in both if ra["lab"][t] == rb["lab"][t])
        say("  %s" % note)
        say("  추론된 k: %s · %s   (일치하면 설정 가정과 모순 없음)" % (ra["k_inf"], rb["k_inf"]))
        say("  겹침 %d · 일치 %d/%d = **%.1f%%**"
            % (len(both), agree, len(both), 100.0 * agree / len(both) if both else float("nan")))
        if both:
            best[(ra["model"], ra["k_inf"])] = (100.0 * agree / len(both), len(both), agree)
    say()

    say("## 논문에 쓰는 요약 — k 별 라벨 일치율")
    say()
    say("%-24s %4s %8s %10s" % ("모델", "k", "겹침", "일치율"))
    say("-" * 52)
    byk = {}
    for (model, k), (pct, n, ag) in sorted(best.items(), key=lambda kv: (kv[0][1] or 0)):
        say("%-24s %4s %8d %9.1f%%  (%d/%d)" % (model[:24], k, n, pct, ag, n))
        byk.setdefault(k, []).append((ag, n))
    say()
    for k in sorted(x for x in byk if x):
        ag = sum(a for a, _ in byk[k])
        n = sum(b for _, b in byk[k])
        say("k=%s 합산: %d/%d = **%.1f%%**" % (k, ag, n, 100.0 * ag / n))
    say()

    say("## 한계 — 이 수를 읽는 법")
    say()
    say("* 겹치는 문제가 생기는 이유는 `load_pool(n)` 이 permutation 앞 n 개를 **정렬해**")
    say("  번호를 붙이기 때문이다. 큰 풀의 뒤쪽 슬라이스가 작은 풀의 뒤쪽과 겹친다 —")
    say("  의도한 설계가 아니라 부수 효과이고, 그래서 공짜로 재현성을 잴 수 있다.")
    say("* 겹침이 17~19개뿐이라 일치율의 불확실성이 크다(이항 표준오차 약 6~10%p).")
    say("* k=8 쪽 겹침은 **천장 효과**가 있다: 대부분 행이 base_acc=1.0 · max_drop=0 이라")
    say("  두 실행 모두 robust 를 주기 쉽다. 즉 k=8 의 높은 일치율은 k 효과와 클래스 쏠림이")
    say("  섞인 값이다. 방향(k 가 크면 재현성이 높다)은 두 측정이 같지만 **크기는 이 두 줄로")
    say("  확정할 수 없다.**")
    say("* 설정이 다른 실행(T=1.0)은 제외했다. 그 비교는 재현성이 아니라 디코딩 효과다.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
