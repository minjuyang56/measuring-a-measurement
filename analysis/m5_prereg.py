"""#M5-REVAL 사전등록 — **라벨을 보기 전에** 판정 규칙과 표지를 고정해 커밋한다. GPU 0 · $0.

감독관 지시(2026-11-20, 라벨 잡 실행 중 · 결과 미확인):
  2. 판정 3단계 고정 — (a) AUC >= 0.90 **이고** 95% CI 가 0.981 포함 -> **크기 재현**
                       (b) 정확 permutation null 95% 상단 이상이지만 (a) 아님 -> **신호 있음, 크기 미재현**
                       (c) null 상단 미만 -> **이 표본으로 신호 확인 불가**(효과 부재 아님)
     별도 보고: **CI 상단 < 0.981 이면 기존 크기 기각**.
  3. 최종 spurious <= 3 이면 **판정 불가로 보고하고 종료**. 추가 문제 투입 금지.
  4. 60문제 각각의 표지(복소수 / [asy]) 를 **지금 라벨 없이** 계산해 커밋.
     보고 (i) 프로브 AUC vs 표지 단독 AUC (ii) **표지 없는 문제만**의 프로브 AUC
          (iii) 프로브 점수 ~ 표지 + 길이 회귀.

이 스크립트는 라벨·프로브 점수를 **읽지 않는다**(아직 존재하지 않는다). 표지와 규칙만 적는다.

실행: .venv/Scripts/python.exe analysis/m5_prereg.py
출력: audit/probe_mechanism/m5_markers.json · experiments/results/m5_prereg.txt
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / "audit/probe_mechanism"
RES = ROOT / "experiments/results"

RX_ASY = re.compile(re.escape("[asy]"))
RX_CPX = re.compile("complex|z_", re.I)
WORD = re.compile("[A-Za-z]+")

#  판정 규칙 — **결과 보기 전 고정. 결과를 보고 바꾸지 않는다.**
RULE = {
    "a_size_reproduced": "AUC >= 0.90 AND 95% CI **상단** >= 0.981",
    "a_amended": "2026-11-20 14:0x 수정(감독관 승인 A안). 원안은 'CI 가 0.981 을 포함' 이었는데 합성 스모크에서 **퇴화 CI** 구멍이 나왔다: AUC 1.0 이면 CI 가 [1.000, 1.000] 로 퇴화해 0.981 을 포함하지 않아 완벽한 결과가 (b) 로 찍힌다. 상단 조건으로 바꾸면 그 구멍이 닫히고 별도 보고('CI 상단 < 0.981 -> 기각')와 정확히 상호배타가 된다. 라벨·점수를 보기 전에 고쳤다.",
    "b_signal_no_size": "정확 permutation null 95% 상단 이상, 그러나 (a) 아님",
    "c_inconclusive": "null 95% 상단 미만 -> 이 표본으로 신호 확인 불가 (효과 부재 아님)",
    "extra_reject_size": "CI 상단 < 0.981 이면 '기존 0.981 크기 기각' 을 별도로 보고",
    "stop_rule": "최종 spurious <= 3 이면 판정 불가로 보고하고 종료 (추가 문제 투입 금지)",
    "disc_auc": 0.9808,
    "auc_gate_a": 0.90,
    "spurious_min": 4,
}

L = []


def say(x=""):
    print(x, flush=True)
    L.append(x)


def main():
    sel = json.loads((AUD / "math5_reval_sel.json").read_text(encoding="utf-8"))
    n = len(sel["pidx"])
    say("#M5-REVAL 사전등록 — 라벨·프로브 점수를 보기 전에 고정한다")
    say("=" * 100)
    say("선정 %d문제 · %s" % (n, sel["pool_call"]))
    say("모집단: **MATH L5 전체가 아니라 발견셋과 분야 구성이 일치하는 L5** · %s"
        % dict(Counter(sel["subject"])))
    say()
    say("## 항목 2 — 판정 3단계 (결과 보고 바꾸지 않는다)")
    for k in ["a_size_reproduced", "b_signal_no_size", "c_inconclusive", "extra_reject_size"]:
        say("  %-20s %s" % (k, RULE[k]))
    say()
    say("## 항목 3 — 정지 규칙")
    say("  %s" % RULE["stop_rule"])
    say("  즉 spurious >= %d 일 때만 위 3단계 판정을 적용한다." % RULE["spurious_min"])
    say()
    say("## 항목 4 — 표지를 지금 계산한다 (라벨 없음 · 점수 없음)")
    say("  정규식: `[asy]` 는 **리터럴**(문자클래스 오해 방지) · 복소수는 `complex|z_` (대소문자 무시)")
    say()
    rows = []
    for p, txt, g, sub in zip(sel["pidx"], sel["problems"], sel["gold"], sel["subject"]):
        asy = bool(RX_ASY.search(txt))
        cpx = bool(RX_CPX.search(txt))
        rows.append(dict(pidx=int(p), subject=sub, gold=int(g),
                         asy=asy, complex=cpx, marker=bool(asy or cpx),
                         words=len(WORD.findall(txt)), chars=len(txt)))
    na = sum(r["asy"] for r in rows)
    nc = sum(r["complex"] for r in rows)
    nm = sum(r["marker"] for r in rows)
    say("  `[asy]` 보유 **%d/%d** · 복소수 보유 **%d/%d** · 합집합 표지 **%d/%d**"
        % (na, n, nc, n, nm, n))
    say("  (비교) 발견셋 30: asy 6 · 복소수 5 · 합집합 11 · spurious 4/4 가 합집합 보유")
    say("  (비교) AIME 검증 29: asy 1 · 복소수 0 · 합집합 1 -> 그 셋에서는 측정 불가였다")
    say()
    say("  분야별 표지 보유: %s"
        % dict(Counter(r["subject"] for r in rows if r["marker"])))
    say("  표지 보유 pidx: %s" % [r["pidx"] for r in rows if r["marker"]])
    say()
    say("  **사전등록한 보고 항목 셋** (라벨이 오면 이 순서로 낸다):")
    say("   (i)   프로브 AUC vs **표지 단독** AUC (표지 없음 = robust 방향으로 고정)")
    say("   (ii)  **표지 없는 문제만**의 프로브 AUC — n 과 spurious 수를 같이 적는다")
    say("   (iii) 프로브 점수 ~ 표지 + log(단어수) **선형회귀** — 계수·표준오차·R^2,")
    say("         그리고 그 회귀 잔차로 낸 AUC")
    say("  표지 분석은 **보조**다. 주 결과는 항목 2 의 3단계 판정이다.")
    say()
    if nm == 0:
        say("  !! 표지 보유 0 -> 표지 분석은 **측정 불가**로 적고 (i)(ii)(iii) 를 비운다.")
    elif nm == n:
        say("  !! 표지 보유 전수 -> (ii) 가 공집합이라 **측정 불가**로 적는다.")
    out = AUD / "m5_markers.json"
    payload = dict(rule=RULE, n=n, n_asy=na, n_complex=nc, n_marker=nm, rows=rows)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    say("## 산출물")
    say("  %s" % out)
    say("  sha256 %s" % h)
    say()
    say("## 문제별 표 (60 전수 · 라벨 없음)")
    say("  %-6s %-22s %-7s %-6s %-9s %s" % ("pidx", "subject", "단어수", "asy", "복소수", "표지"))
    for r in rows:
        say("  %-6d %-22s %-7d %-6s %-9s %s"
            % (r["pidx"], r["subject"], r["words"], "예" if r["asy"] else "",
               "예" if r["complex"] else "", "**있음**" if r["marker"] else ""))
    (RES / "m5_prereg.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (RES / "m5_prereg.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
