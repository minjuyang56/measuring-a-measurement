"""문제 내부 비교 3단계 — 정답 풀이와 오답 풀이가 **처음으로 수학적으로 갈라지는 지점**.

`wp_classify_errors.py` 가 쓸 수 있는 문제를 4개로 줄였고(사전등록 착수 기준 8 미달),
그중 **한 문제만** 사례 연구가 성립한다: 두 모델이 **같은 오답**을 내놓는 액자 문제
(gold 108 · 오답 44 · 오답 7샘플 · 정답 17샘플).

'수학적으로 갈라진다' 를 어떻게 정의하나 — 세 가지를 같이 보고 서로 맞는지 본다:
  (a) **토큰/문자 공통 접두사** — 두 풀이가 문자로 갈라지는 첫 지점. 서식 차이에도 반응하므로
      그 자체로는 수학적 분기가 아니다(상한 역할).
  (b) **수치 주장 수열** — 풀이에 등장하는 정수·분수를 순서대로 뽑아 두 군의 **최빈 수열**을
      맞댄다. 첫 불일치 위치가 수학적 분기 후보다. 서식 차이에 둔감하다.
  (c) **첫 불일치 주변 원문** — 사람이 읽고 그게 정말 분기인지 확인한다. 자동 판정은 안 한다.

정규식은 **이 파일 안에서 `chr(92)` 로 만든다** — 셸 heredoc 이 백슬래시를 먹는 사고가
이 저장소에서 반복됐고 이 작업 중에도 한 번 났다(그 때문에 분류 결과가 한 번 뒤집혔다).

실행: .venv/Scripts/python.exe analysis/wp_divergence.py
출력: experiments/results/wp_divergence.txt
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "kaggle"))

import genlab_v2 as G                      # noqa: E402
from solve_common import extract_answer    # noqa: E402

G.extract_answer = extract_answer
RES = ROOT / "experiments/results"
OUT = RES / "wp_divergence.txt"

BS = chr(92)
#  정수·간단한 분수. 백슬래시를 쓰지 않는 문자클래스로 적는다.
NUM = re.compile("-?[0-9]+(?:/[0-9]+)?")
#  LaTeX 명령·공백을 지워 수치 수열 비교를 서식에 둔감하게 만든다
CMD = re.compile(BS + BS + "[a-zA-Z]+")
THINK = re.compile("</?think>")


def nums(text, cap=120):
    """풀이에 등장하는 수를 **순서대로**. LaTeX 명령은 먼저 지운다."""
    t = CMD.sub(" ", THINK.sub(" ", text))
    return NUM.findall(t)[:cap]


def modal_seq(seqs):
    """여러 수열의 위치별 최빈값. 길이는 최단 수열에 맞춘다."""
    if not seqs:
        return []
    n = min(len(s) for s in seqs)
    return [Counter(s[i] for s in seqs).most_common(1)[0][0] for i in range(n)]


def first_diff(a, b):
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return i
    return min(len(a), len(b))


def char_prefix(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def main():
    L = []

    def say(s=""):
        print(s, flush=True)
        L.append(s)

    usable = json.loads((RES / "wp_usable.json").read_text(encoding="utf-8"))
    #  텍스트가 같은 문제를 묶는다 (pidx 는 풀 크기에 따라 다른 문제를 가리킨다)
    groups = {}
    for u in usable:
        rows = json.loads((RES / u["src"]).read_text(encoding="utf-8"))["rows"]
        r = next(x for x in rows if int(x["pidx"]) == u["pidx"] and x.get("kind") == "orig")
        ok = [G.debpe(r["samples"][i]["text"]) for i in u["ok_idx"]]
        bad = [G.debpe(r["samples"][i]["text"]) for i in u["bad_idx"]]
        key = str(u["gold"])
        g = groups.setdefault(key, dict(gold=u["gold"], ok=[], bad=[], where=[]))
        g["ok"] += ok
        g["bad"] += bad
        g["where"].append("%s pidx %d" % (u["model"].split("/")[-1], u["pidx"]))

    say("정답 풀이 vs 오답 풀이 — 첫 수학적 분기 지점 (사례 연구)")
    say("=" * 100)
    say()
    say("쓸 수 있는 문제가 4개뿐이라 **통계가 아니라 사례 연구**다 (판정 기준 미달, `wp_classify.txt`).")
    say("gold 별로 묶었다 — 같은 문제가 모델·슬라이스에 따라 다른 pidx 로 나타난다.")
    say()
    for key in sorted(groups, key=lambda k: -(len(groups[k]["bad"]) + len(groups[k]["ok"]))):
        g = groups[key]
        say("#" * 100)
        say("## gold %s · 정답 %d샘플 · 오답 %d샘플 · 출처 %s"
            % (g["gold"], len(g["ok"]), len(g["bad"]), " + ".join(g["where"])))
        if not g["bad"] or not g["ok"]:
            say("  한쪽이 비어 분기를 정의할 수 없다"); say(); continue
        wrong_ans = [extract_answer(t) for t in g["bad"]]
        say("  오답이 낸 답: %s" % wrong_ans)
        if len(set(str(a) for a in wrong_ans)) == 1 and len(wrong_ans) > 1:
            say("  -> **오답 %d개가 모두 같은 답이다. 공통 분기점이 있다는 뜻이다.**" % len(wrong_ans))
        say()
        so, sb = [nums(t) for t in g["ok"]], [nums(t) for t in g["bad"]]
        mo, mb = modal_seq(so), modal_seq(sb)
        say("  (b) 수치 주장 수열 — 위치별 최빈값 비교 (정답군 길이 %d · 오답군 %d)"
            % (len(mo), len(mb)))
        k = first_diff(mo, mb)
        say("      공통 접두 길이 **%d개 수**" % k)
        say("      정답군: %s" % mo[max(0, k - 6):k + 6])
        say("      오답군: %s" % mb[max(0, k - 6):k + 6])
        say("      %s" % (("첫 불일치 위치 %d: 정답군 '%s' vs 오답군 '%s'"
                           % (k, mo[k] if k < len(mo) else "-", mb[k] if k < len(mb) else "-"))
                          if k < min(len(mo), len(mb)) else "최단 수열 끝까지 일치"))
        say()
        #  (a) 문자 공통 접두사 — 대표 쌍 하나
        a, b = g["ok"][0], g["bad"][0]
        cp = char_prefix(a, b)
        say("  (a) 문자 공통 접두사 (대표 쌍): **%d자** (정답 %d자 · 오답 %d자)"
            % (cp, len(a), len(b)))
        say("      그 지점 직전 120자: %r" % a[max(0, cp - 120):cp])
        say("      정답 쪽 이후 90자  : %r" % a[cp:cp + 90])
        say("      오답 쪽 이후 90자  : %r" % b[cp:cp + 90])
        say()
        #  (c) 수치 분기 지점의 원문 — 그 수가 처음 나오는 곳
        if k < len(mb):
            tgt = mb[k]
            hit = [t for t in g["bad"] if tgt in nums(t)]
            if hit:
                t = hit[0]
                idx = t.find(tgt)
                say("  (c) 오답군의 분기 수 '%s' 가 처음 나오는 곳 (사람이 읽을 것):" % tgt)
                say("      ...%s..." % t[max(0, idx - 260):idx + 160].replace("\n", " "))
        say()
        say("  **주의**: (a) 는 서식 차이에도 반응하므로 수학적 분기의 상한이고, (b) 는")
        say("  최빈 수열 비교이므로 샘플이 적으면 불안정하다. (c) 를 읽지 않고 (b) 의 위치를")
        say("  '수학적 분기' 로 단정하지 않는다.")
        say()

    say("#" * 100)
    say("## 다음 단계의 비용 — hidden state 비교")
    say()
    say("분기 지점 전후의 hidden state 를 비교하려면 **프롬프트+풀이를 teacher forcing 으로")
    say("forward 1회**씩 돌려 그 토큰 위치의 상태를 떠야 한다(생성은 필요 없다 — 텍스트가 있다).")
    say("`experiments/probe_gen.py` 가 하는 것과 같은 경로이고 로컬 4bit 로 된다.")
    say("필요한 forward 수 = 정답·오답 샘플 수 합계. 위 표의 최대 묶음이면 24회 수준이다.")
    say()
    say("**그러나 통계가 되지 않는다**: 고유 문제 4개(오답이 숫자인 것)이고 그중 두 모델에")
    say("걸친 것이 1개다. 이 저장소의 중심 문장(n=33 에서도 AUC 0.75 미만은 판정 불가)이")
    say("그대로 적용되므로, 얻을 수 있는 것은 **사례 기술**이고 '내부 표현 변화가 올바른")
    say("수학적 관계 도출과 연결된다' 는 **주장은 못 한다**.")

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
