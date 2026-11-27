"""문제 내부 비교(within-problem) 설계의 **가용성 판정**. GPU 0 · 원본 수정 없음.

설계(민주 제안): 서로 다른 문제의 robust/spurious 를 비교하면 문제 난도·내용이 섞인다.
**같은 문제의 정답 풀이 vs 오답 풀이**를 비교하면 그 교란이 빠진다. 그 뒤 두 풀이가
**처음으로 수학적으로 갈라지는 지점**을 찾아 그 전후의 hidden state 를 비교한다.

이 스크립트는 그 설계가 **기존 데이터로 성립하는지만** 본다. 필요한 것 셋:
  (1) 같은 문제에 **완주한 정답 샘플 >=1** 과 **완주한 오답 샘플 >=1**
  (2) 그 샘플들의 **원문 텍스트** (hidden state 를 다시 뽑으려면 텍스트가 있어야 한다)
  (3) **진짜 정답(gold)** — 의사정답이면 '정답 vs 오답' 자체가 정의되지 않는다

채점은 `genlab_v2` 의 `same_answer`·`debpe` 와 `solve_common.extract_answer` 를 **그대로 import**
해서 쓴다(라벨을 만든 그 함수들이다. 베껴 적으면 어긋난다).

실행: .venv/Scripts/python.exe analysis/wp_feasibility.py
출력: experiments/results/wp_feasibility.txt · experiments/results/wp_pairs.json
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "kaggle"))

import genlab_v2 as G                                   # noqa: E402
from solve_common import SOLVE_PROMPT, extract_answer   # noqa: E402

G.extract_answer = extract_answer                       # 커널 헤더가 하던 주입

RES = ROOT / "experiments/results"
OUT = RES / "wp_feasibility.txt"

#  (이름, 모델, 디코딩, screen_texts 경로) — 샘플 원문이 저장된 실행 전수
SRC = [
    ("DeepSeek off40", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "k=8 · T=0.6 · cap 32768",
     "runpod/labelgen32k/mbpc29h3v7um64/out/*_off40_v2_screen_texts.json"),
    ("DeepSeek off80", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "k=8 · T=0.6 · cap 32768",
     "runpod/labelgen32k/9svqsw8dzrtjsv/out/*_off80_v2_screen_texts.json"),
    ("Olmo off40", "allenai/Olmo-3-7B-Think", "k=8 · **T=1.0 · top_k 40** · cap 32768",
     "runpod/labelgen32k/i6hxd8z437eas4/out/*_off40_v2_screen_texts.json"),
]


def score(samples, gold):
    """샘플별 (완주, 추출답, 정답여부). 라벨 생성과 같은 함수로 채점한다."""
    out = []
    for s in samples:
        fin = bool(s.get("fin"))
        txt = G.debpe(s.get("text") or "")
        a = extract_answer(txt) if fin else None
        out.append(dict(fin=fin, ans=a, ok=bool(fin and G.same_answer(a, gold)),
                        n_char=len(txt)))
    return out


def main():
    L, pairs = [], []

    def say(s=""):
        print(s, flush=True)
        L.append(s)

    say("문제 내부 비교(정답 풀이 vs 오답 풀이) — 가용성 판정")
    say("=" * 100)
    say()
    say("채점 함수: `genlab_v2.same_answer` · `genlab_v2.debpe` · `solve_common.extract_answer`")
    say("(라벨을 만든 그 함수들을 import 해서 쓴다)")
    say()

    say("%-16s %-34s %6s %6s %6s %7s %s"
        % ("출처", "디코딩", "문제", "완주", "정답", "추출실패", "**혼합 문제**"))
    say("-" * 100)
    grand = 0
    for nm, mid, dec, pat in SRC:
        fs = glob.glob(str(RES / pat))
        if not fs:
            say("%-16s 파일 없음 (%s)" % (nm, pat))
            continue
        d = json.loads(Path(fs[0]).read_text(encoding="utf-8"))
        marks = d.get("n_marks")
        nprob = nfin = nok = nnone = 0
        mixed = []
        for r in d["rows"]:
            if r.get("kind") != "orig":
                continue
            nprob += 1
            sc = score(r["samples"], r["gold"])
            nfin += sum(1 for x in sc if x["fin"])
            nok += sum(1 for x in sc if x["ok"])
            nnone += sum(1 for x in sc if x["fin"] and x["ans"] is None)
            ok = [i for i, x in enumerate(sc) if x["ok"]]
            bad = [i for i, x in enumerate(sc) if x["fin"] and not x["ok"]]
            if ok and bad:
                mixed.append(dict(pidx=int(r["pidx"]), gold=r["gold"],
                                  n_ok=len(ok), n_bad=len(bad),
                                  ok_idx=ok, bad_idx=bad,
                                  src=Path(fs[0]).relative_to(RES).as_posix(),
                                  model=mid,
                                  wrong_answers=[sc[i]["ans"] for i in bad]))
        grand += len(mixed)
        pairs += mixed
        say("%-16s %-34s %6d %6d %6d %7d %6d"
            % (nm, dec, nprob, nfin, nok, nnone, len(mixed)))
        say("%-16s   저장된 BPE 마커 수 n_marks = %s" % ("", marks))
        if mixed:
            say("%-16s   혼합 문제 (pidx·정답수·오답수): %s"
                % ("", [(m["pidx"], m["n_ok"], m["n_bad"]) for m in mixed]))
    say()
    say("**혼합 문제 총 %d개**" % grand)
    say()

    say("## 오답 샘플의 성격 — '수학적으로 갈라진다' 가 성립하는가")
    say()
    say("두 종류를 가른다: (a) 답을 내놓았는데 틀림 = 수학적 분기가 있다 ·")
    say("(b) 완주했는데 추출 실패 = 서식 문제일 수 있고 분기 지점이 정의되지 않는다.")
    say()
    nb_num = sum(1 for m in pairs for a in m["wrong_answers"] if a is not None)
    nb_none = sum(1 for m in pairs for a in m["wrong_answers"] if a is None)
    say("혼합 문제들의 오답 샘플 %d개 = **답을 낸 오답 %d** + 추출실패 %d"
        % (nb_num + nb_none, nb_num, nb_none))
    usable = [m for m in pairs if any(a is not None for a in m["wrong_answers"])]
    say("-> 답을 낸 오답이 **1개 이상**인 문제: **%d개** (이게 설계에 쓸 수 있는 문제 수다)"
        % len(usable))
    say()
    if usable:
        say("%-10s %-30s %6s %6s %-28s" % ("pidx", "모델", "정답", "오답", "오답이 낸 답 (gold)"))
        say("-" * 90)
        for m in usable:
            wa = [a for a in m["wrong_answers"] if a is not None]
            say("%-10d %-30s %6d %6d %-28s"
                % (m["pidx"], m["model"].split("/")[-1][:30], m["n_ok"], m["n_bad"],
                   "%s (gold %s)" % (wa[:3], m["gold"])))
    say()

    say("## 판정")
    say()
    if len(usable) < 8:
        say("**설계 착수 불가 — 혼합 문제가 %d개뿐이다.**" % len(usable))
        say("문제 내부 비교는 문제를 고정해 교란을 없애는 대가로 **표본을 문제 수로 줄인다**.")
        say("%d문제면 hidden state 비교의 어떤 통계량도 우연과 구분할 수 없다" % len(usable))
        say("(이 저장소의 중심 문장: n=33 에서도 AUC 0.75 미만은 판정 불가).")
    else:
        say("혼합 문제 %d개로 착수 가능. 다음 단계는 분기 지점 탐색이다." % len(usable))
    say()
    say("## 왜 혼합 문제가 적은가 (구조적 이유)")
    say()
    say("라벨 생성이 `base_acc >= 0.5` 로 선별했고(개정 #37-1) 그 선별을 통과한 문제는")
    say("정의상 **절반 이상의 샘플이 정답**이다. 게다가 실측 `base_acc` 분포가 1.0 에 몰려 있다")
    say("(Skywork 22/30 · DeepSeek 재라벨 평균 0.977). 즉 **'같은 문제에서 갈리는' 문제는")
    say("선별이 이미 걸러낸 쪽**이다 — 설계가 요구하는 모집단과 우리가 만든 모집단이 어긋난다.")

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    (RES / "wp_pairs.json").write_text(
        json.dumps(dict(prompt=SOLVE_PROMPT, pairs=pairs), ensure_ascii=False, indent=1),
        encoding="utf-8")
    print("\n[기록] %s" % OUT)
    print("[기록] %s" % (RES / "wp_pairs.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
