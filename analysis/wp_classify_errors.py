"""문제 내부 비교 2단계 — '오답' 샘플이 **수학 오류**인가 **추출 결함**인가.

`wp_feasibility.py` 가 '같은 문제에 정답·오답이 둘 다 있는 문제' 를 찾았다. 그런데 그 '오답' 에는
두 종류가 섞여 있다:
  (a) 진짜 수학 오류 — 답을 냈고 gold 와 다르다. 설계가 요구하는 것.
  (b) **추출 결함** — 답은 맞는데 `extract_answer` 가 못 뽑았다. CLAUDE.md #TEMP-SENS 에
      기록된 그 결함이다(`\\[ \\boxed{} \\]` 디스플레이 수식을 못 읽는다). 설계에 쓰면 안 된다.

(b) 를 (a) 로 세면 '정답 풀이 vs 오답 풀이' 비교가 **서식 차이 비교**가 된다.

구제 규칙은 #TEMP-SENS 와 같은 **합집합 규칙**: 기존 추출기가 정수를 주면 그대로,
None·비정수면 **마지막 `boxed{정수}`** 를 쓴다.

**정규식을 이 파일에 직접 적지 않는다** — `genlab_v2.BOXED_INT` 를 import 한다.
그 상수는 `chr(92) * 2` 로 만들어져 있어 셸 heredoc 이 백슬래시를 먹는 함정을 피한다
(이 저장소에서 같은 사고가 여러 번 났고, 이 스크립트를 쓰는 동안에도 한 번 더 났다).

실행: .venv/Scripts/python.exe analysis/wp_classify_errors.py
출력: experiments/results/wp_classify.txt · experiments/results/wp_usable.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "kaggle"))

import genlab_v2 as G                                   # noqa: E402
from solve_common import extract_answer                 # noqa: E402

G.extract_answer = extract_answer
RES = ROOT / "experiments/results"
OUT = RES / "wp_classify.txt"


def as_int(x):
    try:
        return int(str(x).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def salvage(text):
    """합집합 규칙. 반환 (답, 경로) — 경로는 'extract' 또는 'boxed' 또는 None."""
    a = extract_answer(text)
    if as_int(a) is not None:
        return a, "extract"
    hits = G.BOXED_INT.findall(text)          # 정규식은 import 한다 (직접 적지 않는다)
    if hits:
        return hits[-1], "boxed"
    return None, None


def main():
    L = []

    def say(s=""):
        print(s, flush=True)
        L.append(s)

    pairs = json.loads((RES / "wp_pairs.json").read_text(encoding="utf-8"))["pairs"]

    say("'오답' 샘플 분류 — 수학 오류 vs 추출 결함")
    say("=" * 104)
    say()
    say("구제 규칙(합집합): 기존 추출기가 정수를 주면 그대로 · 아니면 마지막 boxed{정수}.")
    say("정규식은 `genlab_v2.BOXED_INT` 를 import 한다.")
    say()
    #  자체검사: 구제 규칙이 실제로 듣는지 먼저 확인한다 (안 들으면 결론이 뒤집힌다)
    probe = "blah \\[\n\\boxed{90}\n\\]\n\nANSWER: \\boxed{90}"
    got = G.BOXED_INT.findall(probe)
    say("자체검사: BOXED_INT 가 샘플 문자열에서 찾은 것 %s -> %s"
        % (got, "정상" if got else "**정규식이 안 듣는다 — 중단해야 한다**"))
    if not got:
        OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
        return 1
    say()

    say("%-7s %-26s %-7s %-24s %-10s %s"
        % ("pidx", "모델", "gold", "기존 추출", "구제", "분류"))
    say("-" * 104)
    n_art = n_math = 0
    usable = {}
    for m in pairs:
        src = RES / m["src"]
        rows = json.loads(src.read_text(encoding="utf-8"))["rows"]
        r = next(x for x in rows if int(x["pidx"]) == m["pidx"] and x.get("kind") == "orig")
        for i in m["bad_idx"]:
            t = G.debpe(r["samples"][i]["text"])
            old = extract_answer(t)
            new, how = salvage(t)
            ok = G.same_answer(new, r["gold"])
            if ok:
                n_art += 1
                tag = "추출 결함 (실은 정답)"
            else:
                n_math += 1
                tag = "**수학 오류**"
                key = (m["model"], m["pidx"])
                usable.setdefault(key, dict(model=m["model"], pidx=m["pidx"],
                                            gold=r["gold"], src=m["src"],
                                            ok_idx=m["ok_idx"], bad_idx=[],
                                            wrong=[]))
                usable[key]["bad_idx"].append(i)
                usable[key]["wrong"].append(new)
            say("%-7d %-26s %-7s %-24s %-10s %s"
                % (m["pidx"], m["model"].split("/")[-1][:26], r["gold"],
                   str(old)[:22].replace("\n", " "), str(new)[:8], tag))
    say()
    say("오답으로 집계된 샘플 %d개 = **추출 결함 %d** + **수학 오류 %d**"
        % (n_art + n_math, n_art, n_math))
    say()
    say("## 설계에 쓸 수 있는 문제")
    say()
    say("%-7s %-28s %-8s %6s %6s %s" % ("pidx", "모델", "gold", "정답", "오답", "오답이 낸 답"))
    say("-" * 92)
    for k in sorted(usable, key=lambda z: (z[0], z[1])):
        u = usable[k]
        say("%-7d %-28s %-8s %6d %6d %s"
            % (u["pidx"], u["model"].split("/")[-1][:28], u["gold"],
               len(u["ok_idx"]), len(u["bad_idx"]), u["wrong"]))
    say()
    say("**수학 오류가 있는 문제 %d개** (모델별: %s)"
        % (len(usable), {m.split("/")[-1]: sum(1 for k in usable if k[0] == m)
                         for m in {k[0] for k in usable}}))
    say()

    say("## 판정")
    say()
    if len(usable) < 8:
        say("**사전등록한 착수 기준(혼합 문제 >= 8) 미달 — 이 설계는 기존 데이터로 착수 불가.**")
    else:
        say("착수 기준 통과. 다만 아래 한계를 먼저 읽어야 한다.")
    say()
    say("## 왜 이렇게 적은가 — 두 겹의 구조적 이유")
    say()
    say("1. **선별이 갈리는 문제를 걸러냈다.** 라벨 생성이 `base_acc >= 0.5` 만 채택했고")
    say("   (개정 #37-1) 실측 분포가 1.0 에 몰려 있다. '같은 문제에서 정답·오답이 갈리는' 문제는")
    say("   정의상 base_acc 가 중간인 문제이므로 **선별이 이미 줄여 놓은 쪽**이다.")
    say("2. **'오답' 의 상당수가 수학 오류가 아니다.** 위 표의 추출 결함이 그것이고, 이것은")
    say("   라벨 자체(`base_acc`·`max_drop`)에도 들어갔다 — CLAUDE.md #TEMP-SENS 가 Olmo T=1.0")
    say("   에서 5.0%% 로 쟀던 그 결함이다. 여기서는 '갈리는 문제' 에 집중돼 나타난다.")
    say()
    say("## 부수 발견 (라벨 품질)")
    say()
    say("추출 결함 %d건은 **정답인 샘플을 오답으로 집계**했다. 그 샘플이 들어간 문제의" % n_art)
    say("`base_acc` 는 과소평가돼 있고, `max_drop = base_acc − min(var_acc)` 의 좌변이 낮아지면")
    say("라벨이 robust 쪽으로 밀린다. 즉 이 결함은 라벨을 **spurious 쪽이 아니라 robust 쪽으로**")
    say("치우치게 한다. 영향 범위는 이 혼합 문제들에 한정해 측정한 것이고 전체 라벨에 대한")
    say("추정은 아니다 — 전수로 재려면 모든 샘플 텍스트가 필요하고 옛 실행에는 없다.")

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    (RES / "wp_usable.json").write_text(
        json.dumps(list(usable.values()), ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n[기록] %s" % OUT)
    print("[기록] %s" % (RES / "wp_usable.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
