"""#TEMP-SENS 결론 재검 — '디코딩만 바꿔 라벨 40% 바뀐다' 가 추출 결함과 섞여 있나.

#TEMP-SENS(2026-10-12)는 Olmo 20문제를 T=0.6 -> T=1.0 으로만 바꿔 다시 라벨링하고
**라벨 8/20(40%)이 바뀌었다**고 기록했다. 그런데 이번 감사에서 **파서만 고쳐도**
T=1.0 라벨이 **8/20** 바뀐다(샘플 단위 구제 65/592 = 11.0%). 크기가 같다.

그래서 세 라벨을 맞댄다 (전부 같은 20문제):
  A  T=0.6 라벨 (기존 파서)  — `Olmo-3-7B-Think_own_k8.npz` 의 y. **텍스트가 없어 재채점 불가**
  B  T=1.0 라벨 (기존 파서)  — #TEMP-SENS 가 보고한 그 라벨
  C  T=1.0 라벨 (**수정 파서**) — 이번 감사가 다시 만든 라벨

#TEMP-SENS 가 보고한 것은 A vs B 다. 추출 결함을 걷어낸 비교는 A vs C 다.
  A vs C 의 불일치가 A vs B 보다 **작으면** -> 보고된 40% 의 일부는 디코딩 효과가 아니라
  **추출 결함**이었다. 같거나 크면 디코딩 효과가 그대로 남는다.

**한계**: A 쪽은 텍스트가 없어 수정 파서를 적용할 수 없다. 즉 A vs C 는 '기존 파서로 만든
T=0.6' 과 '수정 파서로 만든 T=1.0' 의 비교이고, **파서가 한쪽에만 적용된 비대칭 비교**다.
A 쪽에도 같은 결함이 있었다면(Olmo 이므로 그럴 가능성이 높다) 참값은 이 둘 사이에 있다.
그 비대칭을 없앨 방법은 없다 — T=0.6 실행이 원문을 버렸다.

실행: .venv/Scripts/python.exe audit/extract_defect/tempsens_recheck.py
출력: audit/extract_defect/tempsens_recheck.txt
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "kaggle"))
AUD = Path(__file__).resolve().parent
RES = ROOT / "experiments/results"

import genlab_v2 as G                                      # noqa: E402
from solve_common import extract_answer as RAW             # noqa: E402

LO, HI = 0.10, 0.25
POD = "i6hxd8z437eas4"
STEM = "Olmo-3-7B-Think_off40_v2"


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def as_int(x):
    try:
        return int(str(x).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def fixed(t):
    a = RAW(t)
    if as_int(a) is not None:
        return a
    h = G.BOXED_INT.findall(t)
    return h[-1] if h else None


def labels(byk, gold, k, parser):
    G.extract_answer = parser
    base = G.acc_of([(s["text"], s["fin"]) for s in byk["orig"]], gold, k)[0]
    var = {kk: G.acc_of([(s["text"], s["fin"]) for s in ss], gold, k)[0]
           for kk, ss in byk.items() if kk != "orig"}
    if not var:
        return None, None
    md = base - min(var.values())
    return md, (True if md <= LO else (False if md >= HI else None))


def main():
    L = []

    def say(s=""):
        print(s, flush=True)
        L.append(s)

    say("#TEMP-SENS 재검 — 보고된 '디코딩 효과 40%' 에 추출 결함이 섞였나")
    say("=" * 100)
    say()

    #  T=1.0 샘플 텍스트
    tx, gold = {}, {}
    for suf in ("_screen_texts.json", "_var_texts.json"):
        d = json.loads((RES / "runpod/labelgen32k" / POD / "out" / (STEM + suf)).read_text("utf-8"))
        for r in d["rows"]:
            tx.setdefault(int(r["pidx"]), {})[r.get("kind", "orig")] = r["samples"]
            gold[int(r["pidx"])] = r["gold"]

    #  T=0.6 라벨 — 특징 npz 에만 남아 있다 (라벨 JSON 미회수, CLAUDE.md 기록)
    z = np.load(RES / "probe/Olmo-3-7B-Think_own_k8.npz", allow_pickle=True)
    base_txt = {norm(t): int(y) for t, y in zip(z["problems"], np.asarray(z["y"]).astype(int))}
    #  T=1.0 실행의 문제 텍스트는 라벨 JSON 에서 가져온다
    lab = json.loads((RES / "runpod/labelgen32k" / POD / "out" / (STEM + "_labels.json"))
                     .read_text("utf-8"))
    p2t = {int(r["pidx"]): norm(r["problem"]) for r in lab
           if isinstance(r, dict) and "problem" in r}

    say("## 세 라벨 (같은 20문제)")
    say()
    say("%-7s %-7s %-26s %-26s %s" % ("pidx", "gold", "A  T=0.6 (기존파서)",
                                      "B  T=1.0 (기존파서)", "C  T=1.0 (**수정파서**)"))
    say("-" * 100)
    AB = AC = BC = n = 0
    rows = []
    for pid in sorted(tx):
        if "orig" not in tx[pid]:
            continue
        t = p2t.get(pid)
        a = base_txt.get(norm(t)) if t else None
        k = len(tx[pid]["orig"])
        mdB, b = labels(tx[pid], gold[pid], k, RAW)
        mdC, c = labels(tx[pid], gold[pid], k, fixed)
        if mdB is None:
            continue
        A = (None if a is None else bool(a))
        n += 1
        rows.append((pid, gold[pid], A, b, c, mdB, mdC))
        if A is not None:
            AB += int(A is not b)
            AC += int(A is not c)
        BC += int(b is not c)
        say("%-7d %-7s %-26s %-26s %s"
            % (pid, gold[pid], str(A), "%s (md %+.3f)" % (b, mdB),
               "%s (md %+.3f)%s" % (c, mdC, "  <- 바뀜" if b is not c else "")))
    say()
    cmp_n = sum(1 for r in rows if r[2] is not None)
    say("## 불일치 수 (분모 = A 가 있는 문제 %d개 · B vs C 는 %d개)" % (cmp_n, n))
    say()
    say("  A vs B  (#TEMP-SENS 가 보고한 비교)          **%d/%d = %.0f%%**"
        % (AB, cmp_n, 100.0 * AB / max(1, cmp_n)))
    say("  A vs C  (추출 결함을 T=1.0 쪽에서 걷어낸 비교) **%d/%d = %.0f%%**"
        % (AC, cmp_n, 100.0 * AC / max(1, cmp_n)))
    say("  B vs C  (파서만 바꾼 효과)                   **%d/%d = %.0f%%**"
        % (BC, n, 100.0 * BC / max(1, n)))
    say()
    if AC < AB:
        say("-> **보고된 디코딩 효과의 일부는 추출 결함이었다.** 파서를 고치면 T=1.0 라벨이")
        say("   T=0.6 라벨에 %d건 더 가까워진다(%d -> %d)." % (AB - AC, AB, AC))
    elif AC > AB:
        say("-> 파서를 고치면 오히려 더 멀어진다(%d -> %d). 디코딩 효과가 그대로 남고," % (AB, AC))
        say("   추출 결함이 **우연히 두 라벨을 비슷하게 만들고 있었다**는 뜻이다.")
    else:
        say("-> 불일치 수가 같다(%d). 겹치는 문제가 다를 수 있으므로 아래 표로 확인한다." % AB)
    say()
    say("## 한계 — 비대칭 비교다")
    say()
    say("A(T=0.6) 쪽은 원문이 없어 수정 파서를 적용할 수 없다. 즉 A vs C 는 '기존 파서로 만든")
    say("T=0.6' 대 '수정 파서로 만든 T=1.0' 이다. Olmo 는 이 결함률이 11~13% 이므로 A 쪽에도")
    say("같은 결함이 있었을 것이고, 그러면 참값은 A vs B 와 A vs C 사이에 있다.")
    say("**그 비대칭을 없앨 방법은 없다** — T=0.6 실행이 원문을 버렸다(상설 규칙 ① 이전).")
    say()
    say("## #TEMP-SENS 판정에 대한 영향")
    say()
    say("그 실험의 **사전등록 판정은 바뀌지 않는다**: 기준은 'spurious 비율이 2배(>=70%)' 와")
    say("'전환이 robust->spurious 우세' 였고 둘 다 미달이었다(35% -> 30% · b=3 c=4).")
    say("바뀌는 것은 **부수 관측**이다 — '디코딩만 바꿔도 라벨이 40% 바뀐다' 는 문장에")
    say("추출 결함이 섞여 있다. 그 문장은 CLAUDE.md 와 논문 초안의 라벨 재현성 근거로 쓰였다.")

    (AUD / "tempsens_recheck.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (AUD / "tempsens_recheck.json").write_text(json.dumps(dict(
        n=n, n_cmp=cmp_n, A_vs_B=AB, A_vs_C=AC, B_vs_C=BC,
        rows=[dict(pidx=r[0], gold=r[1], A=r[2], B=r[3], C=r[4],
                   md_B=r[5], md_C=r[6]) for r in rows]),
        ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n[기록] %s" % (AUD / "tempsens_recheck.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
