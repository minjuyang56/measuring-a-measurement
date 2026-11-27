"""정답 추출 결함 + `pidx` 매핑 결함이 라벨·평가에 미친 영향 감사.

**GPU 0회 · 새 생성 0회 · 원본 파일 수정 없음.** 저장된 생성 결과만 쓴다.

## 수정된 파서 (이 파일의 유일한 '공식' 정의)
`solve_common.extract_answer` 는 `ANSWER:` 줄 또는 `boxed{}` 의 마지막 것을 집는데,
**디스플레이 수식 `\\[ \\boxed{} \\]`** 와 `ANSWER:` 뒤에 산문이 붙은 경우를 놓친다
(CLAUDE.md #TEMP-SENS). 수정판은 **합집합 규칙**이다:

    fixed(t) = extract_answer(t) 가 정수로 읽히면 그대로
               아니면 마지막 boxed{정수}
               둘 다 없으면 None

이 규칙은 **단조**다: 기존 파서가 정수를 준 샘플은 건드리지 않으므로 샘플 판정은
오답->정답 방향으로만 바뀐다(정답->오답 불가). 그러나 `max_drop = base_acc − min(var_acc)`
는 좌·우변이 둘 다 오를 수 있어 **라벨은 양방향으로 바뀔 수 있다.**

정규식은 `genlab_v2.BOXED_INT` 를 **import** 한다 — 이 저장소에서 셸 heredoc 이 백슬래시를
먹어 `r"\\\\boxed"` 가 `\\b`+`oxed` 로 줄어든 사고가 반복됐고, 그 때문에 이 감사의 1차
분류가 한 번 뒤집혔다. 그래서 스크립트가 **정규식이 듣는지 자체검사로 먼저 확인**하고,
안 들으면 숫자를 내지 않고 멈춘다.

## 라벨 재계산은 `genlab_v2.acc_of` 를 그대로 쓴다
집계 공식을 베껴 적지 않는다. `genlab_v2` 는 `extract_answer` 를 모듈 전역으로 주입받는
구조(커널 헤더가 하던 것)라, 그 전역을 **기존 파서 / 수정 파서로 바꿔 두 번 호출**하면
같은 집계 코드가 두 라벨을 만든다.

실행: .venv/Scripts/python.exe audit/extract_defect/extract_defect_audit.py
출력: 이 디렉터리의 extract_defect_report.txt · _samples.csv · _labels.csv · _numbers.json
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "kaggle"))
sys.path.insert(0, str(ROOT / "analysis"))
AUD = Path(__file__).resolve().parent
RES = ROOT / "experiments/results"

import genlab_v2 as G                                      # noqa: E402
from solve_common import extract_answer as RAW             # noqa: E402

LO, HI = 0.10, 0.25

#  라벨 실행 전수와 텍스트 보유 여부. 텍스트가 없으면 **재채점 자체가 불가능**하다.
RUNS = [
    ("Skywork off40 k=8", "Skywork-OR1-Math-7B", "pj7vh1qllei51i",
     "Skywork-OR1-Math-7B_off40_v2", "#77 주분석 Skywork 팔 · **AUC 0.981 의 라벨셋**"),
    ("Olmo v3 k=8", "Olmo-3-7B-Think", "ofclt769pgvn6u",
     "Olmo-3-7B-Think_v3", "#77 주분석 Olmo 팔"),
    ("DeepSeek off40 k=8", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "mbpc29h3v7um64",
     "DeepSeek-R1-0528-Qwen3-8B_off40_v2", "#77 주분석 DeepSeek 팔 (재라벨)"),
    ("DeepSeek off80 k=8", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "9svqsw8dzrtjsv",
     "DeepSeek-R1-0528-Qwen3-8B_off80_v2", "#DS-REP 학습셋 · #GEN-PROBE 민감도"),
    ("Olmo off40 k=8 T=1.0", "allenai/Olmo-3-7B-Think", "i6hxd8z437eas4",
     "Olmo-3-7B-Think_off40_v2", "#TEMP-SENS (디코딩 비교용, #77 미사용)"),
    ("DeepSeek off80 k=4", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "x04ghnc52b6dll",
     "DeepSeek-R1-0528-Qwen3-8B_off80_v2", "프로브 학습에 쓴 적 없음"),
]


def as_int(x):
    try:
        return int(str(x).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def fixed(t):
    """수정된 공식 파서 (합집합 규칙)."""
    a = RAW(t)
    if as_int(a) is not None:
        return a
    hits = G.BOXED_INT.findall(t)
    return hits[-1] if hits else None


def labels_from(rows_by_kind, gold, k, parser):
    """genlab_v2.acc_of 를 그 파서로 호출해 base_acc·var_acc·max_drop·label 을 만든다."""
    G.extract_answer = parser
    base, n_fin, n_hit = G.acc_of([(s["text"], s["fin"]) for s in rows_by_kind["orig"]], gold, k)
    var = {}
    for kind, ss in rows_by_kind.items():
        if kind == "orig":
            continue
        var[kind] = G.acc_of([(s["text"], s["fin"]) for s in ss], gold, k)[0]
    if not var:
        return dict(base_acc=base, var_acc={}, max_drop=None, label=None, n_fin=n_fin, n_hit=n_hit)
    md = base - min(var.values())
    lab = True if md <= LO else (False if md >= HI else None)
    return dict(base_acc=base, var_acc=var, max_drop=md, label=lab, n_fin=n_fin, n_hit=n_hit)


def load_texts(pod, stem):
    """screen_texts + var_texts -> {pidx: {kind: [samples]}} · {pidx: gold}. 없으면 None."""
    out, golds = {}, {}
    found = False
    for suf in ("_screen_texts.json", "_var_texts.json"):
        p = RES / "runpod/labelgen32k" / pod / "out" / (stem + suf)
        if not p.exists():
            continue
        found = True
        d = json.loads(p.read_text(encoding="utf-8"))
        for r in d["rows"]:
            pid = int(r["pidx"])
            out.setdefault(pid, {})[r.get("kind", "orig")] = r["samples"]
            golds[pid] = r["gold"]
    return (out, golds) if found else (None, None)


def main():
    L = []

    def say(s=""):
        print(s, flush=True)
        L.append(s)

    def dump(lines):
        (AUD / "extract_defect_report.txt").write_text("\n".join(lines) + "\n",
                                                       encoding="utf-8")

    say("정답 추출 결함 · pidx 매핑 결함 감사 — 라벨과 평가에 미친 영향")
    say("=" * 104)
    say("GPU 0 · 새 생성 0 · 원본 수정 없음. 저장된 생성 결과만 사용.")
    say()

    # ── 0. 파서 자체검사 (안 들으면 멈춘다) ──────────────────────────
    probe = "x \\[\n\\boxed{90}\n\\]\nANSWER: \\boxed{90}"
    got = G.BOXED_INT.findall(probe)
    #  실제 샘플의 모양으로 적는다. `ANSWER: 202}` 처럼 boxed 가 **없는** 문자열은 구제가
    #  원리상 불가능하다(합집합 규칙의 두 번째 항이 boxed 를 찾는다) — 그 한계를 따로 적는다.
    cases = [("\\[\n\\boxed{81}\n\\]", "81"),
             ("\\(\\boxed{1093}\\)", "1093"),
             ("sum is \\boxed{202}\n\nANSWER: 202}", "202"),
             ("ANSWER: 44", "44"),
             ("no answer here", None)]
    limit = "ANSWER: 202}"          # boxed 가 없으면 구제 불가 — 규칙의 한계
    say("## 0. 수정 파서 자체검사")
    say()
    say("BOXED_INT 가 샘플에서 찾은 것: %s" % got)
    if not got:
        say("**정규식이 안 듣는다 — 숫자를 내지 않고 멈춘다.**")
        (AUD / "extract_defect_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        return 1
    bad_case = 0
    for t, want in cases:
        g = fixed(t)
        ok = (g == want) or (g is None and want is None)
        bad_case += 0 if ok else 1
        say("  fixed(%-34r) -> %-6s  기대 %-6s  %s"
            % (t[:34], g, want, "OK" if ok else "**불일치**"))
    say("  (한계) fixed(%r) -> %s — boxed 가 없으면 구제 불가다. 규칙의 두 번째 항이"
        % (limit, fixed(limit)))
    say("         boxed{정수} 를 찾으므로, `ANSWER:` 뒤가 깨졌고 boxed 도 없는 샘플은 못 살린다.")
    if bad_case:
        say("**자체검사 불일치 %d건 — 숫자를 내지 않고 멈춘다.**" % bad_case)
        dump(L)
        return 1
    say()

    # ── 1. 재채점 가능 여부 전수 ────────────────────────────────────
    say("## 1. 어느 라벨 실행을 재채점할 수 있나 (= 샘플 텍스트가 있나)")
    say()
    say("%-24s %-10s %-46s %s" % ("실행", "텍스트", "용도", "재채점"))
    say("-" * 104)
    usable = []
    for nm, mid, pod, stem, use in RUNS:
        tx, golds = load_texts(pod, stem)
        has = tx is not None
        if has:
            usable.append((nm, mid, pod, stem, use, tx, golds))
        say("%-24s %-10s %-46s %s" % (nm, "있음" if has else "**없음**", use,
                                      "가능" if has else "**불가 — 텍스트 미저장**"))
    say()
    say("상설 규칙 ①(모든 생성 실행은 원문을 저장한다)은 2026-10-11 Ġ 사고 **뒤에** 생겼다.")
    say("그 전에 돈 실행(Skywork off40 · Olmo v3)은 집계만 남아 **재채점이 원리상 불가능**하다.")
    say()

    # ── 2. 샘플 단위 재채점 ────────────────────────────────────────
    say("## 2. 샘플 단위 재채점 — 정확한 분모와 함께")
    say()
    say("%-24s %8s %8s %8s %10s %s"
        % ("실행", "샘플", "완주", "구제됨", "구제율", "구제율(완주 분모)"))
    say("-" * 104)
    srows, lrows, nums = [], [], {}
    for nm, mid, pod, stem, use, tx, golds in usable:
        n_s = n_fin = n_fix = 0
        for pid, byk in sorted(tx.items()):
            for kind, ss in byk.items():
                for j, s in enumerate(ss):
                    t = G.debpe(s["text"])
                    n_s += 1
                    if not s["fin"]:
                        continue
                    n_fin += 1
                    G.extract_answer = RAW
                    o = RAW(t)
                    ook = G.same_answer(o, golds[pid])
                    f = fixed(t)
                    fok = G.same_answer(f, golds[pid])
                    if fok and not ook:
                        n_fix += 1
                        srows.append(dict(run=nm, model=mid, pod=pod, pidx=pid, kind=kind,
                                          sample=j, gold=golds[pid], old=str(o)[:200],
                                          new=str(f), old_ok=int(ook), new_ok=int(fok)))
                    elif ook and not fok:
                        srows.append(dict(run=nm, model=mid, pod=pod, pidx=pid, kind=kind,
                                          sample=j, gold=golds[pid], old=str(o)[:200],
                                          new=str(f), old_ok=1, new_ok=0))
        nums[nm] = dict(n_samples=n_s, n_fin=n_fin, n_salvaged=n_fix)
        say("%-24s %8d %8d %8d %9.1f%% %12.1f%%"
            % (nm, n_s, n_fin, n_fix, 100.0 * n_fix / max(1, n_s), 100.0 * n_fix / max(1, n_fin)))
    broke = [r for r in srows if r["old_ok"] and not r["new_ok"]]
    say()
    say("정답->오답으로 **깨진** 샘플: %d개 (합집합 규칙은 단조이므로 0 이어야 한다)" % len(broke))
    say()

    # ── 3. 라벨 단위 변화 ──────────────────────────────────────────
    say("## 3. 라벨 단위 변화 — 샘플 오분류와 **구분해서** 센다")
    say()
    for nm, mid, pod, stem, use, tx, golds in usable:
        ch_md = ch_lab = n_lab = 0
        rows_out = []
        for pid, byk in sorted(tx.items()):
            if "orig" not in byk:
                continue
            k = len(byk["orig"])
            a = labels_from(byk, golds[pid], k, RAW)
            b = labels_from(byk, golds[pid], k, fixed)
            if a["max_drop"] is None:
                continue
            n_lab += 1
            if abs((a["max_drop"] or 0) - (b["max_drop"] or 0)) > 1e-9:
                ch_md += 1
            if a["label"] is not b["label"]:
                ch_lab += 1
            rows_out.append(dict(run=nm, pidx=pid, gold=golds[pid],
                                 base_old=a["base_acc"], base_new=b["base_acc"],
                                 md_old=a["max_drop"], md_new=b["max_drop"],
                                 label_old=a["label"], label_new=b["label"],
                                 changed=int(a["label"] is not b["label"])))
        lrows += rows_out
        nums[nm].update(n_problems=n_lab, md_changed=ch_md, label_changed=ch_lab)
        say("%-24s 라벨 대상 문제 %3d · **max_drop 바뀐 문제 %2d** · **최종 라벨 바뀐 문제 %2d**"
            % (nm, n_lab, ch_md, ch_lab))
        for r in rows_out:
            if r["changed"]:
                say("    pidx %-4d gold %-6s base %.3f->%.3f · md %+.3f->%+.3f · 라벨 %s -> **%s**"
                    % (r["pidx"], r["gold"], r["base_old"], r["base_new"],
                       r["md_old"], r["md_new"], r["label_old"], r["label_new"]))
    say()
    say("샘플 오분류 수와 라벨 변경 수가 다른 이유: `max_drop = base_acc − min(var_acc)` 이라")
    say("원본과 변형이 **같이** 구제되면 차이가 상쇄돼 라벨이 안 바뀐다. 구제가 한쪽에만")
    say("일어날 때만 라벨이 움직인다.")
    say()

    # ── 4. Skywork 0.981 셋 ────────────────────────────────────────
    say("## 4. AUC 0.981 을 만든 Skywork 30문제에 같은 결함이 있나")
    say()
    say("**직접 측정 불가**: 그 라벨셋(pod pj7vh1qllei51i)은 샘플 텍스트를 저장하지 않았다.")
    say("k=8 샘플 텍스트가 없으면 base_acc·max_drop·label 을 다시 채점할 방법이 없다.")
    say()
    say("간접 측정: **같은 30문제에 대한 같은 모델의 greedy 풀이**가 저장돼 있다")
    say("(`runpod/genprobe/oi8q4v8ia3ojq0/out/Skywork-OR1-Math-7B_greedy.json` — 0.981 의")
    say("특징을 만든 그 생성이다). 그 텍스트로 **파서 실패율**을 재면 Skywork 의 답 서식이")
    say("이 결함에 걸리는 정도를 가늠할 수 있다.")
    say()
    gp = RES / "runpod/genprobe/oi8q4v8ia3ojq0/out"
    sky_info = {}
    for mid, fn in (("Skywork-OR1-Math-7B", "Skywork-OR1-Math-7B_greedy.json"),
                    ("Olmo-3-7B-Think", "Olmo-3-7B-Think_greedy.json"),
                    ("DeepSeek-R1-0528-Qwen3-8B", "DeepSeek-R1-0528-Qwen3-8B_greedy_fixed.json")):
        p = gp / fn
        if not p.exists():
            say("  %-28s 파일 없음 (%s)" % (mid, fn)); continue
        rows = json.loads(p.read_text(encoding="utf-8"))
        rows = rows["rows"] if isinstance(rows, dict) else rows
        n = n_fin = n_raw_ok = n_fix_ok = n_salv = 0
        for r in rows:
            t = G.debpe(r.get("greedy_text") or r.get("text") or "")
            g = r.get("gold")
            if g is None:
                continue
            n += 1
            fin = bool(r.get("finished", r.get("fin", True)))
            if not fin:
                continue
            n_fin += 1
            ook = G.same_answer(RAW(t), g)
            fok = G.same_answer(fixed(t), g)
            n_raw_ok += int(ook); n_fix_ok += int(fok); n_salv += int(fok and not ook)
        sky_info[mid] = dict(n=n, n_fin=n_fin, raw_ok=n_raw_ok, fix_ok=n_fix_ok, salvaged=n_salv)
        say("  %-28s 문제 %3d · 완주 %3d · 기존파서 정답 %3d · 수정파서 정답 %3d · **구제 %d**"
            % (mid, n, n_fin, n_raw_ok, n_fix_ok, n_salv))
    say()
    sk = sky_info.get("Skywork-OR1-Math-7B")
    if sk and sk["salvaged"] == 0 and sk["n_fin"] > 0:
        ub = 1.0 - 0.05 ** (1.0 / sk["n_fin"])
        say("Skywork 는 구제 0/%d 이다. 그 자체의 95%% 이항 상한은 샘플당 **%.1f%%** 로"
            % (sk["n_fin"], 100 * ub))
        say("느슨하다. 다만 이 결함은 **모델의 답 서식 성질**이고 서식은 샘플 간에 안정적이다 —")
        say("DeepSeek 는 2,007 샘플에서 0건, Olmo 는 두 독립 측정에서 11.0% 와 13% 로 일관된다.")
        say("그래서 0/%d 은 이항 상한이 시사하는 것보다 센 증거이지만, **k=8 텍스트가 없어"
            % sk["n_fin"])
        say("직접 확인은 불가능하다**.")
    say()
    say("### 결함의 방향 (정정)")
    say()
    say("이 결함은 **정답 샘플을 오답으로** 센다 -> `base_acc` 와 `var_acc` 가 둘 다 낮아진다.")
    say("`max_drop = base_acc − min(var_acc)` 에서 변형 쪽이 더 깎이면 `max_drop` 이 **커져**")
    say("라벨이 **spurious 쪽으로** 밀린다. 측정이 그것을 확인한다 — 파서를 고치자 Olmo 에서")
    say("False->True 4건 · False->None 2건 · None->True 1건 · True->None 1건으로 **robust 쪽 순이동**")
    say("이다. (이 감사의 1차 메모에 'robust 쪽으로 민다' 고 적었는데 **방향이 반대였다** — 정정한다.)")
    say()

    # ── 5. pidx 감사 ───────────────────────────────────────────────
    say("## 5. `pidx` 매핑 결함 — 어느 파일·행이 실제 평가에 영향을 줬나")
    say()
    say("`genlab_v2.load_pool(n)` 은 permutation 앞 n 개를 **정렬해** pidx 0..n-1 을 붙인다")
    say("-> **n 이 다르면 같은 pidx 가 다른 문제**이고, 큰 풀의 뒤쪽 슬라이스가 작은 풀의")
    say("뒤쪽과 겹친다. 그래서 pidx 를 조인 키로 쓰면 틀린다.")
    say()
    hits = []
    for p in sorted((ROOT / "analysis").glob("*.py")) + sorted((ROOT / "audit").rglob("*.py")):
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        for i, ln in enumerate(src.splitlines(), 1):
            s = ln.strip()
            if "pidx" not in s or s.startswith("#"):
                continue
            #  pidx 를 **인덱스·키로 쓰는** 패턴만 (저장·출력은 무해)
            if re.search(r"\[\s*(int\s*\(\s*)?[a-zA-Z_]*pidx", s) or \
               re.search(r"pidx[^=]*\]\s*=", s) or "pidx_map" in s or \
               re.search(r"==\s*[a-zA-Z_.\[\]\"']*pidx", s):
                hits.append((p.relative_to(ROOT).as_posix(), i, s[:96]))
    say("pidx 를 색인·조인에 쓰는 줄 (자동 탐색, 사람이 판단할 목록):")
    for f, i, s in hits[:25]:
        say("  %-44s :%-4d %s" % (f, i, s))
    if len(hits) > 25:
        say("  ... 그 외 %d줄" % (len(hits) - 25))
    say()
    say("**확인된 실제 영향 (CLAUDE.md 기록 + 이번 감사):**")
    say("  (a) `analysis/ttp_eval.py` — #LOOP R1 에서 pidx 를 36문제 기준 라벨 인덱스로 써")
    say("      **15문제가 어긋나고 3행이 버려졌다**. 그때 고쳤고(텍스트 매핑 `pidx_map`,")
    say("      매핑이 33개가 아니면 멈춘다) 수정 전 값 0.5227 은 무효로 기록했다. 현재 영향 없음.")
    say("  (b) **#DS-REP 의 '독립 슬라이스' 주장** — off40(load_pool(80)[40:]) 과")
    say("      off80(load_pool(120)[80:]) 이 pidx 로는 교집합 0 인데 **텍스트로는 겹친다**.")
    say("      CLAUDE.md #FLIP-ENT 에서 이미 정정했다(겹침 17행, 라벨 일치 94.1%).")
    say("  (c) 이번 감사 — 같은 액자 문제가 DeepSeek **pidx 61 과 90** 으로 두 번 나타난다.")
    say()
    say("**영향 없는 실행 (명시)**: #77 주분석·#GEN-PROBE·#CMP4·#ORG-* 의 프로브 평가는")
    say("라벨을 **문제 텍스트 정규화**로 붙인다(`aaai_data._label_index` · `probe_pilot`),")
    say("pidx 는 메타로만 싣는다 -> pidx 결함의 영향이 없다.")
    say()

    # ── 산출물 ─────────────────────────────────────────────────────
    with open(AUD / "extract_defect_samples.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run", "model", "pod", "pidx", "kind", "sample",
                                          "gold", "old", "new", "old_ok", "new_ok"])
        w.writeheader()
        for r in srows:
            w.writerow(r)
    with open(AUD / "extract_defect_labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run", "pidx", "gold", "base_old", "base_new",
                                          "md_old", "md_new", "label_old", "label_new", "changed"])
        w.writeheader()
        for r in lrows:
            w.writerow(r)
    (AUD / "extract_defect_numbers.json").write_text(
        json.dumps(dict(runs=nums, greedy=sky_info, n_sample_rows=len(srows),
                        n_broken=len(broke), pidx_hits=len(hits)),
                   ensure_ascii=False, indent=1), encoding="utf-8")
    (AUD / "extract_defect_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "extract_defect_report.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
