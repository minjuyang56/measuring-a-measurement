"""생성 실행 로그에서 **고정비와 변동비를 분리**한다. CPU 전용 · $0.

왜: 벤치 결과를 20배 해서 60문제 시간을 추정하면 틀린다. `pip install`·가중치 다운로드·
vLLM 엔진 로드는 **커널당 1회**인데 20배로 곱해지고, 반대로 변형 단가는 **채택된 문제 수**에만
비례하는데 전체 문제 수로 곱해진다. 그래서 셋으로 쪼갠다:

    커널 시간 = 고정비 + (문제수 × 선별단가) + (채택수 × 변형단가)
    커널당 문제수 = (세션상한 − 고정비) / (선별단가 + 채택률 × 변형단가)

로그에서 읽는 것:
  `[선별] {N}문제 × k={k} · {sec}s · {rate} tok/s`   -> 선별 총시간·처리율 (직접 찍혀 있다)
  `[변형] {M}건 × k={k} · {sec}s · {rate} tok/s`     -> 변형 총시간 (직접)
  vLLM `INFO MM-DD HH:MM:SS` 타임스탬프의 최초·최종  -> 전체 벽시계
  고정비 = 전체 − (선별 + 변형)                      -> **차감으로 구한다**(추정 아님)

실행: .venv/Scripts/python.exe audit/probe_mechanism/stage_times.py [로그...]
기본 동작: 과거 RunPod 로그로 **자기검증**(알려진 값과 맞는지)한 뒤 결과를 적는다.
출력: stage_times.txt · stage_times.json
"""
from __future__ import annotations

import datetime as _dt
import glob
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUD = Path(__file__).resolve().parent

RE_SCR = re.compile(r"\[선별\]\s*(\d+)문제\s*×\s*k=(\d+)\s*·\s*([\d.]+)s\s*·\s*([\d.]+)\s*tok/s")
RE_VAR = re.compile(r"\[변형\]\s*(\d+)건\s*×\s*k=(\d+)(?:\s*·\s*([\d.]+)s\s*·\s*([\d.]+)\s*tok/s)?")
RE_VAR2 = re.compile(r"\[변형\]\s*([\d.]+)s\s*·\s*([\d.]+)\s*tok/s")
RE_TS = re.compile(r"\b(\d\d)-(\d\d)\s+(\d\d):(\d\d):(\d\d)\b")
RE_ADOPT = re.compile(r"채택\s*(\d+)\s*/\s*(\d+)")
RE_LAB = re.compile(r"라벨\s*(\d+)건")


def parse(path: Path):
    txt = path.read_text(encoding="utf-8", errors="replace")
    d = {"file": path.as_posix(), "lines": txt.count("\n") + 1}

    m = RE_SCR.search(txt)
    if m:
        d["scr_n"], d["scr_k"] = int(m.group(1)), int(m.group(2))
        d["scr_s"], d["scr_rate"] = float(m.group(3)), float(m.group(4))

    vs, vn = None, None
    for m in RE_VAR.finditer(txt):
        vn = int(m.group(1))
        if m.group(3):
            vs = float(m.group(3))
    if vs is None:
        m2 = RE_VAR2.search(txt)
        if m2:
            vs = float(m2.group(1))
    if vn is not None:
        d["var_n"] = vn
    if vs is not None:
        d["var_s"] = vs

    ts = [_dt.datetime(2026, int(a), int(b), int(c), int(e), int(f))
          for a, b, c, e, f in RE_TS.findall(txt)]
    if len(ts) >= 2:
        d["wall_s"] = (max(ts) - min(ts)).total_seconds()

    m = RE_ADOPT.search(txt)
    if m:
        d["adopt"], d["adopt_of"] = int(m.group(1)), int(m.group(2))
    m = RE_LAB.search(txt)
    if m:
        d["labels"] = int(m.group(1))

    #  고정비 = 전체 − (선별 + 변형).  타임스탬프는 vLLM INFO 가 시작된 뒤부터이므로
    #  pip install 구간이 빠진다 -> **하한**이다. 그 사실을 같이 적는다.
    if "wall_s" in d:
        used = d.get("scr_s", 0.0) + d.get("var_s", 0.0)
        d["fixed_s_lower"] = max(0.0, d["wall_s"] - used)
    if d.get("scr_n"):
        d["scr_per_problem"] = d["scr_s"] / d["scr_n"]
    if d.get("var_n") and d.get("var_s"):
        d["var_per_item"] = d["var_s"] / d["var_n"]
        if d.get("adopt"):
            d["var_per_adopted"] = d["var_s"] / d["adopt"]
            d["items_per_problem"] = d["var_n"] / d["adopt"]
    return d


def main(argv):
    L, J = [], {}

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("생성 로그 단계별 시간 분리 — 고정비 vs 변동비")
    say("=" * 98)
    say("공식:  커널시간 = 고정비 + 문제수×선별단가 + 채택수×변형단가")
    say("       커널당 문제수 = (세션상한 − 고정비) / (선별단가 + 채택률×변형단가)")
    say("**20배 환산을 쓰지 않는 이유**: 고정비는 커널당 1회이고 변형단가는 채택수에만 비례한다.")
    say()

    paths = [Path(p) for p in argv[1:]] if len(argv) > 1 else []
    if not paths:
        paths = [Path(p) for p in sorted(glob.glob(
            str(ROOT / "experiments/results/runpod/labelgen32k/*/remote.log")))]
        say("인자 없음 -> 과거 RunPod 라벨생성 로그 %d개로 **파서 자기검증**" % len(paths))
        say()

    rows = []
    for p in paths:
        try:
            d = parse(p)
        except Exception as e:
            say("  파싱 실패 %s: %s" % (p.name, type(e).__name__))
            continue
        if "scr_s" not in d and "var_s" not in d:
            continue
        rows.append(d)

    say("%-16s %-7s %-9s %-9s %-9s %-10s %-9s %s"
        % ("pod", "문제", "선별s", "변형건", "변형s", "고정비>=", "선별/문제", "변형/건"))
    say("-" * 98)
    for d in rows:
        pod = Path(d["file"]).parent.name[:14]
        say("%-16s %-7s %-9s %-9s %-9s %-10s %-9s %s"
            % (pod,
               d.get("scr_n", "-"),
               "%.0f" % d["scr_s"] if "scr_s" in d else "-",
               d.get("var_n", "-"),
               "%.0f" % d["var_s"] if "var_s" in d else "-",
               "%.0f" % d["fixed_s_lower"] if "fixed_s_lower" in d else "-",
               "%.1f" % d["scr_per_problem"] if "scr_per_problem" in d else "-",
               "%.1f" % d["var_per_item"] if "var_per_item" in d else "-"))
    say()

    #  검증: CLAUDE.md 에 기록된 실측값과 맞는지 (기록을 베껴 적지 않고 로그에서 다시 뽑아 비교)
    say("## 파서 자기검증 — 기록된 실측값과 대조")
    say()
    known = {  # pod -> (선별s, 변형s)  : CLAUDE.md #DS-REP·#KCHK 에 적힌 값
        "1f7jul0dgk7o9s": (6336.0, 6458.0),
        "67elv2je7wzefw": (None, None),
        "luvw8yu3mkxsza": (None, 7096.0),
    }
    ok = bad = 0
    for d in rows:
        pod = Path(d["file"]).parent.name
        if pod not in known:
            continue
        ks, kv = known[pod]
        for nm, got, exp in (("선별", d.get("scr_s"), ks), ("변형", d.get("var_s"), kv)):
            if exp is None or got is None:
                continue
            good = abs(got - exp) <= 2.0
            ok, bad = ok + good, bad + (not good)
            say("  %-16s %s  로그 %.0fs vs 기록 %.0fs  %s"
                % (pod[:14], nm, got, exp, "OK" if good else "**불일치**"))
    say()
    say("  대조 %d건 · 일치 %d · 불일치 %d" % (ok + bad, ok, bad))
    if bad:
        say("  -> 파서가 틀렸다. 벤치에 쓰지 않는다.")
    else:
        say("  -> 파서는 로그에서 같은 수를 뽑는다. 벤치 로그에 그대로 쓴다.")
    say()

    say("## 캐글 세션 상한에 들어가는 문제 수 (고정비·단가를 넣으면 채워진다)")
    say()
    say("  캐글 GPU 세션 상한 **9h = 32,400s** (실측. 12h 는 CPU 커널 기준이라 쓰지 않는다)")
    say("  벤치가 끝나면 그 로그의 고정비·선별단가·변형단가로 아래를 계산한다:")
    say("    문제수 = (32400 − 고정비) / (선별단가 + 채택률 × 변형/문제)")
    say("  과거 실측 채택률: 83%(cap 16384 판별) · 65%(DS off80 k=8) · 67%(파일럿2)")

    J["rows"] = rows
    J["verify"] = {"n": ok + bad, "ok": ok, "bad": bad}
    (AUD / "stage_times.json").write_text(json.dumps(J, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    (AUD / "stage_times.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "stage_times.txt"))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
