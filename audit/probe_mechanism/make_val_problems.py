"""검증 2단계(greedy 재생성)용 문제 파일을 만든다 — 라벨이 붙은 검증 문제만.

왜 필요한가
  라벨 생성 잡(`labelgen32k`)은 `--no-traj` 라 풀이 텍스트를 저장하지 않는다.
  프로브 특징은 **풀이 앞 2048 토큰 평균**이므로 라벨된 문제의 greedy 풀이를 다시 받아야 한다.
  발견셋 특징과 **글자 하나까지 같은 경로**여야 하므로 같은 `genprobe` 잡·같은
  `genlab_v2.chat()` 프롬프트를 쓴다(엔진만 vLLM, cap 32768, greedy k=1).

왜 greedy 인가 (한계를 같이 적는다)
  라벨을 만든 그 8샘플의 시드·상태를 저장하지 않았으므로 '첫 번째 샘플' 은 복구 불가다.
  재생성은 사실상 9번째 샘플이고, greedy(T=0)는 결정적이라 재현된다. 대가는
  **샘플 간 변동을 특징이 못 본다**는 것이다(#GEN-PROBE 에 적어 둔 그 비대칭).

라벨 출처 규칙은 `validate_0981.py` 와 **같게 유지한다**:
  * 벤치 실행(`*valbench*`)은 N=60 설계 밖이므로 제외
  * 같은 문제가 계통 실행 둘에 나오면 임의로 고르지 않고 **그 문제를 버린다**
  * 중간대역(label=None)은 라벨이 아니므로 제외 — greedy 를 돌릴 필요가 없다
"""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path

AUD = Path(__file__).resolve().parent
ROOT = AUD.parents[1]
RES = ROOT / "experiments" / "results"
MODEL = "Skywork/Skywork-OR1-Math-7B"
BENCH_MARK = "valbench"
norm = lambda t: re.sub(r"\s+", " ", t).strip()          # noqa: E731


def main():
    #  **선정 파일을 인자로 받는다** (2026-11-20 #M5-REVAL). 기본값은 기존 AIME 검증 그대로라
    #  옛 호출은 글자 하나도 바뀌지 않는다. L5 재검증은 `--sel math5_reval_sel.json --out-suffix m5`.
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sel", default="validation_sel70.json")
    ap.add_argument("--out", default="experiments/runpod/val60_problems.json")
    a = ap.parse_args()
    sel = json.loads((AUD / a.sel).read_text(encoding="utf-8"))
    valid = {norm(t) for t in sel["problems"]}
    labs = sorted(
        glob.glob(str(RES / "runpod" / "labelgen32k" / "*" / "out" / "*_v2_labels.json"))
        #  **세 번째 경로** (2026-11-20): Vast 런처는 `results/vast/<job>/<iid>/out/` 에 쓴다.
        #  RunPod·Kaggle 둘만 넣어 뒀더니 새 라벨 21건을 조용히 0건으로 읽었다.
        + glob.glob(str(RES / "vast" / "labelgen32k" / "*" / "out" / "*_v2_labels.json"))
        + glob.glob(str(RES / "h10b" / "*" / "genlab" / "*_v2_labels.json")))

    rows, seen, dup, skipped_bench, mid = [], {}, [], 0, 0
    for p in labs:
        src = Path(p).parent.parent.name
        if BENCH_MARK in src:
            skipped_bench += 1
            continue
        for r in json.loads(Path(p).read_text(encoding="utf-8")):
            k = norm(r["problem"])
            if k not in valid:
                continue
            if k in seen:
                dup.append((r.get("pidx"), seen[k], src))
                continue
            seen[k] = src
            if r.get("label") is None:          # 중간대역 — 라벨이 아니다
                mid += 1
                continue
            rows.append({"pidx": int(r["pidx"]), "problem": r["problem"],
                         "gold": int(r["gold"])})

    rows.sort(key=lambda x: x["pidx"])
    out = ROOT / a.out
    out.write_text(json.dumps({MODEL: rows}, ensure_ascii=False, indent=1), encoding="utf-8")

    print("라벨 파일 %d개 읽음 (벤치 %d개 제외)" % (len(labs), skipped_bench))
    if dup:
        print("!! 계통 실행 간 중복 %d건 — 버렸다: %s" % (len(dup), dup[:6]))
    print("중간대역 제외 %d개" % mid)
    print("greedy 재생성 대상 **%d문제** · pidx %s"
          % (len(rows), ",".join(str(r["pidx"]) for r in rows)))
    print("저장 %s" % out)
    #  **genprobe.json 의 files 에 들어 있어야 payload 에 실린다**
    spec = json.loads((ROOT / "experiments/runpod/jobs/genprobe.json").read_text(encoding="utf-8"))
    rel = "experiments/runpod/val60_problems.json"
    print("genprobe.json files 등록 여부: **%s**" % ("있음" if rel in spec["files"] else "없음 — 추가 필요"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
