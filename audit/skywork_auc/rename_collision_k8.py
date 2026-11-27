"""k=8 라벨 세 묶음에서 **rename 기호 충돌**을 센다 — spurious 라벨이 '취약성' 인가 '깨진 문제' 인가.

왜 이게 결정적인가: `probe_vs_perturbtype.txt` 가 보여준 대로 이 라벨은 사실상
**rename 단일 유형 라벨**에 가깝다(Skywork worst_kind 21/30 rename · spurious 4 중 3 ·
typos 는 0건). 그런데 `edit_rename` 에는 알려진 버그가 있다 (CLAUDE.md #H22 부수 발견):

    `\\frac{kc+l}{mc+n}` 에서 `mc` 의 `m` 은 두 글자로 붙어 안 바뀌고 홀로 선 `n` 이 `m` 으로
    바뀐다 -> `mc+m` 으로 **서로 다른 두 기호가 뭉친다**. 정답 보존 섭동이 아니라 **깨진 문제**다.

그 충돌이 spurious 를 결정한 rename 에 들어 있으면 그 라벨은 '모델이 취약하다' 가 아니라
'문제가 깨졌다' 를 뜻한다. 기존 측정은 **k=4 병합 88건**에 대해서만 했고(1건 발견),
#77 주분석이 쓴 **k=8 묶음에는 돌린 적이 없다.**

검출기는 `analysis/rename_collision.collisions` 를 **import** 한다 — 정규식을 다시 적지 않는다
(구간을 뭉쳐 세면 0건으로 오판한다. 그 실수가 첫 집계에서 실제로 났다).

실행: .venv/Scripts/python.exe audit/skywork_auc/rename_collision_k8.py
출력: audit/skywork_auc/rename_collision_k8.txt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
AUD = Path(__file__).resolve().parent
RES = ROOT / "experiments/results"

from rename_collision import collisions          # noqa: E402

PANELS = [
    ("Skywork", "runpod/labelgen32k/pj7vh1qllei51i/out/Skywork-OR1-Math-7B_off40_v2_labels.json"),
    ("Olmo", "runpod/labelgen32k/ofclt769pgvn6u/out/Olmo-3-7B-Think_v3_labels.json"),
    ("DeepSeek", "runpod/labelgen32k/mbpc29h3v7um64/out/DeepSeek-R1-0528-Qwen3-8B_off40_v2_labels.json"),
]


def main():
    L, blob = [], {}

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    say("rename 기호 충돌 — k=8 라벨 묶음 (#77 주분석이 쓴 그 라벨)")
    say("=" * 96)
    say()
    say("검출기: `analysis/rename_collision.collisions` 를 import. 충돌 = 수식 구간 안에서")
    say("홀로 선 글자 L 이 L->M 로 바뀌는데 M 이 그 구간에 **붙은 형태로 이미 있는** 경우.")
    say()
    #  자체검사 — 알려진 예시에서 검출기가 듣는지 먼저 본다
    probe = "$\\frac{kc+l}{mc+n}$"
    got = collisions(probe)
    say("자체검사 collisions(%r) -> %s" % (probe, got if got else "**검출 0 — 검출기가 안 듣는다**"))
    if not got:
        say("검출기가 알려진 예시를 못 잡는다. 숫자를 내지 않고 멈춘다.")
        (AUD / "rename_collision_k8.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        return 1
    say()

    say("%-11s %7s %9s %9s %12s %s"
        % ("묶음", "라벨", "spurious", "충돌 행", "충돌∩spur", "충돌이면서 rename 이 라벨 결정"))
    say("-" * 96)
    for alias, rel in PANELS:
        p = RES / rel
        if not p.exists():
            say("%-11s 파일 없음" % alias); continue
        rows = json.loads(p.read_text(encoding="utf-8"))
        lab = [r for r in rows if isinstance(r, dict) and isinstance(r.get("label"), bool)]
        sp = [r for r in lab if not r["label"]]
        hit = [r for r in lab if collisions(r["problem"])]
        hit_sp = [r for r in hit if not r["label"]]
        hit_decided = [r for r in hit_sp if r.get("worst_kind") == "rename"]
        blob[alias] = dict(n_label=len(lab), n_spur=len(sp), n_collide=len(hit),
                           n_collide_spur=len(hit_sp), n_collide_rename=len(hit_decided),
                           pidx_collide_spur=[int(r["pidx"]) for r in hit_sp])
        say("%-11s %7d %9d %9d %12d %s"
            % (alias, len(lab), len(sp), len(hit), len(hit_sp), len(hit_decided)))
        for r in hit_sp:
            say("    pidx %-5d max_drop %-7.3f worst_kind %-9s 충돌 %s"
                % (int(r["pidx"]), float(r["max_drop"]), str(r.get("worst_kind")),
                   collisions(r["problem"])[:2]))
    say()
    say("## 읽는 법")
    say()
    say("* 충돌이 **spurious 이고 rename 이 라벨을 결정한** 행에 있으면 그 라벨은 '모델이")
    say("  취약하다' 가 아니라 **'변형이 문제를 깨뜨렸다'** 를 뜻한다 -> 그 행은 신뢰 불가다.")
    say("* 충돌이 robust 행에 있으면 영향이 작다(그 변형이 라벨을 정하지 않았다).")
    say("* 검출기는 **보수적이지 않다** — 충돌을 만드는 치환이 실제로 일어났는지(그 구간에서")
    say("  그 글자가 치환 후보로 뽑혔는지)까지는 보지 않는다. 즉 **상한**이다.")
    say("* 반대로 **놓치는 것**도 있다: `variants_official.edit_rename` 의 실제 난수 시드별")
    say("  선택을 재현하지 않으므로, 이 검출기가 0 이어도 다른 종류의 정답 미보존(예: 지수·")
    say("  첨자 치환)은 배제되지 않는다.")

    (AUD / "rename_collision_k8.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (AUD / "rename_collision_k8.json").write_text(json.dumps(blob, ensure_ascii=False, indent=1),
                                                  encoding="utf-8")
    print("\n[기록] %s" % (AUD / "rename_collision_k8.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
