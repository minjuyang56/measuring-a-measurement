"""RunPod 재고 전수 조회 — Secure/Community · 전 리전 · H100·A100·L40S·RTX 6000 계열.

왜: 런처가 `cloud_type="ALL"` 로만 부르고 **리전을 지정하지 않는다**. 특정 DC 에만 재고가
있으면 그걸 못 집는다. 그래서 GPU×클라우드×DC 를 **직접** 조회한다.

**API 키는 찍지 않는다.** `launch.api_key()` 로만 읽는다.

실행: .venv/Scripts/python.exe audit/probe_mechanism/gpu_stock.py
출력: gpu_stock.txt · gpu_stock.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUD = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments" / "runpod"))

WANT = ["H100", "A100", "L40S", "6000 Ada", "A6000", "A40"]
#  N=60 실험의 작업 시간 (실측 유도): 선별 60x31.5s + 변형 45x113s + greedy 45x24s
WORK_H = (60 * 31.5 + 45 * 113.0 + 45 * 24.0) / 3600.0 + 0.15


def main():
    L, J = [], {}

    def say(x=""):
        print(x, flush=True)
        L.append(x)

    import launch
    key, src = launch.api_key()
    if not key:
        say("RUNPOD_API_KEY 없음 — 조회 불가")
        (AUD / "gpu_stock.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        return 1
    import runpod
    runpod.api_key = key
    say("RunPod 재고 전수 조회 (키 출처 %s · 길이 %d · 값은 찍지 않는다)" % (src, len(key)))
    say("=" * 96)
    say("N=60 실험 작업 시간 추정 **%.2fh** (실측 단가에서 유도)" % WORK_H)
    say()

    #  1) DC 목록
    dcs = []
    try:
        r = runpod.api.graphql.run_graphql_query("{ dataCenters { id name location listed } }")
        dcs = r["data"]["dataCenters"]
        say("데이터센터 **%d개**: %s" % (len(dcs), ", ".join(d["id"] for d in dcs)))
    except Exception as e:
        say("DC 목록 조회 실패(%s) — DC 지정 없이 진행" % type(e).__name__)
    say()

    #  2) GPU 타입별 재고·가격 (lowestPrice 에 stockStatus 가 들어온다)
    say("## GPU 타입별 재고 (lowestPrice.stockStatus)")
    say()
    listing = runpod.get_gpus()
    cands = [g for g in listing
             if any(w.lower() in f"{g.get('displayName','')} {g.get('id','')}".lower()
                    for w in WANT)]
    say("%-30s %-7s %-10s %-10s %-12s %s"
        % ("GPU", "메모리", "secure$/h", "comm$/h", "재고", "N=60 비용(싼쪽)"))
    say("-" * 96)
    rows = []
    q = ("query GpuTypes($input: GpuLowestPriceInput) { gpuTypes { id displayName memoryInGb "
         "secureCloud communityCloud lowestPrice(input: $input) { minimumBidPrice "
         "uninterruptablePrice stockStatus } } }")
    try:
        res = runpod.api.graphql.run_graphql_query(
            {"query": q, "variables": {"input": {"gpuCount": 1}}})
        gts = {g["id"]: g for g in res["data"]["gpuTypes"]}
    except Exception as e:
        say("상세 조회 실패(%s) — get_gpu 로 폴백" % type(e).__name__)
        gts = {}
    for g in sorted(cands, key=lambda x: int(x.get("memoryInGb") or 0)):
        gid = g["id"]
        d = gts.get(gid)
        if d is None:
            try:
                d = runpod.get_gpu(gid) or {}
            except Exception:
                d = {}
        lp = (d.get("lowestPrice") or {}) if isinstance(d, dict) else {}
        sec = d.get("securePrice") or lp.get("uninterruptablePrice")
        com = d.get("communityPrice") or lp.get("minimumBidPrice")
        stock = lp.get("stockStatus")
        cheap = min([p for p in (sec, com) if p], default=None)
        say("%-30s %-7s %-10s %-10s %-12s %s"
            % (str(d.get("displayName") or g.get("displayName"))[:30],
               "%sGB" % (d.get("memoryInGb") or g.get("memoryInGb")),
               "%.3f" % sec if sec else "-", "%.3f" % com if com else "-",
               str(stock), "$%.2f" % (cheap * WORK_H) if cheap else "-"))
        rows.append(dict(id=gid, name=str(d.get("displayName") or g.get("displayName")),
                         mem=int(d.get("memoryInGb") or g.get("memoryInGb") or 0),
                         secure=sec, community=com, stock=stock,
                         secure_cloud=d.get("secureCloud"),
                         community_cloud=d.get("communityCloud"),
                         cost_n60=(cheap * WORK_H) if cheap else None))
    say()
    avail = [r for r in rows if r["stock"] and str(r["stock"]).lower() not in ("none", "null")]
    say("재고 상태가 보고된 GPU: **%d개** / 조회 %d개" % (len(avail), len(rows)))
    if avail:
        say("  %s" % ", ".join("%s(%s)" % (r["name"], r["stock"]) for r in avail))
    say()

    #  3) DC 별 가용성 — 실제 create 를 시도하지 않고 조회만
    if dcs:
        say("## DC 별 가용성 (조회 기반 · 실제 생성은 하지 않는다)")
        say()
        q2 = ("query($dc:String){ dataCenters { id gpuAvailability(input:{gpuCount:1}) "
              "{ gpuTypeId available stockStatus } } }")
        try:
            r2 = runpod.api.graphql.run_graphql_query(q2)
            got = 0
            for d in r2["data"]["dataCenters"]:
                ga = d.get("gpuAvailability") or []
                hit = [a for a in ga if a.get("available")
                       and any(w.lower().replace(" ", "") in str(a.get("gpuTypeId", "")).lower()
                               .replace(" ", "") for w in WANT)]
                if hit:
                    got += 1
                    say("  %-14s %s" % (d["id"], ", ".join(
                        "%s(%s)" % (a["gpuTypeId"], a.get("stockStatus")) for a in hit[:6])))
            if not got:
                say("  **어느 DC 에도 원하는 GPU 가용분이 없다**")
            J["dc_queried"] = True
        except Exception as e:
            say("  DC 별 조회 미지원/실패: %s %s" % (type(e).__name__, str(e)[:120]))
            J["dc_queried"] = False
    say()

    say("## 템플릿·볼륨의 리전 제한")
    say()
    try:
        pods = runpod.get_pods() or []
        say("  현재 파드 %d개" % len(pods))
    except Exception as e:
        say("  파드 조회 실패 %s" % type(e).__name__)
    say("  이 런처는 `volume_in_gb=0` 으로 **영구 볼륨을 쓰지 않는다** -> 볼륨 리전 제약 없음")
    say("  템플릿도 쓰지 않고 `image_name` 을 직접 넘긴다 -> 템플릿 리전 제약 없음")
    say("  다만 `allowed_cuda_versions=%s` 로 **호스트를 거르고 있다** — 이게 후보를 줄인다."
        % getattr(launch, "CUDA_OK", "?"))
    say("  (근거: #LG-RP 에서 cu130 torch 가 CUDA 12.8 호스트에서 죽어 호스트를 고르게 했다)")

    J["rows"] = rows
    J["work_hours_n60"] = WORK_H
    (AUD / "gpu_stock.json").write_text(json.dumps(J, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    (AUD / "gpu_stock.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % (AUD / "gpu_stock.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
