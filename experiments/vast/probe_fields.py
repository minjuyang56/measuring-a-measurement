"""떠 있는 Vast 인스턴스의 **전 필드를 덤프**해 파일 회수 경로를 찾는다.

왜 필요한가
  `probe_jupyter.py` 로 `runtype=jupyter` 인스턴스를 띄워 보니 398초에 running 이 됐는데
  v1 `/instances` 응답에 **`ports` 포트맵도 `http` 로 시작하는 필드도 없었다** —
  내가 본 것은 `jupyter_token` 하나뿐이다. 즉 접속 주소가 **어느 이름으로 오는지 모른다.**
  그래서 필터링하지 말고 전부 적는다. 그게 이 탐침의 전부다.

같이 재는 것: 후보 포트가 **이 노트북에서 열리는가.** Zscaler 가 22·80·443·8080 만
통과시키므로 매핑된 포트가 그 밖이면 Jupyter 경로 자체가 불가다. RTT 를 같이 적는다 —
0.0초 성공은 로컬 에이전트가 받아 준 것이고 원격 도달이 아니다(2026-11-19 오독).

비용: 최저가 오퍼 약 $0.05/h · 10분이면 $0.01 수준. 끝나면 destroy 하고 확인한다.
"""

from __future__ import annotations

import argparse
import json
import socket
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "runpod"))

import launch_vast as LV  # noqa: E402


def log(m):
    print("[fld %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def port_open(host, port, timeout=8.0):
    t0 = time.time()
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True, time.time() - t0
    except Exception:
        return False, time.time() - t0


def http_try(url, timeout=20):
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    try:
        r = urllib.request.urlopen(urllib.request.Request(
            url, headers={"User-Agent": "research-client"}), timeout=timeout, context=ctx)
        return r.status, r.read(300)
    except urllib.error.HTTPError as e:
        return e.code, (e.read(300) if hasattr(e, "read") else b"")
    except Exception as e:
        return None, ("%s: %s" % (type(e).__name__, e)).encode()[:160]


def cheapest():
    q = {"verified": {"eq": True}, "rentable": {"eq": True}, "num_gpus": {"eq": 1},
         "disk_space": {"gte": 20}, "order": [["dph_total", "asc"]], "limit": 8}
    req = urllib.request.Request(
        LV.API + "/bundles/?q=" + urllib.parse.quote(json.dumps(q)),
        headers={"User-Agent": "research-client"})
    return json.load(urllib.request.urlopen(req, timeout=60)).get("offers", [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=12.0)
    ap.add_argument("--runtype", default="jupyter")
    a = ap.parse_args()

    offs = cheapest()
    if not offs:
        raise SystemExit("오퍼 없음")
    o = offs[0]
    price = float(o["dph_total"])
    worst = price * (a.minutes / 60.0) * 2
    if LV.spent() + worst > LV.HARD_CAP_USD:
        raise SystemExit("하드캡 초과")
    log("오퍼 %s %s $%.4f/h · 최악 $%.3f" % (o["id"], o.get("gpu_name"), price, worst))

    token = "tok%d" % int(time.time())
    onstart = "\n".join([
        "mkdir -p /workspace/out",
        "python3 -c \"open('/workspace/out/big.txt','w').write('A'*1000000)\"",
        "echo PROBE_READY $(wc -c < /workspace/out/big.txt)",
        "(ss -lntp || netstat -lntp) 2>&1 | sed 's/^/PROBE_LISTEN /'",
        "env | sed 's/^/PROBE_ENV /'",
        "echo PROBE_DONE",
    ])
    body = {"client_id": "me", "image": "pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime",
            "disk": 20, "label": "aimo-field-probe", "runtype": a.runtype,
            "jupyter_dir": "/workspace", "use_jupyter_lab": True,
            "onstart": onstart, "env": {}}
    r = LV.api("/asks/%s/" % o["id"], method="PUT", body=body)
    iid = r.get("new_contract") or r.get("id")
    if not iid:
        raise SystemExit("생성 실패: %s" % str(r)[:300])
    t0 = time.time()
    log("생성 %s (runtype=%s)" % (iid, a.runtype))
    rec = dict(instance_id=iid, when=time.strftime("%FT%T"), gpu=o.get("gpu_name"),
               price=price, worst_usd=worst, hours=0.0, cost_usd=0.0, job="field-probe")
    LV.ledger_write(rec)

    dump = {}
    try:
        deadline = t0 + a.minutes * 60
        shown = False
        while time.time() < deadline:
            it = LV.instance(iid)
            st = (it or {}).get("actual_status") or (it or {}).get("cur_state")
            #  **running 이 되고 30초 더 기다린 뒤** 덤프한다 — 생성 2초에도 running 을
            #  돌려주므로(이미 당했다) 상태만 믿지 않고 시간으로 한 번 더 막는다.
            if st == "running" and time.time() - t0 > 60 and not shown:
                shown = True
                dump = dict(it)
                log("=== 전 필드 (%d개) ===" % len(it))
                for k in sorted(it):
                    v = it[k]
                    s = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
                    log("  %-26s %s" % (k, str(s)[:150]))
                ip = it.get("public_ipaddr")
                cands = []
                for k in sorted(it):
                    v = it[k]
                    if isinstance(v, (int, float)) and 1024 <= float(v) <= 65535 and "port" in k.lower():
                        cands.append((k, int(v)))
                    if isinstance(v, str) and v.startswith("http"):
                        cands.append((k, v))
                log("=== 회수 후보 %d개 · public_ipaddr=%s ===" % (len(cands), ip))
                for k, v in cands:
                    if isinstance(v, str):
                        pu = urllib.parse.urlparse(v)
                        host, port = pu.hostname, pu.port or (443 if pu.scheme == "https" else 80)
                    else:
                        host, port = ip, v
                    if not host:
                        continue
                    ok, rtt = port_open(host, port)
                    log("  %-26s %s:%s 열림=%s (%.2fs)" % (k, host, port, ok, rtt))
                    if not ok:
                        continue
                    for sch in ("https", "http"):
                        c, bd = http_try("%s://%s:%s/api/status?token=%s" % (sch, host, port, token), 12)
                        if c is not None:
                            log("     %s /api/status HTTP %s %s" % (sch, c, (bd or b"")[:80]))
                            c2, b2 = http_try("%s://%s:%s/api/contents/out/big.txt?content=1&token=%s"
                                              % (sch, host, port, token), 40)
                            log("     %s 파일회수 HTTP %s · **%d바이트**" % (sch, c2, len(b2 or b"")))
                #  Zscaler 가 통과시키는 포트에 직접 붙어 본다(매핑이 필드에 없어도 열려 있을 수 있다)
                if ip:
                    log("=== 허용 포트 직접 시도 (ip=%s) ===" % ip)
                    for p in (443, 8080, 8888, 80):
                        ok, rtt = port_open(ip, p, timeout=6)
                        log("  %s:%-5s 열림=%s (%.2fs)" % (ip, p, ok, rtt))
                break
            log("  대기… 상태 %s (%.0fs)" % (st, time.time() - t0))
            time.sleep(12)
    finally:
        h = (time.time() - t0) / 3600.0
        rec.update(hours=h, cost_usd=h * price, note="전 필드 덤프")
        LV.ledger_write(rec)
        LV.destroy(iid)
        log("탐침 %.3fh · $%.3f · 누적 $%.2f" % (h, h * price, LV.spent()))
    (HERE / "probe_fields_result.json").write_text(
        json.dumps({"instance": iid, "runtype": a.runtype, "fields": dump},
                   ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
