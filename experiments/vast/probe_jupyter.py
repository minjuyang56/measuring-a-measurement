"""Vast 인스턴스를 `runtype=jupyter` 로 띄워 **파일 회수 경로가 443 으로 오는지** 잰다.

왜 이 탐침이 필요한가
  노트북의 Zscaler 가 22·80·443·8080 만 통과시키고 Vast 는 인스턴스마다 랜덤 고포트로
  SSH 를 준다 → scp 가 구조적으로 불가. 지금까지 세운 우회는 **작업 로그에 base64 를 흘리는
  것**인데, 집계 JSON(약 100 KB)에는 충분하지만 요구사항 (3)의 원문 텍스트 전량은
  40문제에 약 10 MB = 400자 줄 **25,000줄**이고 그 규모는 실측한 적이 없다(2,000줄 803 KB 까지만).
  Jupyter 는 `/api/contents/<path>` 로 파일을 그대로 내려주므로, 그 URL 이 443 이면
  로그 긁기 전체가 필요 없어진다.

재는 것 딱 셋 (전부 계측, 추측 없음)
  1. `jupyter_url` 류 필드가 실제로 오는가 · **포트가 무엇인가**
  2. 그 URL 이 이 노트북에서 **열리는가**(Zscaler 통과 여부)
  3. `/api/contents/` 가 토큰으로 **파일을 돌려주는가**

비용: 최저가 오퍼(약 $0.05/h)로 10분이면 $0.01 수준. 끝나면 반드시 destroy 하고 확인한다.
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
sys.path.insert(0, str(HERE))                 # launch_vast
sys.path.insert(0, str(HERE.parent / "runpod"))  # launch_vast 가 import 하는 launch

import launch_vast as LV  # noqa: E402


def log(m):
    print("[jup %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def cheapest(limit=8):
    q = {"verified": {"eq": True}, "rentable": {"eq": True}, "num_gpus": {"eq": 1},
         "disk_space": {"gte": 20}, "order": [["dph_total", "asc"]], "limit": limit}
    req = urllib.request.Request(
        LV.API + "/bundles/?q=" + urllib.parse.quote(json.dumps(q)),
        headers={"User-Agent": "research-client"})
    return json.load(urllib.request.urlopen(req, timeout=60)).get("offers", [])


def port_open(host, port, timeout=8.0):
    """**RTT 를 같이 돌려준다** — 0.0초 성공은 로컬 에이전트가 받아 준 것이고 원격 도달이 아니다
    (2026-11-19 에 github.com:8080 이 0.0초에 열려 '망이 문제' 라고 잘못 읽었다)."""
    t0 = time.time()
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True, time.time() - t0
    except Exception as e:
        return False, time.time() - t0


def http_try(url, timeout=20):
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE          # Vast 프록시는 자체 인증서를 쓸 수 있다
    try:
        r = urllib.request.urlopen(urllib.request.Request(
            url, headers={"User-Agent": "research-client"}), timeout=timeout, context=ctx)
        body = r.read(400)
        return r.status, body
    except urllib.error.HTTPError as e:
        return e.code, (e.read(400) if hasattr(e, "read") else b"")
    except Exception as e:
        return None, ("%s: %s" % (type(e).__name__, e)).encode()[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    offs = cheapest()
    if not offs:
        raise SystemExit("오퍼가 없다")
    o = offs[0]
    price = float(o["dph_total"])
    worst = price * (a.minutes / 60.0) * 2        # 2배 여유
    cum = LV.spent()
    log("오퍼 id=%s %s $%.4f/h · 최악 $%.3f · 누적 $%.2f / 캡 $%.2f"
        % (o["id"], o.get("gpu_name"), price, worst, cum, LV.HARD_CAP_USD))
    if cum + worst > LV.HARD_CAP_USD:
        raise SystemExit("하드캡 초과 — 띄우지 않는다")
    if a.dry_run:
        log("DRY RUN")
        return 0

    #  **onstart 로 토큰을 우리가 정한 값으로 고정한다** — 인스턴스가 돌려주는 토큰 필드를
    #  믿지 않고, 우리가 심은 값으로 /api/contents 를 때려 본다. 그리고 회수 대상 파일을
    #  미리 하나 만들어 둔다(크기를 알고 있어야 '전량 왔는가' 를 셀 수 있다).
    token = "probe%d" % int(time.time())
    onstart = "\n".join([
        "set -x",
        "mkdir -p /workspace/out",
        "python3 -c \"open('/workspace/out/big.txt','w').write('A'*1000000)\"",
        "echo PROBE_FILE_READY $(wc -c < /workspace/out/big.txt)",
        "echo PROBE_TOKEN %s" % token,
        "env | grep -iE 'jupyter|token|port' | sed 's/^/PROBE_ENV /' || true",
        "ss -lntp 2>/dev/null | sed 's/^/PROBE_LISTEN /' || netstat -lntp 2>/dev/null | sed 's/^/PROBE_LISTEN /' || true",
        "echo PROBE_DONE",
    ])
    body = {"client_id": "me", "image": "pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime",
            "disk": 20, "label": "aimo-jupyter-probe", "runtype": "jupyter",
            "jupyter_dir": "/workspace", "use_jupyter_lab": True,
            "onstart": onstart, "env": {}}
    r = LV.api("/asks/%s/" % o["id"], method="PUT", body=body)
    iid = r.get("new_contract") or r.get("id")
    if not iid:
        raise SystemExit("생성 실패: %s" % str(r)[:300])
    t0 = time.time()
    log("인스턴스 생성 %s" % iid)
    rec = dict(instance_id=iid, when=time.strftime("%FT%T"), gpu=o.get("gpu_name"),
               price=price, worst_usd=worst, hours=0.0, cost_usd=0.0, job="jupyter-probe")
    LV.ledger_write(rec)

    found = {}
    try:
        deadline = t0 + a.minutes * 60
        while time.time() < deadline:
            it = LV.instance(iid)
            if not it:
                log("  인스턴스가 목록에 없다 (%.0fs)" % (time.time() - t0))
                time.sleep(10)
                continue
            st = it.get("actual_status") or it.get("cur_state")
            #  URL 다운 필드를 전부 긁는다 — 어느 이름으로 오는지 모른다
            urls = {k: v for k, v in it.items()
                    if isinstance(v, str) and ("http" in v or "jupyter" in k.lower())}
            #  **약한 조건으로 끊지 않는다** (2026-11-20 사고): 인스턴스는 생성 2초에도
            #  actual_status=running 과 jupyter_token 을 돌려주는데 그때는 포트 매핑이 없다.
            #  그래서 '값이 http 로 시작하는 필드' 가 생기거나 포트 맵이 생길 때까지 기다린다.
            has_url = any(isinstance(v, str) and v.startswith("http") for v in urls.values())
            pmap = it.get("ports") or {}
            if (not has_url) and (not pmap):
                log("  대기… 상태 %s · 필드 %s · 포트맵 없음 (%.0fs)"
                    % (st, ",".join(sorted(urls)) or "-", time.time() - t0))
                time.sleep(12)
                continue
            if pmap and not found:
                log("포트 맵: %s" % json.dumps(pmap)[:400])
                log("  public_ipaddr=%s ssh=%s:%s" % (it.get("public_ipaddr"),
                                                      it.get("ssh_host"), it.get("ssh_port")))
                #  매핑된 호스트 포트가 Zscaler 를 통과하는지 각각 찔러 본다
                hostip = it.get("public_ipaddr")
                for cport, binds in pmap.items():
                    for b in (binds or []):
                        hp = b.get("HostPort")
                        if not hp or not hostip:
                            continue
                        ok, rtt = port_open(hostip, hp)
                        log("  컨테이너 %s -> %s:%s 열림=%s (%.2fs)" % (cport, hostip, hp, ok, rtt))
                        for sch in ("https", "http"):
                            u = "%s://%s:%s/api/status?token=%s" % (sch, hostip, hp, token)
                            c, bd = http_try(u, timeout=15)
                            if c:
                                log("     %s /api/status -> HTTP %s · %s" % (sch, c, (bd or b"")[:90]))
                                u2 = ("%s://%s:%s/api/contents/out/big.txt?content=1&token=%s"
                                      % (sch, hostip, hp, token))
                                c2, b2 = http_try(u2, timeout=40)
                                log("     %s 파일회수 -> HTTP %s · **%d바이트**"
                                    % (sch, c2, len(b2 or b"")))
                found = dict(urls) or {"ports": json.dumps(pmap)[:300]}
            if urls and has_url and not found:
                found = dict(urls)
                log("URL 류 필드:")
                for k, v in urls.items():
                    log("  %-22s %s" % (k, str(v)[:140]))
                #  포트를 뽑아 적는다 — 443 이 아니면 Zscaler 에서 막힌다
                for k, v in urls.items():
                    if v.startswith("http"):
                        pu = urllib.parse.urlparse(v)
                        p = pu.port or (443 if pu.scheme == "https" else 80)
                        ok, rtt = port_open(pu.hostname, p)
                        log("  %s -> %s:%s 포트열림=%s (%.2fs)" % (k, pu.hostname, p, ok, rtt))
                        code, bd = http_try(v)
                        log("     HTTP %s · %s" % (code, bd[:110]))
                        #  파일 회수 시험
                        base = v.rstrip("/")
                        for path in ("/api/contents/out/big.txt?content=1",
                                     "/api/status"):
                            u2 = base + path + ("&" if "?" in path else "?") + "token=" + token
                            c2, b2 = http_try(u2, timeout=30)
                            log("     %s -> HTTP %s · %d바이트 수신 · %s"
                                % (path.split("?")[0], c2, len(b2 or b""), (b2 or b"")[:80]))
            if found:
                log("회수 경로 측정 완료 → 탐침 끝 (%.0fs)" % (time.time() - t0))
                break
            log("  대기… 상태 %s (%.0fs)" % (st, time.time() - t0))
            time.sleep(12)
    finally:
        h = (time.time() - t0) / 3600.0
        rec.update(hours=h, cost_usd=h * price,
                   note="jupyter 필드 탐침 · " + ",".join(sorted(found)) or "필드없음")
        LV.ledger_write(rec)
        LV.destroy(iid)
        log("탐침 %.3fh · $%.3f · 누적 $%.2f" % (h, h * price, LV.spent()))
    (HERE / "probe_jupyter_result.json").write_text(
        json.dumps({"instance": iid, "fields": found, "token": token},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
