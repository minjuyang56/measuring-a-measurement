"""Vast **직접 SSH 포트**로 실제 핸드셰이크·scp 가 되는지 잰다.

왜 이 탐침이 결정적인가
  2026-11-19 에 나는 "Vast 는 인스턴스마다 랜덤 고포트로 SSH 를 주고 노트북의 Zscaler 가
  22·80·443·8080 만 통과시키므로 구조적으로 불가" 라고 적었다. 그 진단은 **프록시 포트**
  (`ssh_host=sshN.vast.ai` + `ssh_port`)에 대해서만 맞았다. 2026-11-20 전필드 덤프에서:
      ssh_port 20506        -> 닫힘 (8.0s 타임아웃)
      machine_dir_ssh_port  -> **열림 (0.35s)**
      8888                  -> 닫힘 (6.0s 타임아웃)
  닫힌 포트가 제대로 타임아웃을 냈으므로 열린 쪽이 로컬 에이전트의 허위 응답이 아니다.
  직접 SSH 가 붙으면 scp 가 되고 **회수 문제 전체가 사라진다** — 로그에 base64 를 흘려
  18,000줄을 긁는(미측정) 설계가 필요 없어진다.

재는 것 넷
  1. TCP 가 열리는가 (RTT 포함 — 0.0초 성공은 로컬 에이전트가 받아 준 것이다)
  2. **SSH 핸드셰이크**가 되는가 (`echo ready`)
  3. **scp 다운로드**가 되는가 · 1 MB 파일이 **바이트 단위로 온전한가**
  4. 처리량 (MB/s) — 28.5 MB 회수에 걸릴 시간을 여기서 환산한다

비용: 최저가 오퍼 약 $0.05/h · 10분이면 $0.01 수준. 끝나면 destroy 하고 확인한다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "runpod"))

import launch as RP        # noqa: E402
import launch_vast as LV   # noqa: E402

SCRATCH = Path(__file__).resolve().parents[2] / "experiments" / "results" / "vast" / "_probe"


def log(m):
    print("[dssh %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def port_open(host, port, timeout=8.0):
    t0 = time.time()
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True, time.time() - t0
    except Exception:
        return False, time.time() - t0


def cheapest():
    q = {"verified": {"eq": True}, "rentable": {"eq": True}, "num_gpus": {"eq": 1},
         "disk_space": {"gte": 20}, "order": [["dph_total", "asc"]], "limit": 8}
    req = urllib.request.Request(
        LV.API + "/bundles/?q=" + urllib.parse.quote(json.dumps(q)),
        headers={"User-Agent": "research-client"})
    return json.load(urllib.request.urlopen(req, timeout=60)).get("offers", [])


def scp_down(host, port, remote, local, timeout=300):
    """RP 런처와 **같은 키**로 scp. 반환 (rc, 초, 로그)."""
    local.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["scp", "-P", str(port), "-i", str(RP.KEY),
           "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
           "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=20",
           "root@%s:%s" % (host, remote), str(local)]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, time.time() - t0, (r.stdout + r.stderr)[-400:]
    except subprocess.TimeoutExpired:
        return 124, time.time() - t0, "scp 타임아웃"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=12.0)
    ap.add_argument("--mb", type=int, default=1, help="회수 시험 파일 크기(MB)")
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

    nbytes = a.mb * 1000 * 1000
    onstart = "\n".join([
        "mkdir -p /workspace/out",
        "python3 -c \"import os;open('/workspace/out/blob.bin','wb').write(os.urandom(%d))\"" % nbytes,
        "sha256sum /workspace/out/blob.bin | tee /workspace/out/blob.sha256",
        "echo PROBE_READY $(wc -c < /workspace/out/blob.bin)",
    ])
    #  **직접 포트를 요청한다**: Vast 는 `direct_port_count` 로 컨테이너 포트를 호스트에
    #  매핑해 준다. 프록시(sshN.vast.ai)는 Zscaler 에 막히므로 직접 경로만 쓴다.
    body = {"client_id": "me", "image": "pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime",
            "disk": 20, "label": "aimo-dssh-probe", "runtype": "ssh",
            "direct_port_count": 2, "onstart": onstart, "env": {}}
    LV.ensure_ssh_key()
    r = LV.api("/asks/%s/" % o["id"], method="PUT", body=body)
    iid = r.get("new_contract") or r.get("id")
    if not iid:
        raise SystemExit("생성 실패: %s" % str(r)[:300])
    t0 = time.time()
    log("생성 %s" % iid)
    rec = dict(instance_id=iid, when=time.strftime("%FT%T"), gpu=o.get("gpu_name"),
               price=price, worst_usd=worst, hours=0.0, cost_usd=0.0, job="direct-ssh-probe")
    LV.ledger_write(rec)

    out = {"instance": iid, "mb": a.mb}
    try:
        deadline = t0 + a.minutes * 60
        tried = False
        while time.time() < deadline:
            it = LV.instance(iid)
            st = (it or {}).get("actual_status") or (it or {}).get("cur_state")
            if st == "running" and time.time() - t0 > 45 and not tried:
                tried = True
                ip = it.get("public_ipaddr")
                #  후보를 **전부** 모은다 — 어느 것이 컨테이너 22번인지 모른다
                cands = []
                for k in ("machine_dir_ssh_port", "direct_port_start", "ssh_port"):
                    v = it.get(k)
                    if v:
                        cands.append((k, ip, int(v)))
                cands.append(("proxy", it.get("ssh_host"), int(it.get("ssh_port") or 0)))
                pmap = it.get("ports") or {}
                for cport, binds in (pmap.items() if isinstance(pmap, dict) else []):
                    for bd in (binds or []):
                        if bd.get("HostPort"):
                            cands.append(("ports[%s]" % cport, ip, int(bd["HostPort"])))
                log("후보 %d개 · ip=%s · 포트맵 %s"
                    % (len(cands), ip, json.dumps(pmap)[:200] if pmap else "없음"))
                out["candidates"] = []
                for name, host, port in cands:
                    if not host or not port:
                        continue
                    ok, rtt = port_open(host, port)
                    log("  %-20s %s:%-6s TCP=%s (%.2fs)" % (name, host, port, ok, rtt))
                    row = dict(name=name, host=host, port=port, tcp=ok, rtt=round(rtt, 2))
                    if ok:
                        rc, o2 = RP.ssh_once(host, port, "echo ready; id -u", timeout=30)
                        row["ssh_rc"] = rc
                        row["ssh_out"] = (o2 or "")[-120:]
                        log("     SSH rc=%s · %s" % (rc, " ".join((o2 or "").split())[:90]))
                        if rc == 0 and "ready" in (o2 or ""):
                            #  **핸드셰이크가 됐다 → scp 로 바이트 온전성과 처리량을 잰다**
                            loc = SCRATCH / ("blob_%s.bin" % port)
                            rc2, secs, lg = scp_down(host, port, "/workspace/out/blob.bin", loc)
                            sz = loc.stat().st_size if loc.exists() else 0
                            sha = (hashlib.sha256(loc.read_bytes()).hexdigest()
                                   if loc.exists() else "")
                            rc3, remote_sha = RP.ssh_once(
                                host, port, "cat /workspace/out/blob.sha256", timeout=30)
                            rsha = (remote_sha or "").split()[0] if rc3 == 0 else ""
                            same = bool(sha) and sha == rsha
                            mbps = (sz / 1e6 / secs) if secs > 0 else 0
                            log("     scp rc=%s · %d바이트 · %.1fs · **%.2f MB/s** · sha 일치=%s"
                                % (rc2, sz, secs, mbps, same))
                            if not same:
                                log("     원격 sha %s · 로컬 sha %s · %s"
                                    % (rsha[:16], sha[:16], lg[:120]))
                            row.update(scp_rc=rc2, bytes=sz, secs=round(secs, 1),
                                       mbps=round(mbps, 2), sha_match=same)
                            if same:
                                log("     → 28.5 MB 회수 환산 **%.1f분**" % (28.5 / mbps / 60))
                    out["candidates"].append(row)
                break
            log("  대기… 상태 %s (%.0fs)" % (st, time.time() - t0))
            time.sleep(12)
    finally:
        h = (time.time() - t0) / 3600.0
        rec.update(hours=h, cost_usd=h * price, note="직접 SSH·scp 탐침")
        LV.ledger_write(rec)
        LV.destroy(iid)
        log("탐침 %.3fh · $%.3f · 누적 $%.2f" % (h, h * price, LV.spent()))
    (HERE / "probe_direct_ssh_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    ok_any = any(c.get("sha_match") for c in out.get("candidates", []))
    log("판정: scp 로 바이트 온전 회수 **%s**" % ("가능" if ok_any else "불가"))
    return 0 if ok_any else 3


if __name__ == "__main__":
    raise SystemExit(main())
