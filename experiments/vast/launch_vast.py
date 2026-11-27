"""Vast.ai 런처 — RunPod 런처의 **재사용 가능한 부분을 그대로 import** 한다.

왜 만드나: RunPod 재고가 8시간 동안 0 이고(루프 80+회 전부 용량 없음), Vast.ai 는 같은
H100 SXM 80GB 가 **$2.162/h** (RunPod $4.39)로 **재고가 있다**. N=60 검증이 추정 $3.8~6.1.

**다시 쓰지 않는 것**(= 틀릴 여지를 만들지 않는 것): payload tar · ssh 실행·회수 ·
원격 분리 실행 · 로그 꼬리 추적. 전부 `experiments/runpod/launch.py` 에서 가져온다.
**바꾸는 것만**: 오퍼 검색 · 인스턴스 생성 · ssh 주소 획득 · 종료 · 원장(지갑이 다르다).

**API 키는 절대 찍지 않는다.** `VAST_API_KEY` 환경변수 또는 `~/.vast_api_key` 에서만 읽는다.

사용:
  조회만 (키 불필요)  : python launch_vast.py --offers
  원장                : python launch_vast.py --ledger
  드라이런 (키 필요)  : python launch_vast.py --job labelgen32k --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "runpod"))
import launch as RP                                     # noqa: E402  재사용

API = "https://console.vast.ai/api/v0"
#  하드캡은 RunPod 과 **별도**다 — 지갑이 다르다. 민주가 충전한 금액에 맞춰 VAST_CAP 으로 준다.
HARD_CAP_USD = float(os.environ.get("VAST_CAP", "20.00"))
LEDGER_DIR = HERE / "spend"
#  오퍼 필터: 가중치 15.2GB 를 받아야 하므로 회선이 느리면 고정비가 커진다.
MIN_VRAM_GB = int(os.environ.get("VAST_MIN_VRAM", "40"))
MIN_INET_MBPS = int(os.environ.get("VAST_MIN_INET", "300"))
MIN_RELIABILITY = float(os.environ.get("VAST_MIN_REL", "0.95"))
MIN_DISK_GB = int(os.environ.get("VAST_MIN_DISK", "80"))
WANT = ["H100 SXM", "H100 PCIE", "H100 NVL", "A100 SXM4", "A100 PCIE", "L40S", "RTX 6000Ada"]
#  **중요**: 공식 `pytorch/pytorch` 이미지는 sshd 가 없어 Vast 에서 SSH 가 안 열린다
#  (2026-11-19 실측: 30분 내내 loading, $0.20 소모). Vast 전용 이미지는 sshd 가 들어 있다.
IMAGE = os.environ.get("VAST_IMAGE", "vastai/base-image:cuda-12.8.1-auto")

#  대역폭 (GB/s) — 시간 추정용. 캐글 실측(동시 6에 81.3 tok/s)을 기준점으로 환산한다.
BW = {"H100 SXM": 3350, "H100 PCIE": 2000, "H100 NVL": 3900,
      "A100 SXM4": 2039, "A100 PCIE": 1935, "L40S": 864, "RTX 6000Ada": 960}
#  벤치 실측: 문제당 265k 토큰 x 60문제 (채택률 83%). **조각 실행에서는 줄여서 준다** —
#  이 값은 오퍼 필터("수명 안에 끝낼 수 있는가")에 쓰이므로 60문제 기준을 그대로 두면
#  20문제 잡에서 빠른 GPU 만 통과하고 A100 이 탈락한다. 실험 설정이 아니라 비용 모델 인자다.
TOTAL_TOK_N60 = float(os.environ.get("VAST_TOK_TOTAL", "13.80e6"))


def log(m):
    print("[vast %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def key():
    v = (os.environ.get("VAST_API_KEY") or "").strip()
    if not v:
        p = Path.home() / ".vast_api_key"
        if p.is_file():
            v = p.read_text(encoding="utf-8").strip()
    return v


#  **2026-11-19 실측**: `/api/v0/instances/` 는 **HTTP 410 Gone** 이다(조회·종료 둘 다).
#  `/api/v1/instances` 가 살아 있다(`success·total_instances·instances·next_token` 반환).
#  오퍼 검색(`/bundles/`)·생성(`/asks/{id}/`)·키(`/ssh/`)는 v0 가 그대로 동작한다.
#  그래서 **경로마다 버전을 따로 지정**한다 — 한쪽으로 통일했다가는 동작하는 것까지 깬다.
API_V1 = "https://console.vast.ai/api/v1"


def api(path, method="GET", body=None, timeout=60, base=None):
    k = key()
    if not k:
        raise SystemExit("VAST_API_KEY 없음 (환경변수 또는 ~/.vast_api_key). 값은 찍지 않는다.")
    hdr = {"User-Agent": "research-client", "Content-Type": "application/json",
           "Authorization": "Bearer " + k}
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request((base or API) + path, data=data, headers=hdr, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode() or "{}")


def offers(verbose=True):
    """공개 오퍼 검색 — **인증 불필요**이고 계정 정보를 보내지 않는다."""
    q = {"verified": {"eq": True}, "rentable": {"eq": True}, "num_gpus": {"eq": 1},
         "gpu_name": {"in": WANT}, "gpu_ram": {"gte": MIN_VRAM_GB * 1024},
         "inet_down": {"gte": MIN_INET_MBPS}, "reliability2": {"gte": MIN_RELIABILITY},
         "disk_space": {"gte": MIN_DISK_GB}, "order": [["dph_total", "asc"]], "limit": 60}
    req = urllib.request.Request(
        API + "/bundles/?q=" + urllib.parse.quote(json.dumps(q)),
        headers={"User-Agent": "research-client"})
    offs = json.load(urllib.request.urlopen(req, timeout=60)).get("offers", [])
    if verbose:
        log("조건 통과 오퍼 **%d개** (VRAM>=%dGB 회선>=%dMbps 신뢰도>=%.2f 디스크>=%dGB)"
            % (len(offs), MIN_VRAM_GB, MIN_INET_MBPS, MIN_RELIABILITY, MIN_DISK_GB))
    return offs


def est_hours(gpu_name, vram_gb):
    """벤치 실측 토큰량으로 N=60 시간 추정. RunPod 때와 **같은 모델**을 쓴다."""
    b = BW.get(str(gpu_name), 900)
    kv = 0.90 * float(vram_gb) - 15.2
    seats = max(1, int(kv / 1.75))
    rate = (81.3 / 6) * (b / 640.0) * seats
    return TOTAL_TOK_N60 / rate / 3600.0


def ensure_ssh_key():
    """RunPod 런처가 쓰는 **같은 공개키**를 Vast 계정에 올린다(멱등).
    키쌍을 새로 만들지 않는 이유: `RP.ssh_base`·`RP.fetch_out` 이 `RP.KEY` 를 쓰므로
    여기서 다른 키를 쓰면 접속 경로가 둘로 갈라진다."""
    pub = RP.ensure_key()
    #  **연산자 우선순위 버그였다**: `have.get(...) or have if isinstance(...) else []` 는
    #  `have.get(...)` 을 먼저 평가하므로 have 가 list 면 AttributeError 로 떨어졌다.
    #  그래서 "기존 키 조회 생략" 이 매번 찍히고 등록 여부를 영원히 모르고 있었다.
    try:
        have = api("/ssh/")
        keys = have if isinstance(have, list) else (have.get("ssh_keys") or [])
        tok = pub.split()[1]
        for k2 in keys:
            if tok in str(k2.get("public_key") if isinstance(k2, dict) else k2):
                log("계정에 공개키 이미 있음 (등록 키 %d개)" % len(keys))
                return
        log("계정 키 %d개 중 우리 키는 없다 — 등록을 시도한다" % len(keys))
    except Exception as e:
        log("기존 키 조회 실패 (%s: %s)" % (type(e).__name__, str(e)[:120]))
    try:
        api("/ssh/", method="POST", body={"ssh_key": pub})
        log("공개키 등록 완료")
    except Exception as e:
        log("공개키 등록 실패(%s) — 웹 UI 에서 수동 등록이 필요할 수 있다" % type(e).__name__)


def instance(iid):
    d = api("/instances", base=API_V1)
    for it in (d.get("instances") or []):
        if str(it.get("id")) == str(iid):
            return it
    return {}


class ProxyBlocked(RuntimeError):
    """배정된 SSH 프록시 호스트에 **TCP 자체가 안 열린다** → 다른 오퍼로 갈아타야 한다."""


def tcp_open(host, port, timeout=8.0):
    """**RTT 를 같이 돌려준다.** 0.0초 성공은 로컬 에이전트가 받아 준 것이고 원격 도달이
    아니다(2026-11-19 에 github.com:8080 의 0.0초를 '망이 열렸다' 로 잘못 읽었다)."""
    t0 = time.time()
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True, time.time() - t0
    except Exception:
        return False, time.time() - t0


def wait_instance(iid, timeout=900, tcp_grace=480, key_grace=300):
    """running + ssh 주소가 생길 때까지 기다린다. 반환 (host, port).

    **두 실패를 가른다** (2026-11-20 실측에서 필요해졌다):
      * TCP 가 안 열림  = 배정된 프록시 호스트가 이 노트북에서 막힌 것 →
        `ProxyBlocked` 로 빨리 포기한다. 600초를 기다리면 $0.14 를 버리는데
        기다려도 열리지 않는다(호스트가 바뀌지 않으므로).
      * TCP 는 열리는데 ssh rc!=0 = 컨테이너 sshd 가 아직 안 뜬 것 → 계속 기다린다.
    근거: 같은 날 탐침에서 `ssh8.vast.ai:33920` 은 TCP 0.29s·ssh rc=0·scp sha 일치였고
    `ssh1.vast.ai:34452` 는 8초 타임아웃이었다. 즉 **막히는 것은 포트가 아니라 호스트**다.
    그래서 호스트·포트를 로그에 반드시 남긴다 — 어느 호스트가 되는지가 재시도의 근거다.
    """
    t0 = time.time()
    addr_seen = None
    tcp_ok_at = None
    while time.time() - t0 < timeout:
        it = instance(iid)
        st = it.get("actual_status") or it.get("cur_state")
        host, port = it.get("ssh_host"), it.get("ssh_port")
        if host and port:
            if addr_seen != (host, port):
                addr_seen = (host, port)
                log("SSH 주소 배정 **%s:%s** (ssh_idx=%s · machine=%s)"
                    % (host, port, it.get("ssh_idx"), it.get("machine_id")))
            ok, rtt = tcp_open(host, int(port))
            if ok and tcp_ok_at is None:
                tcp_ok_at = time.time()
                log("  TCP 열림 %s:%s (%.2fs RTT · %.0fs 경과)"
                    % (host, port, rtt, time.time() - t0))
            #  **TCP 미개방 == 막힘 이 아니다** (2026-11-20 정정): `ssh_host`·`ssh_port` 는
            #  컨테이너가 뜨기 전에 먼저 나타나므로, 이미지를 받는 동안은 리스너가 없다.
            #  실제로 같은 호스트 `ssh9` 가 포트 30152(캐시된 머신, 31초)에서는 붙고
            #  14566(이미지 받는 중)에서는 161초에 안 붙었다 — 즉 유예가 짧아
            #  **멀쩡한 인스턴스를 버리고 있었다**. 그래서 유예를 이미지 pull 시간까지 늘린다.
            if not ok and (time.time() - t0) > tcp_grace:
                raise ProxyBlocked(
                    "프록시 %s:%s 에 %.0fs 동안 TCP 가 안 열린다 — 이미지 pull 시간을 넘겼다"
                    % (host, port, time.time() - t0))
            if ok:
                rc, out = RP.ssh_once(host, int(port), "echo ready", timeout=25)
                if rc == 0 and "ready" in out:
                    log("SSH 준비 %s:%s (%.0fs)" % (host, port, time.time() - t0))
                    return host, int(port)
                #  **에러 문구를 반드시 남긴다.** rc 만 찍어서 2026-11-20 에 같은 자리에서
                #  두 번 원인을 잘못 읽었다 — 실제로는 sshd 가 떠 있고
                #  `Permission denied (publickey)` 였다(키 미설치).
                tailmsg = " ".join((out or "").split())[-150:]
                log("  TCP 는 열렸는데 ssh 가 거부됐다 (rc=%s · %.0fs) %s"
                    % (rc, time.time() - t0, tailmsg or "(출력 없음)"))
                #  **즉시 포기하면 안 된다**: onstart 는 컨테이너가 뜰 때 돌아가므로
                #  초반 `Permission denied` 는 정상이다(2026-11-20 에 30초에 포기해
                #  onstart 가 돌 기회를 안 줬다). 유예 뒤에도 거부면 그때 갈아탄다.
                if "Permission denied" in (out or "") and (time.time() - t0) > key_grace:
                    raise ProxyBlocked(
                        "키 거부가 %.0fs 동안 계속된다: %s — 키 설치 경로가 안 먹었다"
                        % (time.time() - t0, tailmsg[-80:]))
        msg = " ".join(str(it.get("status_msg") or "").split())[:90]
        log("  대기… 상태 %s (%.0fs) %s" % (st, time.time() - t0, msg))
        time.sleep(15)
    raise TimeoutError("%ds 안에 SSH 가 안 열렸다 (주소 %s)" % (timeout, addr_seen))


def destroy(iid, tries=6):
    """종료하고 **사라졌는지 확인한다** — 확인 실패는 돈이 새는 것이다."""
    for i in range(tries):
        try:
            api("/instances/%s/" % iid, method="DELETE", body={})   # v0 만 동작
        except Exception as e:
            log("  종료 호출 실패 %s" % type(e).__name__)
        time.sleep(5)
        if not instance(iid):
            log("종료 확인됨: 인스턴스 %s" % iid)
            return True
        log("  아직 살아 있다 (%d/%d)" % (i + 1, tries))
    log("!! 종료 확인 실패 — **웹 UI 에서 직접 destroy 할 것** (인스턴스 %s)" % iid)
    return False


def ledger_runs():
    out = []
    if LEDGER_DIR.is_dir():
        for p in sorted(LEDGER_DIR.glob("*.json")):
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                pass
    return out


def spent():
    return sum(float(r.get("cost_usd") or r.get("worst_usd") or 0) for r in ledger_runs())


def ledger_write(rec):
    LEDGER_DIR.mkdir(parents=True, exist_ok=True)
    name = str(rec.get("instance_id") or int(time.time()))
    (LEDGER_DIR / (name + ".json")).write_text(
        json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offers", action="store_true", help="오퍼만 조회(키 불필요)")
    ap.add_argument("--job", default=None)
    ap.add_argument("--max-hours", type=float, default=8.0)
    ap.add_argument("--fastest", action="store_true",
                    help="후보를 총비용 대신 **추정시간** 순으로 고른다(벽시계 우선).")
    ap.add_argument("--max-run-usd", type=float, default=None,
                    help="이 실행 하나의 최악비용(가격 x 수명) 상한. 초과 오퍼는 후보에서 뺀다.")
    ap.add_argument("--job-env", action="append", default=[])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ledger", action="store_true")
    ap.add_argument("--tries", type=int, default=4,
                    help="SSH 프록시가 막힌 오퍼에 걸렸을 때 갈아탈 횟수 "
                         "(2026-11-20: 프록시 도달성이 호스트마다 다르다)")
    a = ap.parse_args()

    if a.ledger:
        for r in ledger_runs():
            log("  %s %s %.2fh $%.2f" % (r.get("when"), r.get("gpu"),
                                         float(r.get("hours") or 0), float(r.get("cost_usd") or 0)))
        log("하드캡 $%.2f · 누적 $%.2f · 남음 $%.2f"
            % (HARD_CAP_USD, spent(), HARD_CAP_USD - spent()))
        return 0

    offs = offers()
    if a.offers:
        print("  %-16s %-7s %-8s %-10s %-7s %-9s %s"
              % ("GPU", "VRAM", "$/h", "회선", "신뢰도", "디스크", "지역"), flush=True)
        for o in offs[:12]:
            print("  %-16s %-7s %-8s %-10s %-7s %-9s %s"
                  % (o.get("gpu_name"), "%.0fGB" % ((o.get("gpu_ram") or 0) / 1024),
                     "%.3f" % o.get("dph_total", 0), "%.0f Mbps" % (o.get("inet_down") or 0),
                     "%.2f" % (o.get("reliability2") or 0),
                     "%.0fGB" % (o.get("disk_space") or 0),
                     str(o.get("geolocation"))[:16]), flush=True)
        print(flush=True)
        log("N=60 추정 (벤치 실측 %.1fM 토큰 · 대역폭·동시성 환산)" % (TOTAL_TOK_N60 / 1e6))
        print("  %-16s %-7s %-8s %-9s %s"
              % ("GPU", "VRAM", "$/h", "시간", "N=60 비용"), flush=True)
        seen = set()
        for o in offs[:40]:
            g = o.get("gpu_name")
            if g in seen:
                continue
            seen.add(g)
            vg = (o.get("gpu_ram") or 0) / 1024
            h = est_hours(g, vg)
            print("  %-16s %-7s %-8s %-9s %s"
                  % (g, "%.0fGB" % vg, "%.3f" % o["dph_total"], "%.1f h" % h,
                     "**$%.2f**" % (h * o["dph_total"])), flush=True)
        print(flush=True)
        log("키가 없어도 여기까지는 된다. 실행에는 VAST_API_KEY 가 필요하다.")
        return 0

    if not a.job:
        raise SystemExit("--job 또는 --offers 가 필요하다")
    if not offs:
        raise SystemExit("조건을 통과한 오퍼가 없다")

    #  **수명 안에 끝낼 수 있는 오퍼만 고른다** (2026-11-19 실측 교훈):
    #  가장 싼 것이 L40S($0.442/h)인데 추정 15.0h 라 상한 12h 안에 못 끝낸다 — 그러면
    #  선별만 건지고 변형은 통째로 날아간다(변형은 단계가 끝나야 저장된다).
    #  그래서 '추정시간 <= 수명상한 × 0.85' 를 만족하는 것 중 **총비용이 가장 싼 것**을 고른다.
    cand = []
    for x in offs:
        vg = (x.get("gpu_ram") or 0) / 1024
        h = est_hours(x.get("gpu_name"), vg)
        if h <= a.max_hours * 0.85:
            cand.append((h * float(x["dph_total"]), h, x))
    if not cand:
        log("수명 %.0fh 안에 끝낼 수 있는 오퍼가 없다. 후보별 추정:" % a.max_hours)
        seen = set()
        for x in offs[:30]:
            g = x.get("gpu_name")
            if g in seen:
                continue
            seen.add(g)
            log("  %-14s $%.3f/h · %.1fh" % (g, x["dph_total"],
                                             est_hours(g, (x.get("gpu_ram") or 0) / 1024)))
        raise SystemExit("--max-hours 를 올리거나 더 빠른 GPU 를 기다려야 한다")
    #  **키를 지정한다**: 원소가 (총비용, 시간, 오퍼dict) 라서 앞 둘이 동점이면
    #  dict 끼리 비교해 `TypeError: '<' not supported between dict and dict` 로 죽는다
    #  (2026-11-20 파드 B 에서 실제로 터졌다 — 원래 코드부터 있던 잠재 버그다).
    #  정렬 기준 — 기본은 **총비용**, `--fastest` 면 **추정시간**이다.
    #  (지휘 2026-11-20: "상한 필요없어 다 써도 돼 실험이 빨리 끝나는 거를 우선으로 해")
    #  총비용 순은 가장 싼 A100 을 집는데 H100 이 2.4배 빠르다 — 벽시계가 목적이면 그쪽이 맞다.
    if a.fastest:
        cand.sort(key=lambda x: (x[1], x[0]))
        log("**속도 우선 정렬**(추정시간 순) — 비용 순이 아니다")
    else:
        cand.sort(key=lambda x: (x[0], x[1]))
    #  **이 실행 하나의 상한을 구조로 보장한다** (지휘 #M5-REVAL: Vast 비용 상한 $6).
    #  왜 필요한가: 지금까지 상한은 '추정시간 x 가격' 으로만 봤는데, 실패 시 다음 후보로
    #  넘어가면 더 비싼 GPU 가 선택될 수 있고 **수명 상한까지 돌면 추정과 무관하게 과금**된다.
    #  (2026-11-20 실측: 후보4 H100 SXM $2.135/h 는 --max-hours 4.0 에서 최악 $8.54 로 $6 초과.)
    if a.max_run_usd is not None:
        keep = [c for c in cand if float(c[2]["dph_total"]) * a.max_hours <= a.max_run_usd]
        log("실행 상한 $%.2f 적용: 최악비용(가격 x 수명 %.1fh) 초과 후보 **%d개 제외** -> %d개 남음"
            % (a.max_run_usd, a.max_hours, len(cand) - len(keep), len(keep)))
        if not keep:
            raise SystemExit(
                "실행 상한 $%.2f 안에 드는 오퍼가 없다. --max-hours 를 내리거나 상한을 올려야 한다"
                % a.max_run_usd)
        cand = keep
    log("수명 안에 드는 후보 **%d개** · 총비용 순으로 최대 %d개까지 시도한다"
        % (len(cand), a.tries))
    for ci, (t_, h_, x_) in enumerate(cand[:a.tries]):
        log("  후보%d id=%s %-12s $%.3f/h 추정 %.1fh 총 $%.2f"
            % (ci + 1, x_["id"], x_.get("gpu_name"), x_["dph_total"], h_, t_))

    spec = json.loads((ROOT / "experiments/runpod/jobs" / (a.job + ".json"))
                      .read_text(encoding="utf-8"))
    tar, _spec2 = RP.make_payload(a.job)   # (경로, spec) 튜플을 돌려준다
    log("payload %s %.0f KB (RunPod 런처의 make_payload 를 그대로 썼다)"
        % (tar.name, tar.stat().st_size / 1024))

    if a.dry_run:
        log("DRY RUN — 생성·업로드·실행 없음")
        return 0

    env = {}
    for kv in a.job_env:
        if "=" in kv:
            k2, v2 = kv.split("=", 1)
            env[k2] = v2
    ensure_ssh_key()

    blocked = []
    for ci, (tot, esth, o) in enumerate(cand[:a.tries]):
        price = float(o["dph_total"])
        worst = price * a.max_hours
        cum = spent()
        log("── 시도 %d/%d · 오퍼 id=%s %s $%.3f/h 추정 %.1fh"
            % (ci + 1, min(a.tries, len(cand)), o["id"], o.get("gpu_name"), price, esth))
        log("   예산: 누적 $%.2f + 최악 $%.2f = $%.2f / 캡 $%.2f"
            % (cum, worst, cum + worst, HARD_CAP_USD))
        if cum + worst > HARD_CAP_USD:
            raise SystemExit("하드캡 초과 — 띄우지 않는다. VAST_CAP 으로 올릴 수 있다.")
        #  **onstart 로 공개키를 직접 심는다** (2026-11-20): 계정에 키가 등록돼 있어도
        #  컨테이너가 `Permission denied (publickey)` 로 거부했다(두 키 모두 default 아님).
        #  Vast 의 주입 규칙에 의존하지 않고 컨테이너 안에서 authorized_keys 를 만든다.
        #  onstart 는 SSH 없이 실행되므로 SSH 가 막힌 상황을 푸는 데 쓸 수 있는 유일한 경로다.
        pubkey = RP.ensure_key().strip()
        key_setup = (
            "mkdir -p /root/.ssh && chmod 700 /root/.ssh && "
            "grep -qF '%s' /root/.ssh/authorized_keys 2>/dev/null || "
            "echo '%s' >> /root/.ssh/authorized_keys; "
            "chmod 600 /root/.ssh/authorized_keys; "
            "echo KEY_INSTALLED $(wc -l < /root/.ssh/authorized_keys)"
            % (pubkey.split()[1], pubkey))
        body = {"client_id": "me", "image": IMAGE,
                "disk": max(MIN_DISK_GB, int(spec.get("disk_gb", 80))),
                "label": "aimo-" + a.job, "runtype": "ssh",
                "onstart": key_setup}
        #  **생성 body 에 `env` 를 넣지 않는다** (2026-11-20 가설, 아래 근거):
        #  탐침(`probe_direct_ssh.py`)은 `env={}` 로 띄워 SSH 가 **됐고**, 본실행은
        #  `env={LG_*}` 로 띄워 `Permission denied (publickey)` 가 났다. 같은 키·같은 계정이다.
        #  Vast 가 넘겨받은 env 로 **기본 환경을 덮어쓰면** base-image 가 키를 설치할 때
        #  쓰는 변수까지 사라질 수 있다. 그리고 생성 시 env 는 **애초에 불필요하다** —
        #  아래 실행부가 원격 명령에 `export LG_...=...` 로 직접 심는다.
        #  **오퍼는 분 단위로 상한다** — 같은 ask id 로 1~2분 뒤 PUT 하면 400 이 온다
        #  (이미 측정해 둔 성질인데 예외를 안 잡아 런처가 통째로 터졌다, 2026-11-20).
        #  상한 오퍼는 재시도 루프의 정상 경로이므로 다음 후보로 넘어간다.
        try:
            r = api("/asks/%s/" % o["id"], method="PUT", body=body)
        except Exception as e:
            log("   생성 호출 실패(오퍼 상함 추정): %s %s" % (type(e).__name__, str(e)[:120]))
            continue
        iid = r.get("new_contract") or r.get("id")
        if not iid:
            log("   생성 실패(오퍼가 상했을 수 있다): %s" % str(r)[:160])
            continue
        t_start = time.time()
        log("   인스턴스 생성 **%s**" % iid)
        rec = dict(instance_id=iid, when=time.strftime("%FT%T"), gpu=o.get("gpu_name"),
                   price=price, worst_usd=worst, hours=0.0, cost_usd=0.0, job=a.job)
        ledger_write(rec)

        def finish(note="", _iid=iid, _rec=rec, _t=t_start, _p=price):
            """**어떤 경로로 끝나든** 종료 -> 원장 정산. 돈이 새지 않게 한다."""
            h = (time.time() - _t) / 3600.0
            _rec.update(hours=h, cost_usd=h * _p, note=note)
            ledger_write(_rec)
            destroy(_iid)
            log("   이번 인스턴스 %.2fh · $%.2f · 누적 $%.2f / 캡 $%.2f %s"
                % (h, h * _p, spent(), HARD_CAP_USD, note))

        ip = port = None
        try:
            ip, port = wait_instance(iid)
        except ProxyBlocked as e:
            #  **막힌 프록시는 기다려도 안 열린다** — 바로 죽이고 다음 오퍼로 간다
            log("   프록시 막힘: %s" % e)
            blocked.append("%s(%s)" % (o.get("gpu_name"), o["id"]))
            finish("프록시 막힘 — 갈아탄다")
            continue
        except BaseException as e:
            log("   SSH 대기 실패: %s %s" % (type(e).__name__, str(e)[:160]))
            finish("SSH 대기 실패")
            continue
        break
    else:
        raise SystemExit("후보 %d개 전부 SSH 가 안 열렸다 (막힌 것: %s). "
                         "--tries 를 올리거나 나중에 다시 시도한다."
                         % (min(a.tries, len(cand)), ", ".join(blocked) or "-"))

    try:
        rundir = HERE.parent / "results" / "vast" / a.job / str(iid)
        rundir.mkdir(parents=True, exist_ok=True)
        import subprocess
        up = subprocess.run(["scp", "-i", str(RP.KEY), "-P", str(port),
                             "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                             "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=30",
                             str(tar), "root@%s:/workspace/payload.tar.gz" % ip],
                            capture_output=True, text=True)
        if up.returncode != 0:
            raise RuntimeError("payload 업로드 실패: %s" % (up.stderr or "")[:200])
        log("payload 업로드 완료 → 원격 실행 시작")
        exports = "".join("export %s=%s; " % (k2, json.dumps(str(v2))) for k2, v2 in env.items())
        cmd = "cd /workspace && tar xzf payload.tar.gz && " + exports + spec["cmd"]
        RP.run_remote(ip, port, cmd, rundir / "remote.log",
                      timeout=int(a.max_hours * 3600), poll=20,
                      remote_out=spec.get("out", "/workspace/out"), outdir=rundir)
        RP.fetch_out(ip, port, spec.get("out", "/workspace/out"), rundir)
        finish("정상 종료")
    except BaseException as e:                      # 수명 초과·ssh 끊김·Ctrl-C 전부 포함
        log("중단: %s %s" % (type(e).__name__, str(e)[:200]))
        try:
            RP.fetch_out(ip, port, spec.get("out", "/workspace/out"), rundir)
        except Exception:
            pass
        finish("비정상 종료")
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
