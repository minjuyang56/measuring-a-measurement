"""Vast 인스턴스 **독립 워치독** — 과금을 끊기 전에 **산출물을 먼저 회수한다**.

왜 필요한가: `launch_vast.py` 의 생성 body 에는 **Vast 측 자동 종료가 없다**(`runtype: ssh` ·
`onstart` 뿐). 종료는 런처의 `finish()`/`destroy()` 에만 의존하므로 **런처가 죽으면 인스턴스가
계속 과금된다** — 이 저장소에서 반복된 사고다.

### 2026-11-20 사고로 바뀐 설계 (지휘 지시 반영)
초판 워치독이 **정상 작동 중인 라벨 잡을 죽였다.** 원인 둘:
  (A) `lv.spent()` 가 미정산 run 의 `worst_usd` **예약**을 섞어 더해 실지출 $4.54 를 $13.62 로
      읽고 상한 $8 초과로 오판했다. -> **정산된 `cost_usd` 합 + 이 인스턴스 경과분**만 센다.
  (B) 그 프로세스를 `pkill -f watchdog.py` 로 끈 줄 알았는데 Windows 에서 인자가 안 잡혀
      **거짓 음성**이었고, 살아남아 유예 만료 시 destroy 를 실행했다.
      -> **PID 파일**을 쓰고 `--stop` 으로 끊고 **조회로 종료를 확인**한다.

### 기본 동작이 'destroy' 가 아니라 '보고' 다 — 근거
`genlab_v2.py` 의 두 단계는 **원자적**이다:
  * 선별: `:355` 한 번의 `g.samples` -> **`:366`** 에서 처음 저장
  * 변형: `:380` 전 문제 x 전 유형을 **한 번의 `g.samples`** -> **`:447`** 에서만 저장
즉 진행 중 단계를 끊으면 **완료된 문제까지 전부 잃는다**(이번 사고에서 선별 미완으로 산출물 0).
그래서 상한 도달 시 기본은 **회수 + 경고 + 계속**이고, 실제 종료는 `--hard-kill` 을 명시할 때만
한다. `--hard-kill` 이면 순서는 **rsync 회수 -> sha256 기록 -> destroy** 다(지시).

실행:  .venv/Scripts/python.exe experiments/vast/watchdog.py --iid <id> --max-usd 3.0 --cap-usd 8.5
정지:  .venv/Scripts/python.exe experiments/vast/watchdog.py --stop --iid <id>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "runpod"))

import launch_vast as lv

PIDDIR = HERE.parent / "results" / "vast" / "_watchdog"


def pidfile(iid):
    return PIDDIR / ("%d.pid" % iid)


def settled_spend():
    """**정산된 실지출만** 센다 — 미정산 `worst_usd` 예약은 더하지 않는다(사고 A)."""
    return sum(float(r.get("cost_usd") or 0) for r in lv.ledger_runs())


def fetch_all(iid, job, log):
    """원격 산출물을 전부 회수하고 sha256 을 기록한다. 실패해도 예외를 올리지 않는다."""
    try:
        import launch as RP
    except Exception as e:
        log("회수 불가(런처 모듈 import 실패 %s)" % type(e).__name__)
        return []
    it = lv.instance(iid) or {}
    host, port = it.get("ssh_host"), it.get("ssh_port")
    if not host or not port:
        log("회수 불가(ssh 주소 없음)")
        return []
    rundir = HERE.parent / "results" / "vast" / job / str(iid)
    rundir.mkdir(parents=True, exist_ok=True)
    try:
        RP.fetch_out(host, int(port), "/workspace/out", rundir)
    except Exception as e:
        log("fetch_out 실패 %s %s" % (type(e).__name__, str(e)[:120]))
    got = []
    for p in sorted(rundir.rglob("*")):
        if p.is_file():
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            got.append(dict(path=str(p.relative_to(rundir)), bytes=p.stat().st_size, sha256=h))
            log("  회수 %-46s %8d B  sha256 %s" % (p.name, p.stat().st_size, h[:16]))
    (rundir / "_watchdog_fetch.json").write_text(
        json.dumps(got, ensure_ascii=False, indent=1), encoding="utf-8")
    log("회수 파일 **%d개** · 목록 %s" % (len(got), rundir / "_watchdog_fetch.json"))
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iid", type=int, required=True)
    ap.add_argument("--job", default="labelgen32k")
    #  **두 단계 상한** (감독관 2026-11-20): 소프트는 경고만, 하드만 종료한다.
    #  이유: hard-kill 없음이면 런처가 죽을 때 과금이 무한히 계속되고,
    #  반대로 소프트에서 끊으면 원자적 단계(genlab_v2.py:380->447) 가 전손된다.
    ap.add_argument("--warn-usd", type=float, default=None,
                    help="**경고만** — 이 인스턴스 지출이 넘으면 회수+경고하고 계속 돈다")
    ap.add_argument("--hard-cap-usd", type=float, default=10.8,
                    help="**종료** — 정산누적+경과분이 넘으면 회수->sha256->destroy")
    ap.add_argument("--hard-max-hours", type=float, default=3.0,
                    help="**종료** — 수명이 넘으면 회수->sha256->destroy")
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--no-hard-kill", action="store_true",
                    help="하드 조건에서도 종료하지 않는다(진단용). 기본은 종료한다.")
    ap.add_argument("--stop", action="store_true", help="돌고 있는 워치독을 끊는다")
    a = ap.parse_args()

    PIDDIR.mkdir(parents=True, exist_ok=True)
    pf = pidfile(a.iid)
    if a.stop:
        if not pf.is_file():
            print("[watchdog] PID 파일 없음 — 돌고 있지 않다")
            return 0
        pid = int(pf.read_text().strip())
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception as e:
            print("[watchdog] kill 실패 %s" % type(e).__name__)
        time.sleep(2)
        alive = True
        try:
            os.kill(pid, 0)
        except Exception:
            alive = False
        print("[watchdog] pid %d -> %s" % (pid, "**아직 살아있다**" if alive else "종료 확인"))
        if not alive:
            pf.unlink(missing_ok=True)
        return 0 if not alive else 1

    pf.write_text(str(os.getpid()), encoding="utf-8")
    logp = HERE.parent / "results" / ("vast_wd_%d.log" % a.iid)   # **인스턴스별 파일**

    def log(m):
        line = "[watchdog %s] %s" % (time.strftime("%H:%M:%S"), m)
        print(line, flush=True)
        with logp.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    t0 = time.time()
    price = None
    hit = None
    log("시작 iid %d · pid %d · **경고선** %s · **하드** 누적 $%.2f 또는 수명 %.1fh · 종료 %s"
        % (a.iid, os.getpid(), ("$%.2f" % a.warn_usd) if a.warn_usd else "없음",
           a.hard_cap_usd, a.hard_max_hours, "안 함(진단)" if a.no_hard_kill else "**함**"))
    log("두 단계: 경고선은 회수+경고만(원자적 단계 전손 방지) · 하드는 회수->sha256->destroy.")
    while True:
        try:
            d = lv.api("/api/v1/instances", base="https://console.vast.ai")
            ins = [i for i in (d.get("instances") or []) if int(i.get("id") or 0) == a.iid]
        except Exception as e:
            log("조회 실패 %s — 계속" % type(e).__name__)
            time.sleep(a.poll)
            continue
        if not ins:
            log("인스턴스 없음 -> 런처가 종료한 것으로 보고 끝낸다")
            pf.unlink(missing_ok=True)
            return 0
        it = ins[0]
        if price is None:
            price = float(it.get("dph_total") or 0) or None
        #  **인스턴스 실제 시작시각으로 센다** (2026-11-20 지시). 워치독 자기 시작시각으로 재면
        #  교체할 때마다 카운터가 리셋돼 이미 쓴 돈이 누락된다(교체로 $1.21 누락 사고).
        #  `start_date` 는 Vast 가 주는 epoch 이고 `uptime_mins` 와 일치함을 확인했다.
        sd = it.get("start_date")
        if sd:
            hrs = (time.time() - float(sd)) / 3600.0
            basis = "인스턴스"
        else:                      # 폴백: 필드가 없으면 워치독 시작시각(과소 집계 가능)
            hrs = (time.time() - t0) / 3600.0
            basis = "워치독(폴백)"
        usd = (price or 0) * hrs
        led = settled_spend() + usd
        #  하드 조건 — 종료한다
        hard = None
        if hrs > a.hard_max_hours:
            hard = "수명 %.2fh > 하드 %.1fh" % (hrs, a.hard_max_hours)
        elif led > a.hard_cap_usd:
            hard = "정산누적+경과 $%.2f > 하드 캡 $%.2f" % (led, a.hard_cap_usd)
        #  소프트 조건 — 경고만
        soft = None
        if hard is None and a.warn_usd is not None and usd > a.warn_usd:
            soft = "지출 $%.2f > 경고선 $%.2f" % (usd, a.warn_usd)

        if hard is not None:
            log("**하드 상한 도달** %s" % hard)
            log("-> 회수 -> sha256 -> destroy 순서로 간다")
            got = fetch_all(a.iid, a.job, log)
            if a.no_hard_kill:
                log("--no-hard-kill 이라 종료하지 않는다(진단용). 과금 계속 — 즉시 판단 필요.")
            else:
                log("회수 %d개 확인 -> 종료한다" % len(got))
                log("destroy -> %s" % lv.destroy(a.iid))
                pf.unlink(missing_ok=True)
                return 1
        elif soft is not None:
            if hit is None:
                hit = time.time()
                log("**경고선 도달(종료하지 않는다)** %s" % soft)
                log("-> 산출물만 회수해 둔다. 단계가 원자적이라 여기서 끊으면 전손이다.")
                fetch_all(a.iid, a.job, log)
            else:
                log("경고선 초과 유지 · %.2fh · $%.2f · 누적 $%.2f (하드까지 $%.2f · %.2fh)"
                    % (hrs, usd, led, a.hard_cap_usd - led, a.hard_max_hours - hrs))
        else:
            hit = None
            log("%s · %.2fh(%s) · $%.2f%s · 누적 $%.2f (하드 $%.2f / %.1fh · 남은 $%.2f)"
                % (it.get("actual_status"), hrs, basis, usd,
                   ("/%.2f" % a.warn_usd) if a.warn_usd else "", led,
                   a.hard_cap_usd, a.hard_max_hours, a.hard_cap_usd - led))
        time.sleep(a.poll)


if __name__ == "__main__":
    raise SystemExit(main())
