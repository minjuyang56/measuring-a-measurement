#!/usr/bin/env bash
#  캐글 벤치 커널이 끝나면 출력을 내려받고 2단계 재집계까지 자동 실행.
#  중복 push 는 하지 않는다 — 상태만 읽는다.
set -u
cd /c/side/aimo-interp-log
PY=.venv/Scripts/python.exe
SLUG=aimo-valbench-skywork-or1-math-7b
LOG=experiments/results/valbench_watch.log
echo "[$(date +%H:%M:%S)] 감시 시작 · slug $SLUG" >> $LOG
for i in $(seq 1 240); do
  ST=$($PY experiments/kaggle/kaggle_h10b.py --status-only \
        --models Skywork/Skywork-OR1-Math-7B --prefix aimo-valbench- 2>&1 \
        | grep -oE 'KernelWorkerStatus\.[A-Z_]+' | tail -1)
  echo "[$(date +%H:%M:%S)] #$i $ST" >> $LOG
  case "$ST" in
    *COMPLETE*)
      echo "[$(date +%H:%M:%S)] COMPLETE -> 출력 회수" >> $LOG
      $PY experiments/kaggle/kaggle_h10b.py --output-only \
          --models Skywork/Skywork-OR1-Math-7B --prefix aimo-valbench- >> $LOG 2>&1
      echo "[$(date +%H:%M:%S)] 2단계 재집계 실행" >> $LOG
      $PY audit/probe_mechanism/bench_verify.py >> $LOG 2>&1
      echo "[$(date +%H:%M:%S)] 끝" >> $LOG
      exit 0 ;;
    *ERROR*|*CANCEL*)
      echo "[$(date +%H:%M:%S)] 실패 상태 $ST -> 로그 회수만" >> $LOG
      $PY experiments/kaggle/kaggle_h10b.py --output-only \
          --models Skywork/Skywork-OR1-Math-7B --prefix aimo-valbench- >> $LOG 2>&1
      exit 2 ;;
  esac
  sleep 180
done
echo "[$(date +%H:%M:%S)] 12시간 초과 — 감시 종료" >> $LOG
exit 3
