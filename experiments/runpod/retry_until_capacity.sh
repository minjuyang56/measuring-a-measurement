#!/usr/bin/env bash
#  RunPod 재고가 생길 때까지 반복 시도한다.
#  **2026-11-20**: pidx 를 '선정 60 전체' -> **남은 것만** 으로 바꿨다. 전체를 넘기면
#  이미 라벨이 있는 20문제를 다시 생성하고, 같은 문제가 계통 실행 둘에 생겨
#  채점기의 중복 규칙(임의 선택 금지 -> 그 문제를 버린다)이 **기존 라벨을 날린다**.
#  그리고 Vast A100 \$0.869/h 가 RunPod H100 \$2.89/h 보다 싸므로 이 루프의 우선순위는 낮다.
#  재고 창이 10분 수준으로 짧아서(02:56 L40S 있음 -> 03:11 전부 없음) 단발 시도로는 못 잡는다.
#  실패 1회 비용은 약 $0.03(파드 생성 시도만). 성공하면 런처가 그대로 본실행으로 들어간다.
#  **CUDA 가드는 기본값(12.9,13.0)을 쓴다** — 12.4 호스트를 통과시켜 $0.18 을 날린 적이 있다.
set -u
cd /c/side/aimo-interp-log
PY=.venv/Scripts/python.exe
LOG=experiments/results/val60_retry.log
MAXTRY=${MAXTRY:-80}
SLEEP=${SLEEP:-300}
TSP=$($PY -c "
import json; print(','.join(map(str,json.load(open('audit/probe_mechanism/val60_remaining.json',encoding='utf-8'))['remaining'])))")
echo "[$(date +%H:%M:%S)] 재시도 루프 시작 · 최대 $MAXTRY회 · 간격 ${SLEEP}s" >> $LOG
for i in $(seq 1 $MAXTRY); do
  OUT=/tmp/val60_try$i.log
  $PY experiments/runpod/launch.py --job labelgen32k --max-hours 8.0 \
    --job-env "LG_MODEL=Skywork/Skywork-OR1-Math-7B" --job-env "LG_N=814" \
    --job-env "LG_OFFSET=0" --job-env "LG_K=8" --job-env "LG_CAP=32768" \
    --job-env "LG_SEQS=32" --job-env "LG_SMOKE=256" --job-env "LG_NO_HF=1" \
    --job-env "LG_PIDX=$TSP" > $OUT 2>&1
  RC=$?
  if grep -q "파드 생성" $OUT; then
    POD=$(grep -oE "파드 생성 [a-z0-9]+" $OUT | head -1)
    echo "[$(date +%H:%M:%S)] #$i **성공** $POD (rc=$RC)" >> $LOG
    cp $OUT /tmp/val60_run.log
    tail -3 $OUT >> $LOG
    exit 0
  fi
  CUM=$(grep -oE '누적 [$][0-9.]+' "$OUT" | tail -1)
  echo "[$(date +%H:%M:%S)] #$i 용량 없음 · $CUM" >> $LOG
  sleep $SLEEP
done
echo "[$(date +%H:%M:%S)] $MAXTRY회 모두 실패 — 루프 종료" >> $LOG
exit 3
