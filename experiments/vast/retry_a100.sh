#!/usr/bin/env bash
#  #M5-REVAL — **A100 80GB 급 오퍼가 뜰 때까지** 재시도한다. (감독관 결정 2026-11-20 14:0x)
#
#  왜 루프인가: 13:16 dry-run 에는 A100 PCIE 80GB $0.869/h(추정 2.9h)가 있었는데 13:50 에는
#  사라졌다. 오퍼 회전이 빠르므로 조건을 만족하는 것이 다시 뜰 때까지 기다린다.
#  **실패 시도는 무료다** — `--max-run-usd` 필터가 0개를 남기면 런처가 인스턴스를 만들기
#  **전에** SystemExit 한다(launch_vast.py 의 후보 필터가 생성 루프보다 앞에 있다).
#
#  조건 (감독관 지정):
#    * 라벨 + greedy 총 추정 <= 원장 남은 분의 85% = $2.664
#      -> A100 80GB(추정 라벨 2.9h + greedy 0.30h)이면 단가 **<= $0.826/h**
#      -> 런처 필터는 `가격 x 수명` 이므로 수명 3.5h 에서 `--max-run-usd 2.89` = 그 단가 상한
#    * 완료 예상 <= 18:30 — 14:45 에 잡아도 라벨 2.9h + greedy 0.3h + 로컬 0.33h = ~18:25
#  마감: **14:45** 까지 못 잡으면 멈추고 보고한다(감독관 지정).
#
#  이미지: pytorch/pytorch (vastai/base-image 는 SSH 키 주입을 깬다 — 13:17 사고)
set -u
cd /c/side/aimo-interp-log
PY=.venv/Scripts/python.exe
LOG=experiments/results/vast_m5_retry.log
DEADLINE_HHMM=1445
PIDX=$($PY -c "
import json;d=json.load(open('audit/probe_mechanism/math5_reval_sel.json',encoding='utf-8'));print(','.join(map(str,sorted(d['pidx']))))")

echo "[$(date +%H:%M:%S)] 재시도 루프 시작 · 단가 <= \$0.826/h · 마감 ${DEADLINE_HHMM} · pidx $(echo $PIDX | tr ',' '\n' | wc -l)개" >> $LOG
i=0
while true; do
  NOW=$(date +%H%M)
  if [ "$NOW" -ge "$DEADLINE_HHMM" ]; then
    echo "[$(date +%H:%M:%S)] **마감 도달** — 시도 $i 회 모두 조건 미달. 멈춘다." >> $LOG
    exit 3
  fi
  i=$((i+1))
  OUT=/tmp/m5_try$i.log
  VAST_IMAGE="pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime" $PY experiments/vast/launch_vast.py \
    --job labelgen32k --max-hours 3.5 --max-run-usd 2.89 --tries 2 \
    --job-env "LG_MODEL=Skywork/Skywork-OR1-Math-7B" --job-env "LG_N=814" \
    --job-env "LG_OFFSET=0" --job-env "LG_K=8" --job-env "LG_CAP=32768" \
    --job-env "LG_SEQS=32" --job-env "LG_SMOKE=256" --job-env "LG_NO_HF=1" \
    --job-env "LG_VLLM=0.31.0" --job-env "LG_PIDX=$PIDX" > $OUT 2>&1
  RC=$?
  if grep -q "인스턴스 생성" $OUT; then
    IID=$(grep -oE "인스턴스 생성 \*\*[0-9]+" $OUT | grep -oE "[0-9]+" | tail -1)
    echo "[$(date +%H:%M:%S)] #$i **잡았다** iid=$IID (rc=$RC)" >> $LOG
    grep -E "후보1|실행 상한" $OUT >> $LOG
    cp $OUT experiments/results/vast_m5reval3.log
    echo "$IID" > /tmp/m5_iid.txt
    exit 0
  fi
  LEFT=$(grep -oE "-> [0-9]+개 남음" $OUT | tail -1)
  echo "[$(date +%H:%M:%S)] #$i 조건 미달 ${LEFT:-(필터 로그 없음)} rc=$RC" >> $LOG
  sleep 75
done
