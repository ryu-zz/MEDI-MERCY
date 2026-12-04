#!/bin/bash
# MEDI-MERCY STEP 6c가 끝나면 SageMaker Space(aws-say3-13)를 멈춘다.
#
# 끝났다는 신호: S3에 lungcrop_multiarch/freeze.json이 생기고, 그 안의 계획 해시가
# 사전 등록(plan.json)과 같을 때. 이 파일은 노트북 5번 셀(동결)이 쓴다.
#
# 안전장치
#   - 이 Space 하나만 멈춘다 (공유 계정이라 이름을 고정한다)
#   - 45분 동안 S3에 새 결과가 하나도 안 올라오면 학습이 멈춘 것으로 보고 멈춘다
#     (가장 긴 학습 1회가 10분 안팎이라 충분한 여유다)
#   - Space를 멈춰도 홈 폴더(~/p1)와 S3는 그대로 남는다. /tmp만 비워진다
#
# 로컬에서:  LOCAL=1 bash stop_space_when_done.sh
# Space에서: nohup bash stop_space_when_done.sh > ~/stop_space.log 2>&1 &
set -u
if [ -n "${LOCAL:-}" ]; then
  export AWS_PROFILE=aws-say3-13
fi
export AWS_DEFAULT_REGION=ap-northeast-2

BUCKET=aws-say3-student-dataset
PREFIX=students/aws-say3-13/P1/cxr/lungcrop_multiarch
DOMAIN=d-0d9er6dfqlbf
SPACE=aws-say3-13
STALL_SECONDS=2700
POLL_SECONDS=120
LOG=${STOP_SPACE_LOG:-/tmp/stop_space.log}

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

latest_upload() {
  aws s3api list-objects-v2 --bucket "$BUCKET" --prefix "$PREFIX/" \
    --query 'max_by(Contents, &LastModified).LastModified' --output text 2>/dev/null
}

read_hash() {
  aws s3 cp "s3://$BUCKET/$PREFIX/$1" - 2>/dev/null | python3 -c '
import json, sys
try:
    print(json.load(sys.stdin).get("plan_hash", ""))
except Exception:
    print("")'
}

PLAN_HASH=$(read_hash plan.json)
if [ -z "$PLAN_HASH" ]; then
  log "plan.json을 읽지 못했다. 종료한다 (Space는 건드리지 않음)"
  exit 1
fi
log "감시 시작 — 계획 $PLAN_HASH, Space $SPACE"

last_seen=$(latest_upload)
last_change=$(date +%s)
reason=""
while true; do
  if [ "$(read_hash freeze.json)" = "$PLAN_HASH" ]; then
    log "동결(freeze.json) 확인. 마지막 업로드가 끝나도록 3분 기다린다"
    sleep 180
    reason="학습과 차단 실험 완료"
    break
  fi
  now_seen=$(latest_upload)
  if [ "$now_seen" != "$last_seen" ]; then
    last_seen=$now_seen
    last_change=$(date +%s)
    log "진행 중 — 마지막 업로드 $now_seen"
  fi
  if [ $(( $(date +%s) - last_change )) -gt $STALL_SECONDS ]; then
    reason="45분 동안 새 결과 없음 (멈춘 것으로 판단)"
    break
  fi
  sleep $POLL_SECONDS
done

status=$(aws sagemaker describe-app --domain-id "$DOMAIN" --space-name "$SPACE" \
  --app-type JupyterLab --app-name default --query Status --output text 2>&1)
log "Space 앱 상태: $status"
if [ "$status" != "InService" ]; then
  log "이미 멈췄거나 멈추는 중이다. 할 일 없음"
  exit 0
fi
if aws sagemaker delete-app --domain-id "$DOMAIN" --space-name "$SPACE" \
     --app-type JupyterLab --app-name default >> "$LOG" 2>&1; then
  log "Space 중지 요청 완료 — 이유: $reason"
else
  log "Space 중지 실패 — 권한이 없을 수 있다. Studio에서 직접 Stop 해야 한다"
  exit 1
fi
