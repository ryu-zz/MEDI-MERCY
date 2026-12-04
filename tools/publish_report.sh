#!/usr/bin/env bash
# 엔진 결과(report.json / report.html)를 EC2 웹의 static/reports/에 넣는다.
# EC2 역할은 S3를 읽을 수 없어서, 내 PC에서 받아 scp로 올린다.
#
#   tools/publish_report.sh                # engine_results/kermany/latest.json 이 가리키는 결과
#   tools/publish_report.sh mydata         # engine_results/mydata/latest.json
#   EC2_HOST=1.2.3.4 tools/publish_report.sh   # EC2를 다시 켜서 IP가 바뀌었을 때
set -euo pipefail
RUN="${1:-kermany}"
PROFILE="${AWS_PROFILE:-aws-say3-13}"
BUCKET="aws-say3-student-dataset"
PREFIX="students/aws-say3-13/P1/cxr"
HOST="${EC2_HOST:-<EC2_PUBLIC_IP>}"
KEY="${EC2_KEY:-<KEY.pem>}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

aws s3 cp "s3://$BUCKET/$PREFIX/engine_results/$RUN/latest.json" "$TMP/latest_meta.json" --profile "$PROFILE" --quiet
RESULT_PREFIX="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["prefix"])' "$TMP/latest_meta.json")"
aws s3 cp "s3://$BUCKET/${RESULT_PREFIX}report.json" "$TMP/latest.json" --profile "$PROFILE" --quiet
aws s3 cp "s3://$BUCKET/${RESULT_PREFIX}report.html" "$TMP/latest.html" --profile "$PROFILE" --quiet
python3 -c 'import json,sys;r=json.load(open(sys.argv[1]));print("추천", r["recommendation"]["name"], "|", r["audit"]["images_usable"], "장 |", r["minutes"], "분")' "$TMP/latest.json"

scp -q -i "$KEY" "$TMP/latest.json" "$TMP/latest.html" "$TMP/latest_meta.json" "ec2-user@${HOST}:cxr-web/static/reports/"
curl -s -m 10 "http://${HOST}:8000/api/report" | python3 -c 'import json,sys;d=json.load(sys.stdin);print("웹 반영:", d.get("_source"), d["recommendation"]["name"])'
