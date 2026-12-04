#!/usr/bin/env bash
# MEDI-MERCY 웹을 EC2에 올린다.
#   EC2_HOST=새IP tools/deploy_web.sh
# 1) 웹 데이터와 업로드 칸(7일)을 새로 만든다  2) 파일을 올린다  3) 서비스를 다시 띄우고 확인한다
set -euo pipefail
HOST="${EC2_HOST:?EC2_HOST=공인IP 를 넣는다}"
KEY="${EC2_KEY:-<KEY.pem>}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
W="$ROOT/web"
SSH=(ssh -i "$KEY" -o BatchMode=yes -o StrictHostKeyChecking=accept-new "ec2-user@$HOST")

python3 "$ROOT/tools/build_web_data.py" "${RUN:-kermany}"
"${SSH[@]}" 'mkdir -p ~/cxr-web/templates ~/cxr-web/static/data ~/cxr-web/static/img ~/cxr-web/private && chmod 700 ~/cxr-web/private'
scp -q -i "$KEY" "$W/app.py" "ec2-user@$HOST:cxr-web/app.py"
scp -q -i "$KEY" "$W/templates/index.html" "ec2-user@$HOST:cxr-web/templates/index.html"
scp -q -i "$KEY" "$W/static/data/pipelines.json" "ec2-user@$HOST:cxr-web/static/data/"
[ -f "$W/static/img/hero.jpg" ] && scp -q -i "$KEY" "$W/static/img/hero.jpg" "ec2-user@$HOST:cxr-web/static/img/"
scp -q -i "$KEY" "$W/private/upload_slots.json" "ec2-user@$HOST:cxr-web/private/"
"${SSH[@]}" 'chmod 600 ~/cxr-web/private/upload_slots.json
  sudo sed -i "s/--timeout 120/--timeout 1900/" /etc/systemd/system/cxr-web.service
  sudo systemctl daemon-reload && sudo systemctl restart cxr-web && sleep 3 && systemctl is-active cxr-web'
for u in / /health /api/data; do curl -s -m 10 -o /dev/null -w "$u %{http_code}\n" "http://$HOST:8000$u"; done
curl -s -m 10 "http://$HOST:8000/api/data" | grep -q put_url && { echo "[경고] 서명된 업로드 주소가 노출됐다"; exit 1; } || echo "업로드 주소 비노출 확인"
echo "열기: http://$HOST:8000"
