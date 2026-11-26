#!/bin/sh
# Every 20 min: ping both codespaces (prevents idle shutdown), log their latest training line,
# and harvest their latest checkpoints into checkpoints/remote/cs/ (so a quota stop loses <20 min).
cd "$(dirname "$0")/.."
mkdir -p checkpoints/remote/cs checkpoints/remote/aws
while true; do
  for cs in doom1-697q7jjq9rjf4vrx doom2-g45jx9gjjxx72pw9j; do
    echo "$(date +%H:%M) $cs $(timeout 60 gh codespace ssh -c $cs -- 'grep -h ^step ~/doom/logs/*.log | tail -1 | cut -c1-90' 2>&1 | tail -1)"
    timeout 120 gh codespace cp -e -c $cs 'remote:~/out/*_latest.pt' checkpoints/remote/cs/ > /dev/null 2>&1 && echo "  harvested $cs"
  done
  # AWS instances: harvest ~/out/*_latest.pt
  for ip in $(awk '{print $3}' remote/aws_hosts.txt 2>/dev/null); do
    timeout 120 scp -q -i ~/.ssh/doom_amd -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 "ubuntu@$ip:~/out/*_latest.pt" checkpoints/remote/aws/ 2>/dev/null && echo "  harvested aws $ip"
  done
  sleep 1200
done
