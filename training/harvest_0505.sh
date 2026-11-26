#!/bin/sh
# Final AWS harvest before the 05:20 IST self-termination.
cd "$(dirname "$0")/.."
while [ "$(date +%H%M)" -lt 0505 ] || [ "$(date +%H)" -gt 12 ]; do sleep 60; done
mkdir -p checkpoints/remote/aws_final
for ip in $(awk '{print $3}' remote/aws_hosts.txt | sort -u); do
  timeout 120 ssh -i ~/.ssh/doom_amd -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 ubuntu@$ip 'for d in ~/doom/checkpoints/*/; do n=$(basename $d); [ -f $d/latest.pt ] && cp $d/latest.pt ~/out/${n}_latest.pt; done' 2>/dev/null
  timeout 120 scp -q -i ~/.ssh/doom_amd -o ConnectTimeout=20 "ubuntu@$ip:~/out/*_latest.pt" checkpoints/remote/aws_final/ 2>/dev/null && echo "harvested $ip"
done
echo HARVEST_DONE
