#!/bin/sh
# Rewrites STATUS_LIVE.md every 5 minutes: runs, speed, battery, disk, latest benchmarks.
cd "$(dirname "$0")/.."
while true; do
  {
    echo "# LIVE STATUS — $(date '+%H:%M:%S')"; echo
    echo "## Training runs"; echo '```'
    for f in logs/r*_*.log; do
      pgrep -f "run $(basename $f .log)" >/dev/null && state=RUNNING || state=stopped
      [ $state = RUNNING ] && printf "%-12s %-8s %s\n" "$(basename $f .log)" $state "$(grep ^step $f | tail -1 | cut -c1-110)"
    done; echo '```'
    echo "## Machine"; echo '```'
    pmset -g batt | sed -n 2p; df -h ~ | tail -1 | awk '{print "disk free " $4}'
    memory_pressure | tail -1; echo '```'
    echo "## Ops board"; echo "\`\`\`"; sh training/ops.sh 2>/dev/null; echo "\`\`\`"
    echo "## Newest status clip"; ls -t replays/status/*_*.mp4 2>/dev/null | head -1
    echo "## Latest benchmark files"; echo '```'; ls -t results/*.json | head -5; echo '```'
  } > STATUS_LIVE.md.tmp && mv STATUS_LIVE.md.tmp STATUS_LIVE.md
  sleep 300
done
