#!/bin/sh
# One-shot operations board: every compute job + every pending check. Exit-safe, ~30 s.
cd "$(dirname "$0")/.."
echo "OPS BOARD $(date '+%H:%M')  | battery: $(pmset -g batt | sed -n 2p | awk '{print $3,$4}') | swap used: $(sysctl -n vm.swapusage | awk '{print $6}')"
echo "-- M4 training"
for r in r11r_polish r15_polish r16_polish; do pgrep -f "run $r" >/dev/null && s=OK || s=DOWN; echo "  $r $s $(grep ^step logs/$r.log | tail -1 | cut -c1-70)"; done
echo "-- Codespaces (last keepalive)"; grep -E "doom[12]-" logs/codespaces.log | tail -2 | cut -c1-100
echo "   harvested: $(ls checkpoints/remote/cs/*.pt 2>/dev/null | wc -l | tr -d ' ') files, newest $(ls -t checkpoints/remote/cs/*.pt 2>/dev/null | head -1 | xargs -I{} stat -f %Sm -t %H:%M {})"
echo "-- AWS fleet (training = log updated in last 10 min)"
ok=0; tot=0; for ip in $(awk '{print $3}' remote/aws_hosts.txt | sort -u); do tot=$((tot+1)); timeout 40 ssh -i ~/.ssh/doom_amd -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new ubuntu@$ip 'find ~/doom/logs -name "aws_*.log" -mmin -10 | grep -q .' 2>/dev/null && ok=$((ok+1)); done; echo "  $ok/$tot instances training"
echo "-- Kaggle"
for k in v2-7-polish3 v2-1-polish2 v2-8-polish4 v2-3-base2 v2-4-polish2 v2-5-polish v2-6-rgbpolish; do echo "  $k $(timeout 30 .venv/bin/kaggle kernels status sanskarkharya/doom-$k 2>&1 | grep -o '"[^"]*"$')"; done
echo "-- Helpers"
for p in keepalive.sh status_clips.sh live_status.sh caffeinate; do pgrep -f $p >/dev/null && echo "  $p OK" || echo "  $p DOWN"; done
echo "-- Selection pool (fresh seeds, weighted)"; [ -f results/selection.tsv ] && cut -f1-4 results/selection.tsv | tail -8
grep -q POOL_DONE logs/select_pool.log 2>/dev/null && echo "  pool scoring: done" || echo "  pool scoring: running"
echo "-- Errors in logs"; grep -l Traceback logs/r11r_polish.log logs/r14_bc.log 2>/dev/null || echo "  none"
