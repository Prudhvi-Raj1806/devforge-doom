#!/bin/sh
# If unplugged and battery < 25%: stop M4 training (checkpoints are on disk) so the Mac survives for the morning.
while true; do
  b=$(pmset -g batt | sed -n 2p); pct=$(echo "$b" | grep -oE '[0-9]+%' | tr -d %)
  if echo "$b" | grep -q discharging && [ "${pct:-100}" -lt 25 ]; then
    echo "$(date +%H:%M) battery $pct% discharging -> stopping M4 training" >> logs/battery_guard.log
    pkill -f "training/ppo.py --run r1"
  fi
  sleep 120
done
