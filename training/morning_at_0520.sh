#!/bin/sh
cd "$(dirname "$0")/.."
while [ "$(date +%H%M)" -lt 0520 ] || [ "$(date +%H)" -gt 12 ]; do sleep 30; done
sh training/morning.sh > logs/morning.log 2>&1
echo MORNING_DONE >> logs/morning.log
