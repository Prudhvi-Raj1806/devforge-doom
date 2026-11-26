#!/bin/sh
# 03:00 IST decision gate: export each arm's latest and run 10-seed paired GHA eval (seeds 7000+) vs r11_1m.
cd "$(dirname "$0")/.."
while [ "$(date +%H%M)" -lt 0300 ] || [ "$(date +%H)" -gt 12 ]; do sleep 60; done
S="-i $HOME/.ssh/doom_amd -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15"
G=checkpoints/gate; mkdir -p $G
cp checkpoints/r14_bc/latest.pt $G/r14_bc.pt; cp checkpoints/r11_polish/latest.pt $G/r11_now.pt
for pair in "18.202.18.109 ev_key10_a" "54.170.39.75 ev_key10_b" "16.179.205.52 cur_t34_a" "16.179.121.88 cur_t34_b" "13.51.166.7 aux_a" "13.53.187.140 aux_b" "18.170.121.246 stk_a" "3.8.234.54 stk_b"; do
  set -- $pair; timeout 120 scp -q $S ubuntu@$1:~/doom/checkpoints/$2/latest.pt $G/$2.pt || echo "pull failed $2"; done
n=0; for ip in $(awk '{print $3}' logs/aws_fleet_hosts.txt | head -3); do
  timeout 120 scp -q $S "ubuntu@$ip:~/out/aws_*_latest.pt" $G/ 2>/dev/null; done
for f in $G/aws_*_latest.pt; do [ -f "$f" ] && mv "$f" $G/fleet$n.pt && n=$((n+1)); done
L=r11_1m; for f in $G/*.pt; do c=g_$(basename $f .pt); .venv/bin/python training/export.py $f candidates/$c/ --temperature 0.8 >/dev/null 2>&1 && L="$L,$c"; done
echo "gate candidates: $L"
SEED_OFFSET=7000 SEEDS_PER_JOB=2 bash training/gha_eval.sh "$L" 2>&1 | tail -16
echo GATE_DONE
