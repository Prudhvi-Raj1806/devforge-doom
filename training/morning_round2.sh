#!/bin/sh
# Round 2:  sh training/morning_round2.sh <best> <second> <third>   (candidate names like f_kg_1-polish2)
cd "$(dirname "$0")/.."
  B=$1; for t in 0.6 1.0; do .venv/bin/python training/export.py checkpoints/final/${B#f_}.pt candidates/${B}_t$t/ --temperature $t > /dev/null; done
  .venv/bin/python training/export.py checkpoints/final/${1#f_}.pt candidates/ens_top3/ --temperature 0.8 --ensemble checkpoints/final/${2#f_}.pt,checkpoints/final/${3#f_}.pt > /dev/null
  .venv/bin/python training/export.py checkpoints/final/${B#f_}.pt candidates/${B}_pistol/ --temperature 0.8 --pistol-mask > /dev/null
  SOUPS=$(.venv/bin/python training/build_soups.py 2>/dev/null | tail -1); echo "soups: $SOUPS"
  L="r11_1m,$1,$2,$3,${B}_t0.6,${B}_t1.0,${B}_pistol,ens_top3${SOUPS:+,$SOUPS}"
  # AWS in parallel: same candidates, different fresh seeds (9 real + 6 per generated tier, from 9000)
  echo "$L" | tr ',' '\n' | sed 's#^#candidates/#' > /tmp/round2_list.txt
  SCREEN_OUT=results/aws_round2 SCREEN_OFFSET=9000 SCREEN_REAL_SEEDS=9 SCREEN_GEN_SEEDS=6 sh training/aws_screen.sh /tmp/round2_list.txt > logs/round2_aws.log 2>&1 &
  AWS_PID=$!
  SEED_OFFSET=8000 SEEDS_PER_JOB=2 bash training/gha_eval.sh "$L"
  wait $AWS_PID; echo "== AWS round 2 (seeds 9000+) =="; tail -14 logs/round2_aws.log
