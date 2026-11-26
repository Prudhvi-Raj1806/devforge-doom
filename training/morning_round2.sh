#!/bin/sh
# Round 2:  sh training/morning_round2.sh <best> <second> <third>   (candidate names like f_kg_1-polish2)
cd "$(dirname "$0")/.."
  B=$1; for t in 0.6 1.0; do .venv/bin/python training/export.py checkpoints/final/${B#f_}.pt candidates/${B}_t$t/ --temperature $t > /dev/null; done
  .venv/bin/python training/export.py checkpoints/final/${1#f_}.pt candidates/ens_top3/ --temperature 0.8 --ensemble checkpoints/final/${2#f_}.pt,checkpoints/final/${3#f_}.pt > /dev/null
  SEED_OFFSET=6000 SEEDS_PER_JOB=2 bash training/gha_eval.sh "r11_1m,$1,$2,${B}_t0.6,${B}_t1.0,ens_top3" 2>&1 | tail -14
