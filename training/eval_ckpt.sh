#!/bin/sh
# Export a checkpoint and score it on held-out real maps + held-out generated maps.
#   sh training/eval_ckpt.sh checkpoints/r2_dagger/latest.pt r2_a [workers]
set -e
cd "$(dirname "$0")/.."
CKPT=$1; NAME=$2; W=${3:-4}
PY=.venv/bin/python
$PY training/export.py "$CKPT" "candidates/$NAME/" > /dev/null
$PY training/benchmark.py --agent "candidates/$NAME" --seeds 2 --workers "$W" --out "results/$NAME.json" | grep TOTAL | sed "s/^TOTAL/real /"
for t in t1 t2 t3 t4; do
  $PY training/benchmark.py --agent "candidates/$NAME" --maps "gen:training/gen/bench_d35/$t" --seeds 1 --workers "$W" \
    --out "results/${NAME}_gen_$t.json" | grep TOTAL | sed "s/^TOTAL/gen-$t/"
done
