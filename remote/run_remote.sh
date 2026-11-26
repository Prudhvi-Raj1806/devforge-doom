#!/bin/bash
# Continue PPO training on any Linux/macOS box from the bundled checkpoint.
#   tar xzf doom_bundle.tgz && cd doom && bash remote/run_remote.sh [OUT_DIR] [HOURS]
# Copies checkpoints/<run>/latest.pt (+ log) to OUT_DIR every 10 min, e.g. /kaggle/working or /content/drive/MyDrive/doom.
set -e
cd "$(dirname "$0")/.."
OUT=${1:-./out}; HOURS=${2:-11}; mkdir -p "$OUT"
RUN=remote_${TAG:-x}_$(hostname | tr -cd 'a-zA-Z0-9' | cut -c1-12)_$(date +%H%M)
NCPU=$(python3 -c "import os; print(len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count())")
WORKERS=$(( NCPU > 2 ? NCPU - 1 : 2 ))
echo "run=$RUN cpus=$NCPU workers=$WORKERS out=$OUT"
python3 -m pip install -q "vizdoom==1.3.3" "gymnasium>=1.0" "numpy>=2.0" opencv-python-headless
python3 -c "import torch" 2>/dev/null || python3 -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -q -e env
python3 -c "import vizdoom, torch, doom_env; print('deps ok', vizdoom.__version__, torch.__version__)"
mkdir -p logs
timeout "${HOURS}h" python3 training/ppo.py --run "$RUN" --init remote/init.pt --workers "$WORKERS" $EXTRA \
  --total-steps 3e7 --maps mixed --entropy 0.005 --entropy-end 0.002 > "logs/$RUN.log" 2>&1 &
PID=$!
while kill -0 $PID 2>/dev/null; do
  sleep 600
  [ -f "checkpoints/$RUN/latest.pt" ] && cp "checkpoints/$RUN/latest.pt" "$OUT/${RUN}_latest.pt"
  cp "logs/$RUN.log" "$OUT/$RUN.log"
  grep ^step "logs/$RUN.log" | tail -1 | cut -c1-120
done
cp "checkpoints/$RUN/latest.pt" "$OUT/${RUN}_latest.pt"; cp "logs/$RUN.log" "$OUT/"
echo "finished; checkpoint in $OUT"
