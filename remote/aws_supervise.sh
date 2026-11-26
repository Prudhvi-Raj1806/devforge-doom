#!/bin/bash
# Keep one PPO run alive until 23:45 UTC: on any exit, restart from its own latest.pt.
#   bash aws_supervise.sh <run-name> <workers> "<variant args incl. --init remote/init.pt>"
RUN=$1; W=$2; V=$3; END=$(date -u -d "today 23:45" +%s)
cd ~/doom; . ~/venv/bin/activate
export PYTHONPATH=~/doom/env:~/doom SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy OMP_NUM_THREADS=1
n=0
while [ "$(date -u +%s)" -lt "$END" ]; do
  ARGS="$V"
  if [ -f checkpoints/$RUN/latest.pt ]; then cp checkpoints/$RUN/latest.pt ~/resume_$RUN.pt; ARGS="$(echo "$V" | sed "s#--init [^ ]*##") --init $HOME/resume_$RUN.pt"; fi
  python training/ppo.py --run "$RUN" --workers $W --total-steps 1e8 --maps mixed $ARGS >> logs/$RUN.log 2>&1 < /dev/null
  n=$((n + 1)); echo "$(date -u +%H:%M) $RUN exited (restart $n)" >> logs/supervisor.log; sleep 5
done
