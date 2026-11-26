#!/bin/sh
# Keep an M4 PPO run alive until 05:15 IST: on exit, resume from its own latest.pt.
#   sh training/m4_supervise.sh <run> <nice> "<ppo args incl. --init>"
cd "$(dirname "$0")/.."
RUN=$1; NICE=$2; ARGS=$3
while [ "$(date +%H%M)" -lt 0515 ] || [ "$(date +%H)" -gt 12 ]; do
  A="$ARGS"; [ -f checkpoints/$RUN/latest.pt ] && { cp checkpoints/$RUN/latest.pt checkpoints/pool/${RUN}_resume.pt; A="$(echo "$ARGS" | sed 's#--init [^ ]*##') --init checkpoints/pool/${RUN}_resume.pt"; }
  nice -n $NICE .venv/bin/python training/ppo.py --run $RUN $A >> logs/$RUN.log 2>&1
  echo "$(date +%H:%M) $RUN exited, restarting" >> logs/m4_supervisor.log; sleep 10
done
