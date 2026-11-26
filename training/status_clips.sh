#!/bin/sh
# Every 5 min: export the newest checkpoint of RUN and record a tiny low-res clip of it.
#   nohup sh training/status_clips.sh r4_ppo > logs/status_clips.log 2>&1 &
cd "$(dirname "$0")/.."
RUN=${1:-r4_ppo}; MAPS="freedoom2/MAP01 freedoom2/MAP07 my_way_home freedoom2/MAP03 gen:training/gen/bench_d35/t3"
mkdir -p replays/status
i=0
while true; do
  set -- $MAPS; n=$(( i % $# + 1 )); eval MAP=\${$n}
  STAMP=$(date +%H%M); STEP=$(grep ^step logs/$RUN.log | tail -1 | sed -E 's/step=([0-9]+).*/\1/')
  if .venv/bin/python training/export.py checkpoints/$RUN/latest.pt candidates/_status/ > /dev/null 2>&1 && \
     nice -n 10 .venv/bin/python training/record.py --agent candidates/_status --maps "$MAP" --max-steps 240 \
       --speed 8 --scale 0.5 --crf 34 --seed $i --out replays/status/${STAMP}_${RUN}_${STEP}.mp4 > /tmp/status_rec.txt 2>&1; then
    ln -sf ${STAMP}_${RUN}_${STEP}.mp4 replays/status/latest.mp4
    echo "$STAMP step=$STEP map=$MAP $(head -1 /tmp/status_rec.txt)"
  else
    echo "$STAMP FAILED: $(tail -2 /tmp/status_rec.txt)"
  fi
  ls -t replays/status/*_*.mp4 2>/dev/null | tail -n +25 | xargs rm -f   # keep last 24 (~2h)
  i=$((i + 1)); sleep 300
done
