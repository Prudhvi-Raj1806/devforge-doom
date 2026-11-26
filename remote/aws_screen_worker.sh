#!/bin/bash
# Copied to an isolated screening directory on each host.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$HOME/doom/env:$HOME/doom" SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy

if [[ $1 == prepare ]]; then
    test -x ~/venv/bin/python
    test -f ~/doom/maps/two_rooms.wad
    ln -s ~/doom/maps maps
    ~/venv/bin/python -c 'import vizdoom, torch, doom_env'

    # aws_go puts each supervisor and all of its workers in their own session.
    supervisor='(^|/)(ba)?sh[[:space:]]+[^[:space:]]*aws_supervise\.sh([[:space:]]|$)'
    ppo='(^|/|[[:space:]])python[0-9.]*[[:space:]]+([^[:space:]]*/)?training/ppo\.py([[:space:]]|$)'
    uid=$(id -u)
    stop_tree() {
        local pid=$1 child
        local -a children
        mapfile -t children < <(pgrep -P "$pid" || true)
        kill -TERM "$pid" 2>/dev/null || true
        for child in "${children[@]}"; do stop_tree "$child"; done
    }
    while read -r pid; do
        if [[ $(ps -o sid= -p "$pid" | tr -d ' ') == "$pid" ]]; then
            kill -TERM -- "-$pid" 2>/dev/null || true
        else
            stop_tree "$pid"
        fi
    done < <(pgrep -u "$uid" -f "$supervisor" || true)
    while read -r pid; do stop_tree "$pid"; done < <(pgrep -u "$uid" -f "$ppo" || true)
    for _ in {1..10}; do
        if ! pgrep -u "$uid" -f "$supervisor|$ppo" >/dev/null; then
            nproc
            exit 0
        fi
        sleep 1
    done
    echo 'Training processes still running after SIGTERM' >&2
    exit 1
fi

name=$1
export OMP_NUM_THREADS=1
mkdir -p "results/$name"
for tier in real t1 t2 t3 t4; do
    if [[ $tier == real ]]; then
        maps=bench seeds=${SCREEN_REAL_SEEDS:-3}
    else
        maps="gen:training/gen/bench_d35/$tier" seeds=${SCREEN_GEN_SEEDS:-2}
    fi
    ~/venv/bin/python training/benchmark.py --agent "candidates/$name" --maps "$maps" \
        --seeds "$seeds" --seed-offset ${SCREEN_OFFSET:-5000} --workers 2 --out "results/$name/$tier.json" \
        > "results/$name/$tier.log" 2>&1 || {
        tail -25 "results/$name/$tier.log" >&2
        exit 1
    }
done
