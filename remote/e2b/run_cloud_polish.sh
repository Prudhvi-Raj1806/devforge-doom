#!/bin/bash
# Bounded cloud trial: install, train MINUTES (default 50), then write the checkpoint into ./results/ for return.
set -e
MIN=${MINUTES:-50}; cd "$(dirname "$0")"
tar xzf doom_bundle.tgz && cp init.pt doom/remote/ && { [ -f init_rgb.pt ] && cp init_rgb.pt doom/remote/ || true; }
# venv inside the working dir: some sandboxes have a read-only $HOME/.local
python3 -m venv "$PWD/.venv" && . "$PWD/.venv/bin/activate"
pip install -q "vizdoom==1.3.3" "gymnasium==1.4.0" numpy pygame-ce
pip install -q torch --index-url https://download.pytorch.org/whl/cpu
# headless sandboxes: no X display -> SDL dummy video/audio drivers
unset DISPLAY; export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
export PYTHONPATH=$PWD/doom/env:$PWD/doom
NCPU=$(nproc); W=$(( NCPU > 2 ? NCPU - 1 : 2 )); RUN=cloud_${TAG:-x}
cd doom && timeout ${MIN}m python3 training/ppo.py --run $RUN --init remote/init.pt --workers $W --total-steps 3e7 \
  --maps mixed --lr 1e-4 --entropy 0.002 --entropy-end 0.001 --seed ${SEED:-681} > ../train_$RUN.log 2>&1 || true
cd .. && mkdir -p results && cp doom/checkpoints/$RUN/latest.pt results/${RUN}_latest.pt && base64 < results/${RUN}_latest.pt > results/${RUN}_latest.pt.b64
tail -3 train_$RUN.log; ls -la results   # .b64 = text copy if the platform can't return binary files
