#!/bin/bash
# Runs ON an AWS instance (Ubuntu 24.04). Installs once, then starts K independent PPO runs that share the cores.
#   bash aws_go.sh "<variant1>|<variant2>|..."      (each variant = extra ppo.py args)
# Expects ~/doom_bundle.tgz and ~/init.pt (+ optional ~/init_rgb.pt). Checkpoints -> ~/out/<run>_latest.pt every 10 min.
set -e
cd ~
sudo apt-get -qq update >/dev/null && sudo apt-get -qq install -y python3-venv python3-pip libgl1 libglib2.0-0 >/dev/null
[ -d doom ] || tar xzf doom_bundle.tgz
cp init.pt doom/remote/init.pt; [ -f init_rgb.pt ] && cp init_rgb.pt doom/remote/init_rgb.pt
[ -d venv ] || python3 -m venv venv
. venv/bin/activate
pip install -q "vizdoom==1.3.3" "gymnasium==1.4.0" numpy pygame-ce
pip install -q torch --index-url https://download.pytorch.org/whl/cpu
export PYTHONPATH=~/doom/env:~/doom SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy OMP_NUM_THREADS=1
python -c "import vizdoom, torch, doom_env; print('deps ok', vizdoom.__version__, torch.__version__)"
IFS='|' read -ra VARIANTS <<< "$1"
NCPU=$(nproc --all); K=${#VARIANTS[@]}; W=$(( (NCPU - K) / K )); [ $W -lt 2 ] && W=2
mkdir -p ~/out ~/doom/logs
cd ~/doom
i=0
for v in "${VARIANTS[@]}"; do
  run="aws_$(hostname | tr -cd 'a-z0-9' | tail -c 6)_$i"
  setsid nohup bash ~/aws_supervise.sh "$run" $W "$v" > /dev/null 2>&1 < /dev/null &
  echo "started $run workers=$W: $v"
  i=$((i + 1))
done
# copy latest checkpoints to ~/out every 10 min
setsid nohup bash -c 'while true; do sleep 600; for d in ~/doom/checkpoints/aws_*; do [ -f $d/latest.pt ] && cp $d/latest.pt ~/out/$(basename $d)_latest.pt; done; done' > /dev/null 2>&1 < /dev/null &
echo "cpus=$NCPU runs=$K workers/run=$W"
