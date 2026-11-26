"""Run independent PPO continuations on Modal CPU containers (free starter credits).

    cd ~/Yugaantar/doom
    ../modal-venv/bin/modal run --detach remote/modal_train.py --containers 2 --cpus 16 --hours 10
    ../modal-venv/bin/modal volume get doom-ckpts / checkpoints/remote_modal/   # pull results

Each container continues from remote/init.pt with a different seed and writes its latest checkpoint
and log to the "doom-ckpts" volume every iteration batch (~10 min).
"""

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("libgl1", "libglib2.0-0", "libsdl2-2.0-0")
    .pip_install("vizdoom==1.3.3", "gymnasium==1.4.0", "numpy==2.5.5", "opencv-python-headless==5.1.0.95")
    .pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .add_local_dir(ROOT / "env", "/doom/env", copy=True, ignore=["**/__pycache__"])
    .run_commands("pip install -e /doom/env")
    .add_local_dir(ROOT / "training", "/doom/training", ignore=["**/__pycache__", "gen/maps", "gen/shots"])
    .add_local_dir(ROOT / "maps/gen_d35", "/doom/maps/gen_d35")
    .add_local_file(ROOT / "maps/two_rooms.wad", "/doom/maps/two_rooms.wad")
    .add_local_file(ROOT / "remote/init.pt", "/doom/remote/init.pt")          # r9_a, pure PPO (best real)
    .add_local_file(ROOT / "remote/init_rgb.pt", "/doom/remote/init_rgb.pt")  # r8_a, RGB
)
app = modal.App("doom-ppo", image=image)
volume = modal.Volume.from_name("doom-ckpts", create_if_missing=True)


@app.function(cpu=16, memory=16384, timeout=24 * 3600, volumes={"/out": volume})
def train(index: int, cpus: int, hours: float, extra: str = ""):
    import shutil
    import subprocess
    import time

    run = f"modal{index}_{time.strftime('%H%M')}"
    workers = max(2, cpus - 1)
    log = open(f"/out/{run}.log", "w")
    proc = subprocess.Popen(
        ["python", "training/ppo.py", "--run", run, "--init", "remote/init.pt",
         "--workers", str(workers), "--total-steps", "3e7", "--maps", "mixed", "--seed", str(1000 + index),
         "--entropy", "0.005", "--entropy-end", "0.002", *extra.split()],
        cwd="/doom", stdout=log, stderr=subprocess.STDOUT)
    deadline = time.time() + hours * 3600
    while proc.poll() is None and time.time() < deadline:
        time.sleep(600)
        latest = Path(f"/doom/checkpoints/{run}/latest.pt")
        if latest.exists():
            shutil.copy(latest, f"/out/{run}_latest.pt")
        log.flush()
        volume.commit()
    proc.terminate()
    latest = Path(f"/doom/checkpoints/{run}/latest.pt")
    if latest.exists():
        shutil.copy(latest, f"/out/{run}_latest.pt")
    log.close()
    volume.commit()
    return run


@app.local_entrypoint()
def main(containers: int = 2, cpus: int = 16, hours: float = 10.0, extra: str = ""):
    # extra: ';'-separated per-container extra ppo.py args, e.g. "--reward exit=40;--use-rgb"
    variants = (extra.split(";") + [""] * containers)[:containers]
    runs = list(train.starmap([(i, cpus, hours, variants[i]) for i in range(containers)]))
    print("finished:", runs)
