#!/usr/bin/env python3
"""Chained E2B sandbox training for DOOM PPO.

Each slot runs one sandbox at a time: upload the bundle, the run script and the
latest checkpoint, train for (lifetime - SETUP_MIN) minutes, download the result,
kill the sandbox, then start the next sandbox from that checkpoint until the
deadline (IST) or the credit budget runs out.

  python e2b_train.py --smoke         # one sandbox, 4 min of training, no chaining
  python e2b_train.py --slots 10      # full chained run
"""
import argparse
import concurrent.futures as cf
import datetime as dt
import pathlib
import threading
import time
from zoneinfo import ZoneInfo

from e2b import Sandbox

IST = ZoneInfo("Asia/Kolkata")
HOME = pathlib.Path.home()
DOOM = HOME / "Yugaantar/doom"
E2B = DOOM / "remote/e2b"
CKPT_DIR = DOOM / "checkpoints/remote/e2b"
LOG_DIR = DOOM / "logs"
W = "/home/user/w"  # working dir inside the sandbox
SETUP_MIN = 8  # pip install + torch CPU wheel + bundle unpack, before training starts
MIN_ROUND_MIN = 15  # below this, a round is not worth starting
POLL_S = 90
CPU_USD_H = 0.000014 * 3600  # published $/vCPU-second, per hour
GIB_USD_H = 0.0000045 * 3600  # published $/GiB-second, per hour

LOCK = threading.Lock()


def log(msg):
    with LOCK:
        print(f"{dt.datetime.now(IST):%H:%M:%S} {msg}", flush=True)


def last_step(text):
    lines = [l for l in text.splitlines() if "step=" in l]
    return lines[-1].strip() if lines else "no step= line yet"


def run_slot(i, a, key, bundle, script, deadline, budget, rate):
    tag = f"e2b{i}"
    ckpt = a.init
    rnd = 0
    while True:
        now = dt.datetime.now(IST)
        if a.smoke:
            life, minutes = 15, 4
        else:
            life = min(a.lifetime, int((deadline - now).total_seconds() // 60))
            if life < MIN_ROUND_MIN:
                log(f"{tag} stop: {life} min left before deadline")
                return
            minutes = life - SETUP_MIN
        cost = life / 60 * rate
        with budget["lock"]:
            if budget["reserved"] + cost > a.credits:
                log(f"{tag} stop: budget ${budget['reserved']:.2f} + ${cost:.2f} > ${a.credits:.2f}")
                return
            budget["reserved"] += cost

        kw = dict(timeout=life * 60, allow_internet_access=True, api_key=key,
                  metadata={"project": "doom", "slot": tag, "round": str(rnd)})
        try:
            sbx = Sandbox.create(cpu_count=a.cpu, memory_mb=a.mem_mb, **kw)
            size = f"{a.cpu} vCPU / {a.mem_mb} MB"
        except Exception as e:
            log(f"{tag} r{rnd} create with {a.cpu} vCPU/{a.mem_mb} MB failed ({e!r}); retrying default size")
            try:
                sbx = Sandbox.create(**kw)
                size = "default size"
            except Exception as e2:
                log(f"{tag} r{rnd} create failed: {e2!r}")
                return
        log(f"{tag} r{rnd} sandbox {sbx.sandbox_id} up ({size}), {life} min, train {minutes} min")
        try:
            sbx.files.make_dir(W)
            sbx.files.write(f"{W}/doom_bundle.tgz", bundle)
            sbx.files.write(f"{W}/run_cloud.sh", script)
            sbx.files.write(f"{W}/init.pt", ckpt.read_bytes())
            sbx.commands.run(
                f"cd {W} && MINUTES={minutes} TAG={tag} SEED={6000 + 97 * abs(hash(tag)) % 997 + rnd} bash run_cloud.sh "
                f"> run_{tag}.out 2>&1; echo $? > done_{tag}",
                background=True, timeout=0)
            started = time.time()
            end = started + life * 60
            while not sbx.files.exists(f"{W}/done_{tag}") and time.time() < end - 120:
                time.sleep(POLL_S)
                try:
                    log(f"{tag} r{rnd} {last_step(sbx.files.read(f'{W}/train_cloud_{tag}.log'))}")
                except Exception:
                    log(f"{tag} r{rnd} no train log yet")

            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            try:
                blob = sbx.files.read(f"{W}/results/cloud_{tag}_latest.pt", format="bytes")
            except Exception:
                blob = sbx.files.read(f"{W}/doom/checkpoints/cloud_{tag}/latest.pt", format="bytes")
            out = CKPT_DIR / f"cloud_{tag}_r{rnd:02d}.pt"
            out.write_bytes(blob)
            (CKPT_DIR / f"cloud_{tag}_latest.pt").write_bytes(blob)
            try:
                train_log = sbx.files.read(f"{W}/train_cloud_{tag}.log")
                (LOG_DIR / f"e2b_{tag}_r{rnd:02d}_train.log").write_text(train_log)
                log(f"{tag} r{rnd} done: {last_step(train_log)}")
            except Exception as e:
                log(f"{tag} r{rnd} train log download failed: {e!r}")
            log(f"{tag} r{rnd} saved {out} ({len(blob)} bytes)")
            ckpt = CKPT_DIR / f"cloud_{tag}_latest.pt"
        except Exception as e:
            log(f"{tag} r{rnd} failed: {e!r}")
            return
        finally:
            try:
                sbx.kill()
            except Exception:
                pass
        if a.smoke:
            return
        rnd += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="one sandbox, 4 min training, no chaining")
    ap.add_argument("--slots", type=int, default=10, help="parallel sandboxes (Hobby concurrency cap is 10)")
    ap.add_argument("--credits", type=float, default=95.0, help="USD this run may reserve (credits minus margin)")
    ap.add_argument("--lifetime", type=int, default=60, help="sandbox timeout in minutes (Hobby max 60)")
    ap.add_argument("--cpu", type=int, default=8, help="vCPU per sandbox (Hobby max 8)")
    ap.add_argument("--mem-mb", type=int, default=8192, help="RAM per sandbox in MB (Hobby max 8 GiB)")
    ap.add_argument("--deadline", default="05:10", help="IST HH:MM; no round may run past this")
    ap.add_argument("--init", type=pathlib.Path, default=DOOM / "checkpoints/pool/r11_1m.pt")
    ap.add_argument("--script", type=pathlib.Path, default=E2B / "run_cloud_polish.sh")
    ap.add_argument("--bundle", type=pathlib.Path, default=HOME / "Yugaantar/doom_bundle.tgz")
    ap.add_argument("--key-file", type=pathlib.Path, default=HOME / ".e2b_key")
    a = ap.parse_args()

    key = a.key_file.read_text().strip()
    bundle = a.bundle.read_bytes()
    script = a.script.read_bytes()

    now = dt.datetime.now(IST)
    hh, mm = map(int, a.deadline.split(":"))
    deadline = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if deadline <= now:
        deadline += dt.timedelta(days=1)
    hours_left = (deadline - now).total_seconds() / 3600
    rate = a.cpu * CPU_USD_H + a.mem_mb / 1024 * GIB_USD_H  # $ per sandbox-hour

    slots = 1 if a.smoke else a.slots
    if not a.smoke:
        afford = int(a.credits // (hours_left * rate))
        if afford < slots:
            log(f"credits allow {afford} slots over {hours_left:.1f} h at ${rate:.3f}/h, reducing from {slots}")
            slots = max(afford, 1)
    log(f"plan: {slots} slot(s), {a.cpu} vCPU/{a.mem_mb} MB, ${rate:.3f}/sandbox-h, "
        f"{hours_left:.1f} h to {a.deadline} IST, budget ${a.credits:.2f}"
        + (" (SMOKE)" if a.smoke else ""))

    budget = {"reserved": 0.0, "lock": threading.Lock()}
    with cf.ThreadPoolExecutor(max_workers=slots) as pool:
        futs = [pool.submit(run_slot, i, a, key, bundle, script, deadline, budget, rate)
                for i in range(slots)]
        for f in futs:
            f.result()
    log(f"all slots finished; reserved ${budget['reserved']:.2f}")


if __name__ == "__main__":
    main()
