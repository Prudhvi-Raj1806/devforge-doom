"""Screen candidate directories on the AWS fleet and rank complete results."""

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from ipaddress import IPv4Address
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys
import tarfile
import tempfile
from time import monotonic
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / os.environ.get("SCREEN_OUT", "results/aws_screen")
OFFSET = int(os.environ.get("SCREEN_OFFSET", "5000"))
REAL_SEEDS = int(os.environ.get("SCREEN_REAL_SEEDS", "3"))
GEN_SEEDS = int(os.environ.get("SCREEN_GEN_SEEDS", "2"))
JOB_TIMEOUT = 480 * max(1, -(-max(REAL_SEEDS, 3 * GEN_SEEDS // 2) // 3))  # scale the per-candidate budget with seeds
WEIGHTS = {"real": 1, "t1": .5, "t2": 1, "t3": 1.5, "t4": 2}
SSH_OPTIONS = [
    "-i", str(Path.home() / ".ssh/doom_amd"), "-o", "BatchMode=yes",
    "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=8",
    "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2",
]
EPISODE_ID = ("map", "wad_sha256", "lump", "episode_ticks")


class HostUnavailable(Exception):
    pass


def run(tool, *args, timeout=60):
    try:
        proc = subprocess.run([tool, *SSH_OPTIONS, *map(str, args)], capture_output=True,
                              text=True, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        raise HostUnavailable(f"{tool} timed out after {timeout}s") from error
    if proc.returncode:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"{tool} exited {proc.returncode}"
        if proc.returncode == 255 or tool == "scp":
            raise HostUnavailable(detail)
        raise ValueError(detail)
    return proc.stdout.strip()


def load_candidates(path):
    candidates = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        directory = (ROOT / line.strip()).resolve()
        name = directory.name
        if (not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in candidates
                or not (directory / "agent.py").is_file() or not (directory / "weights").is_dir()):
            raise ValueError(f"Invalid or duplicate candidate directory: {line}")
        candidates[name] = directory
    if not candidates:
        raise ValueError(f"No candidates in {path}")
    return candidates


def load_hosts(path):
    hosts = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields and not fields[0].startswith("#"):
            if len(fields) != 3:
                raise ValueError(f"Expected three columns in {path}: {line}")
            ip = IPv4Address(fields[2])
            hosts[str(ip)] = f"ubuntu@{ip}"
    if not hosts:
        raise ValueError(f"No hosts in {path}")
    return list(hosts.values())


def prepare(host, remote, bundle):
    run("ssh", host, f"mkdir -p {remote}/candidates")
    run("scp", "-q", bundle, f"{host}:{remote}/bundle.tgz")
    cpus = int(run("ssh", host, f"cd {remote} && tar xzf bundle.tgz && bash aws_screen_worker.sh prepare"))
    if cpus < 2:
        raise ValueError(f"Need at least two vCPUs, found {cpus}")
    return cpus // 2


def summarize(directory):
    signature = {}
    scores = {}
    seconds = 0
    for tier in WEIGHTS:
        path = directory / f"{tier}.json"
        result = json.loads(path.read_text())
        episodes = result["episodes"]
        count = REAL_SEEDS if tier == "real" else GEN_SEEDS
        expected = list(range(OFFSET, OFFSET + count))
        if sorted({ep["seed"] for ep in episodes}) != expected:
            raise ValueError(f"Unexpected seeds in {path}")
        for episode in episodes:
            if episode["crash"] or not math.isfinite(episode["score"]):
                raise ValueError(f"Invalid episode in {path}: {episode['map']} seed {episode['seed']}")
        by_seed = [[ep for ep in episodes if ep["seed"] == seed] for seed in expected]
        maps = [sorted(tuple(ep[k] for k in EPISODE_ID) for ep in group) for group in by_seed]
        expected_maps = 13 if tier == "real" else 5
        if any(len(group) != expected_maps or len(set(group)) != expected_maps
               or group != maps[0] for group in maps):
            raise ValueError(f"Incomplete or inconsistent maps in {path}")
        signature[tier] = maps[0]
        scores[tier] = mean(sum(ep["score"] for ep in group) for group in by_seed)
        if tier == "real":
            exits = sum(ep["exit_reached"] for ep in episodes) / count
            keys = sum(ep["keys_picked"] for ep in episodes) / count
        seconds += result["wall_seconds"]
    weighted = sum(scores[tier] * weight for tier, weight in WEIGHTS.items())
    return (weighted, scores["real"], exits, keys, seconds), signature


def evaluate(host, remote, name, directory, temp):
    start = monotonic()
    run("scp", "-qr", directory, f"{host}:{remote}/candidates/", timeout=120)
    run("ssh", host, f"SCREEN_OFFSET={OFFSET} SCREEN_REAL_SEEDS={REAL_SEEDS} SCREEN_GEN_SEEDS={GEN_SEEDS} timeout -k 10s {JOB_TIMEOUT}s bash {remote}/aws_screen_worker.sh {name}", timeout=JOB_TIMEOUT + 30)
    with tempfile.TemporaryDirectory(dir=temp) as download:
        run("scp", "-q", f"{host}:{remote}/results/{name}/*.json", download)
        values, signature = summarize(Path(download))
        output = RESULTS / name
        output.mkdir(exist_ok=True)
        for tier in WEIGHTS:
            os.replace(Path(download) / f"{tier}.json", output / f"{tier}.json")
    print(f"{host} {name}: {monotonic() - start:.1f}s elapsed, {values[-1]:.1f}s in benchmarks", flush=True)
    return values, signature


def screen(candidates, hosts, remote, temp):
    bundle = Path(temp) / "bundle.tgz"
    with tarfile.open(bundle, "w:gz") as tar:
        tar.add(ROOT / "remote/aws_screen_worker.sh", "aws_screen_worker.sh")
        for path in ("training/benchmark.py", "training/mapset.py", "training/scoring.py",
                     "training/gen/bench_d35"):
            tar.add(ROOT / path, path)

    slots = {}
    with ThreadPoolExecutor(max_workers=len(hosts)) as pool:
        setup = {pool.submit(prepare, host, remote, bundle): host for host in hosts}
        for future in as_completed(setup):
            host = setup[future]
            try:
                slots[host] = future.result()
                print(f"{host}: training stopped, {slots[host]} screening slots", flush=True)
            except (HostUnavailable, ValueError) as error:
                print(f"{host}: unavailable during setup: {error}", file=sys.stderr, flush=True)

    live = [host for host in hosts if host in slots]
    if not live:
        raise ValueError("No AWS hosts are ready for screening")
    preferred = dict(zip(candidates, (live[i % len(live)] for i in range(len(candidates)))))
    pending = list(candidates)
    failures = Counter()
    last_failed_host = {}
    ranked = {}
    reference = None
    running = {}

    with ThreadPoolExecutor(max_workers=sum(slots.values())) as pool:
        while pending or running:
            active = Counter(host for host, _ in running.values())
            for assigned_only in (True, False):
                for host in live:
                    eligible = [name for name in pending
                                if (last_failed_host.get(name) != host or len(live) == 1)
                                and (not assigned_only or preferred[name] == host)]
                    for name in eligible[:slots[host] - active[host]]:
                        pending.remove(name)
                        future = pool.submit(evaluate, host, remote, name, candidates[name], temp)
                        running[future] = host, name
                        active[host] += 1
            if not running:
                break
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                host, name = running.pop(future)
                try:
                    values, signature = future.result()
                    if reference is None:
                        reference = signature
                    if signature != reference:
                        raise ValueError("Episode maps differ across candidates")
                    ranked[name] = values
                except HostUnavailable as error:
                    if host in live:
                        live.remove(host)
                    pending.append(name)
                    print(f"{host}: lost during {name}; reassigning: {error}", file=sys.stderr, flush=True)
                except (ValueError, KeyError) as error:
                    failures[name] += 1
                    if failures[name] == 1 and any(other != host for other in live):
                        last_failed_host[name] = host
                        pending.append(name)
                    print(f"{host} {name}: {error}", file=sys.stderr, flush=True)
    missing = candidates.keys() - ranked.keys()
    if missing:
        raise ValueError(f"No valid results for: {', '.join(sorted(missing))}")
    return ranked


def main():
    if len(sys.argv) != 2:
        raise ValueError("Usage: training/aws_screen.sh <candidates-dir-list-file>")
    candidates = load_candidates(Path(sys.argv[1]))
    hosts = load_hosts(Path(os.environ.get("HOSTS_FILE") or ROOT / "remote/aws_hosts.txt"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    ranking = RESULTS / "RANKING.tsv"
    ranking.unlink(missing_ok=True)
    start = monotonic()
    remote = f".doom-aws-screen-{uuid4().hex}"
    with tempfile.TemporaryDirectory(dir=RESULTS) as temp:
        rows = screen(candidates, hosts, remote, temp)
        table = ["rank\tcandidate\tweighted\treal\treal_exits\treal_keys\tbenchmark_seconds"]
        ordered = sorted(rows.items(), key=lambda row: (-row[1][0], row[0]))
        for rank, (name, (weighted, real, exits, keys, seconds)) in enumerate(ordered, 1):
            table.append(f"{rank}\t{name}\t{weighted:.2f}\t{real:.2f}\t{exits:.2f}\t{keys:.2f}\t{seconds:.2f}")
        report = "\n".join(table) + "\n"
        staged = Path(temp) / ranking.name
        staged.write_text(report)
        os.replace(staged, ranking)
    print(report, end="")
    print(f"Screened {len(rows)} candidates in {monotonic() - start:.1f}s | {ranking.relative_to(ROOT)}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        sys.exit(f"AWS screening failed: {error}")
