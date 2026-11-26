"""Run or compare the offline score proxy on fixed map/seed pairs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from doom_env import make_env
from doom_env.limits import THREAD_ENV

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.scoring import EpisodeTracker

COLUMNS = dict(zip(
    ("score", "exit", "keys", "doors", "locks", "sectors", "cells", "kills", "dmg", "died", "ms"),
    ("score", "exit_reached", "keys_picked", "doors_opened", "locks_unlocked", "sectors_visited",
     "cells_visited", "kills", "damage_taken", "died", "ms_per_decision"),
))
BASELINES = ("random", "forward_random")
worker_agent = None


def init_worker():
    import torch
    torch.set_num_threads(1)


def load_agent(directory, env):
    path = Path(directory) / "agent.py"
    sys.path[:0] = [str(path.parent.parent), str(path.parent)]
    spec = importlib.util.spec_from_file_location("submission_agent", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.DoomAgent(env.observation_space, env.action_space, "cpu")


def run_episode(job):
    # The engine occasionally dies mid-episode on some hosts (ViZDoomUnexpectedExitException);
    # retry that episode from scratch instead of aborting the whole benchmark.
    global worker_agent
    for attempt in range(3):
        try:
            return _run_episode(job)
        except Exception as error:
            if "ViZDoom" not in type(error).__name__ or attempt == 2:
                raise
            worker_agent = None
            print(f"retrying {job[1][0]} seed {job[2]} after {type(error).__name__}", file=sys.stderr, flush=True)


def _run_episode(job):
    global worker_agent
    agent, (name, wad, lump, ticks), seed = job
    crash = None
    act_seconds = 0.0
    act_calls = 0
    with make_env(wad, lump, episode_ticks=ticks) as env:
        obs, _ = env.reset(seed=seed)
        tracker = EpisodeTracker(env)
        tracker.reset()
        idle = np.zeros(env.action_space.shape, dtype=np.int8)
        if agent in BASELINES:
            rng = np.random.default_rng(seed)
            probabilities = 0.5 if agent == "random" else [0.8, *([0.15] * 8)]
            act = lambda obs: rng.random(idle.shape) < probabilities
        else:
            stage = "init"
            try:
                if worker_agent is None:
                    worker_agent = load_agent(agent, env)
                stage = "reset"
                worker_agent.reset()
                act = worker_agent.act
            except BaseException as error:
                worker_agent = None
                crash = dict(stage=stage, error=f"{type(error).__name__}: {error}")

        if crash is None:
            while True:
                action = idle
                if crash is None:
                    act_calls += 1
                    try:
                        start = perf_counter()
                        try:
                            output = act(obs)
                        finally:
                            act_seconds += perf_counter() - start
                        action = np.asarray(output)
                        if (action.shape != idle.shape or action.dtype.kind not in "biuf"
                                or not np.all((action == 0) | (action == 1))):
                            raise ValueError("act() must return 9 binary values")
                    except BaseException as error:
                        crash = dict(stage="act", decision=act_calls, error=f"{type(error).__name__}: {error}")
                        worker_agent = None
                        action = idle
                obs, _, terminated, truncated, info = env.step(action)
                tracker.update(info)
                if terminated or truncated:
                    break

        row = tracker.summary()
        if crash and crash["stage"] != "act":
            row.update(dict.fromkeys(COLUMNS.values(), 0))
        return dict(
            row, map=name, wad=str(wad), lump=lump, episode_ticks=ticks, seed=seed, crash=crash,
            act_calls=act_calls, act_seconds=act_seconds,
            ms_per_decision=1000 * act_seconds / max(1, act_calls),
        )


def aggregate(episodes):
    row = {key: sum(ep[key] for ep in episodes) for key in COLUMNS.values()}
    calls = sum(ep["act_calls"] for ep in episodes)
    row["ms_per_decision"] = 1000 * sum(ep["act_seconds"] for ep in episodes) / max(1, calls)
    return row


def print_table(rows, signed=False):
    width = max(len(name) for name in rows)
    print(f"{'map':{width}} " + " ".join(f"{label:>8}" for label in COLUMNS))
    sign = "+" if signed else ""
    for name, row in rows.items():
        values = [f"{row[key]:{sign}8.2f}" if label in ("score", "ms")
                  else f"{row[key]:{sign}8g}" for label, key in COLUMNS.items()]
        print(f"{name:{width}} " + " ".join(values))


def compare(first, second):
    a, b = (json.loads(path.read_text()) for path in (first, second))
    identity = ("map", "wad_sha256", "lump", "seed", "episode_ticks")
    if {tuple(ep[k] for k in identity) for ep in a["episodes"]} != {
        tuple(ep[k] for k in identity) for ep in b["episodes"]
    }:
        raise ValueError("results must contain the same WAD content, maps, seeds and tick caps")
    print(f"{second} minus {first}")
    print_table({
        name: {key: row[key] - a["maps"][name][key] for key in COLUMNS.values()}
        for name, row in b["maps"].items()
    }, signed=True)


def select_maps(spec):
    from doom_env.wad import list_maps, read_wad

    if spec == "bench":
        from training.mapset import BENCH_MAPS
        return BENCH_MAPS
    if spec.startswith("gen:"):
        return [
            (f"{wad.stem}/{lump}", wad, lump, 2100)
            for wad in sorted(Path(spec[4:]).resolve().glob("*.wad"))
            for lump in dict.fromkeys(list_maps(read_wad(wad)))
        ]
    raise ValueError("--maps must be bench or gen:<directory>")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--agent")
    mode.add_argument("--compare", nargs=2, type=Path)
    parser.add_argument("--maps", default="bench")
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--seed-offset", type=int, default=0, help="first seed; use fresh seeds (e.g. 1000) for final selection")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--ticks-scale", type=float, default=1.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.compare:
        try:
            compare(*args.compare)
        except ValueError as error:
            parser.error(str(error))
        return

    start = perf_counter()
    agent = args.agent if args.agent in BASELINES else str(Path(args.agent).resolve())
    if agent not in BASELINES and not (Path(agent) / "agent.py").is_file():
        parser.error(f"{agent}/agent.py not found")
    if args.seeds < 1 or args.workers < 1 or not 0 < args.ticks_scale < float("inf"):
        parser.error("seeds, workers and ticks-scale must be positive and finite")
    try:
        maps = select_maps(args.maps)
    except ValueError as error:
        parser.error(str(error))
    if not maps:
        parser.error(f"no maps found for {args.maps}")
    jobs = [(agent, (name, wad, lump, max(1, round(ticks * args.ticks_scale))), seed)
            for name, wad, lump, ticks in maps for seed in range(args.seed_offset, args.seed_offset + args.seeds)]
    hashes = {}
    for wad in {wad for _, wad, _, _ in maps}:
        with wad.open("rb") as data:
            hashes[str(wad)] = file_digest(data, "sha256").hexdigest()
    os.environ.update(THREAD_ENV)
    with ProcessPoolExecutor(min(args.workers, len(jobs)), mp_context=mp.get_context("spawn"),
                             initializer=init_worker) as pool:
        episodes = list(pool.map(run_episode, jobs))
    for ep in episodes:
        ep["wad_sha256"] = hashes[ep["wad"]]
    rows = {name: aggregate([ep for ep in episodes if ep["map"] == name]) for name, *_ in maps}
    rows["TOTAL"] = aggregate(episodes)
    print_table(rows)
    for ep in episodes:
        if ep["crash"]:
            print(f"{ep['map']} seed={ep['seed']} crash: {ep['crash']}")
    out = args.out or Path("results") / f"{Path(agent).name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    seconds = perf_counter() - start
    out.write_text(json.dumps(dict(agent=agent, episodes=episodes, maps=rows, wall_seconds=seconds), indent=2) + "\n")
    print(f"Wall time {seconds:.2f}s | {len(episodes)} episodes | wrote {out}")


if __name__ == "__main__":
    main()
