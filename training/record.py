"""Record a timelapse replay of an agent: first-person view | top-down trail map | live stats.

    python training/record.py --agent submission --maps freedoom2/MAP01,my_way_home,gen:training/gen/maps/t3 \
        --speed 4 --out replays/v0.mp4

The top-down map uses privileged position for the viewer only; the agent never sees it.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from doom_env import make_env  # noqa: E402
from training.benchmark import BASELINES, load_agent, select_maps  # noqa: E402
from training.scoring import EpisodeTracker  # noqa: E402

BUTTONS = ("FWD", "BACK", "SL", "SR", "TL", "TR", "ATK", "USE", "WPN")
VIEW_W, VIEW_H, MAP_S, BAR_H = 480, 360, 360, 60


def resolve_maps(spec):
    bench = {name: entry for entry in select_maps("bench") for name in [entry[0]]}
    maps = []
    for item in spec.split(","):
        if item.startswith("gen:"):
            maps += select_maps(item)[:1]
        else:
            maps.append(bench[item])
    return maps


def map_canvas(env):
    segments = np.concatenate([lines for _, lines in env.sector_polygons() if len(lines)])
    lo, hi = segments.reshape(-1, 2).min(0), segments.reshape(-1, 2).max(0)
    scale = (MAP_S - 20) / max(hi - lo)

    def to_px(x, y):
        return int(10 + (x - lo[0]) * scale), int(MAP_S - 10 - (y - lo[1]) * scale)

    base = np.full((MAP_S, MAP_S, 3), 24, np.uint8)
    for x1, y1, x2, y2 in segments:
        cv2.line(base, to_px(x1, y1), to_px(x2, y2), (90, 90, 90), 1, cv2.LINE_AA)
    return base, to_px


def frame(obs, base, to_px, trail, state, stats, action, title):
    view = cv2.resize(obs["rgb"], (VIEW_W, VIEW_H), interpolation=cv2.INTER_NEAREST)[:, :, ::-1]
    top = base.copy()
    for a, b in zip(trail, trail[1:]):
        cv2.line(top, a, b, (0, 200, 255), 1, cv2.LINE_AA)
    x, y = to_px(state["x"], state["y"])
    angle = np.deg2rad(state["angle"])
    cv2.circle(top, (x, y), 4, (0, 255, 0), -1)
    cv2.line(top, (x, y), (int(x + 12 * np.cos(angle)), int(y - 12 * np.sin(angle))), (0, 255, 0), 2)
    canvas = np.zeros((VIEW_H + BAR_H, VIEW_W + MAP_S, 3), np.uint8)
    canvas[:VIEW_H, :VIEW_W], canvas[:MAP_S, VIEW_W:] = view, top
    pressed = " ".join(name for name, on in zip(BUTTONS, action) if on) or "-"
    line1 = f"{title}  t={state['tic']}/{state['episode_ticks']}  HP {state['health']:.0f}  [{pressed}]"
    line2 = ("sectors {sectors_visited}  doors {doors_opened}  keys {keys_picked}  locks {locks_unlocked}  "
             "kills {kills}  dmg {damage_taken:.0f}  exit {exit_reached}").format(**stats)
    for row, text in enumerate((line1, line2)):
        cv2.putText(canvas, text, (8, VIEW_H + 22 + 26 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (230, 230, 230), 1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", default="submission")
    parser.add_argument("--maps", default="freedoom2/MAP01,freedoom2/MAP07,my_way_home,gen:training/gen/maps/t3")
    parser.add_argument("--speed", type=float, default=4.0, help="timelapse factor over real time")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="replays/replay.mp4")
    parser.add_argument("--max-steps", type=int, default=0, help="stop each map after N decisions (0 = full episode)")
    parser.add_argument("--scale", type=float, default=1.0, help="output resolution factor")
    parser.add_argument("--crf", type=int, default=26)
    args = parser.parse_args()

    import torch
    torch.set_num_threads(1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = out.with_suffix(".raw.mp4")
    fps = 35 / 4 * args.speed
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (VIEW_W + MAP_S, VIEW_H + BAR_H))
    agent = None
    for name, wad, lump, ticks in resolve_maps(args.maps):
        with make_env(wad, lump, episode_ticks=ticks) as env:
            obs, _ = env.reset(seed=args.seed)
            tracker = EpisodeTracker(env)
            tracker.reset()
            if args.agent in BASELINES:
                rng = np.random.default_rng(args.seed)
                act = lambda o: (rng.random(9) < 0.5).astype(np.int8)
            else:
                agent = agent or load_agent(args.agent, env)
                agent.reset()
                act = agent.act
            base, to_px = map_canvas(env)
            trail, done = [], False
            while not done and not (args.max_steps and len(trail) >= args.max_steps):
                action = np.asarray(act(obs), np.int8)
                state = env.privileged_state()
                trail.append(to_px(state["x"], state["y"]))
                writer.write(frame(obs, base, to_px, trail, state, tracker.summary(), action, name))
                obs, _, terminated, truncated, info = env.step(action)
                tracker.update(info)
                done = terminated or truncated
            summary = tracker.summary()
            end = frame(obs, base, to_px, trail, env.privileged_state(), summary, np.zeros(9), name + "  END")
            for _ in range(int(fps)):
                writer.write(end)
            print(f"{name}: score {summary['score']:.1f} sectors {summary['sectors_visited']} "
                  f"kills {summary['kills']} exit {summary['exit_reached']} died {summary['died']}")
    writer.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", str(args.crf),
                    "-vf", f"scale=trunc(iw*{args.scale}/2)*2:-2", str(out)], check=True)
    raw.unlink()
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
