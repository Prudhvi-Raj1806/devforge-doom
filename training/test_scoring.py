"""In-engine scoreboard sanity checks. Run with pytest."""

import numpy as np
from doom_env import make_env

from mapset import BENCH_MAPS, IWAD
from scoring import EpisodeTracker


def step(env, tracker, *buttons):
    action = np.zeros(9, dtype=np.int8)
    action[list(buttons)] = 1
    obs, _, terminated, truncated, info = env.step(action)
    assert not (terminated or truncated)
    tracker.update(info)
    return obs


def test_sectors_grow_when_crossing_into_second_room():
    _, wad, lump, _ = BENCH_MAPS[0]
    with make_env(wad, lump, render_buffers=False) as env:
        env.reset(seed=0)
        tracker = EpisodeTracker(env)
        tracker.reset()
        assert tracker.summary()["sectors_visited"] >= 1
        for buttons, count in [((3,), 4), ((), 14), ((0, 6), 10), ((7,), 1), ((6,), 16)]:
            for _ in range(count):
                step(env, tracker, *buttons)
        for _ in range(8):
            before = tracker.summary()["sectors_visited"]
            step(env, tracker, 0, 6)
            state = env.privileged_state()
            if state["x"] > 512 and 320 < state["y"] < 384:
                assert tracker.summary()["sectors_visited"] > before
                assert tracker.events_since_last()["new_sector"] == 1
                break
        else:
            raise AssertionError("player never crossed into the second room")


def test_use_opens_freedoom_map01_door():
    with make_env(IWAD, "MAP01", render_buffers=False) as env:
        env.reset(seed=0)
        tracker = EpisodeTracker(env)
        tracker.reset()
        for _ in range(29):
            obs = step(env, tracker, 0, 6)
        rays = obs["rays"]
        assert rays["hit_type"][0] == 2 and rays["distance"][0] * 1024 < 64
        assert tracker.summary()["doors_opened"] == 0
        step(env, tracker, 7)
        increments = [tracker.events_since_last()["door"]]
        for _ in range(24):
            step(env, tracker)
            increments.append(tracker.events_since_last()["door"])
        assert sum(increments) == tracker.summary()["doors_opened"] == 1
        assert tracker.summary()["locks_unlocked"] == 0
