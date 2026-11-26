from pathlib import Path

import numpy as np
import pytest
from doom_env import make_env
from doom_env.wrapper import IWAD

from training.fastenv import make_fast_env

ROOT = Path(__file__).resolve().parents[1]
MAPS = [(Path(IWAD), f"MAP{n:02d}") for n in (6, 11, 20)] + [
    (sorted((ROOT / f"maps/gen/t{tier}").glob("*.wad"))[0], "MAP01") for tier in (3, 4)
] + [(ROOT / "maps/two_rooms.wad", "MAP01")]
SEED = 42


def actions(count):
    probabilities = [.85, .04, .13, .13, .14, .14, .6, .32, .04]
    return (np.random.default_rng(SEED).random((count, 9)) < probabilities).astype(np.int8)


def assert_equal(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            assert_equal(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and np.array_equal(a, b), path
        if a.dtype.kind == "f":
            assert a.tobytes() == b.tobytes(), path
    else:
        assert a == b, path


@pytest.mark.parametrize("wad,lump", MAPS, ids=[f"{w.stem}-{m}" for w, m in MAPS])
@pytest.mark.parametrize("render_buffers", [False, True], ids=["headless", "rgb-depth"])
def test_fast_matches_official(wad, lump, render_buffers):
    from training.ppo import random_start
    with make_env(wad, lump, render_buffers=render_buffers) as official, \
            make_fast_env(wad, lump, render_buffers=render_buffers) as fast:
        assert (official.observation_space, official.action_space) == (fast.observation_space, fast.action_space)

        def reset(seed):
            a, a_info = official.reset(seed=seed)
            b, b_info = fast.reset(seed=seed)
            assert_equal(a, b, "reset")
            assert a_info == b_info
            assert_equal(official.privileged_state(), fast.privileged_state(), "reset privileged")

        reset(SEED)
        assert_equal(dict(official.sector_polygons()), dict(fast.sector_polygons()), "sector polygons")
        for step, action in enumerate(actions(1500)):
            if step == 250:
                reset(SEED + step)
                a, a_sector = random_start(official, np.random.default_rng(681))
                b, b_sector = random_start(fast, np.random.default_rng(681))
                assert a_sector == b_sector and a_sector is not None
                assert_equal(a, b, "teleport")
                assert_equal(official.privileged_state(), fast.privileged_state(), "teleport privileged")

            a, *status = official.step(action)
            b, *fast_status = fast.step(action)
            assert status == fast_status, step
            assert_equal(a, b, f"step {step}")
            assert_equal(official.privileged_state(), fast.privileged_state(), f"privileged step {step}")
            if status[1] or status[2]:
                reset(SEED + step)
