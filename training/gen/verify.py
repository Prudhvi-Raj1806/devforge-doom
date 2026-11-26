"""Verify generated MAP01s in ViZDoom. Run with a directory containing paired WADs and JSON."""

import argparse
from collections import Counter
from contextlib import ExitStack, closing
import json
from math import hypot
from pathlib import Path
import warnings

from doom_env import make_env
from doom_env.spaces import BUTTONS, FRAME_SKIP
from doom_env.mapinfo import LOCK_BLUE, LOCK_RED, LOCK_YELLOW

LOCK_IDS = {"blue": LOCK_BLUE, "red": LOCK_RED, "yellow": LOCK_YELLOW, None: 0}
IDLE = [0] * len(BUTTONS)


def step(env, button=None):
    action = IDLE.copy()
    if button:
        action[BUTTONS.index(button)] = 1
    return env.step(action)[0]


def wait(env):
    env._game.make_action(IDLE, 39 * FRAME_SKIP)
    return step(env)


def approach(env, target, clear_monsters=False):
    env.reset(seed=0)
    game = env._game
    game.send_game_command("sv_cheats 1")
    game.send_game_command("god")
    game.send_game_command("notarget")
    if clear_monsters:
        game.send_game_command("kill monsters")
        step(env)
    x, y = target["position"]
    game.send_game_command(f"warp {x} {y}")
    obs = step(env)
    state = env.privileged_state()
    assert hypot(state["x"] - x, state["y"] - y) < 2, f"warp missed {(x, y)}: {(state['x'], state['y'])}"
    for _ in range(36):
        angle = env.privileged_state()["angle"]
        delta = (target["angle"] - angle + 180) % 360 - 180
        if abs(delta) <= 6:
            return obs
        obs = step(env, "TURN_LEFT" if delta > 0 else "TURN_RIGHT")
    raise AssertionError(f"could not face {target['angle']}°")


def check_door(env, door):
    sid = door["sector_id"]

    def clearance():
        state = env.privileged_state()
        return state["sector_ceiling"][sid] - state["sector_floor"][sid]

    for target in door["approaches"]:
        obs = approach(env, target, clear_monsters=True)
        expected = 3 if door["lock"] else 2
        closed_range = obs["rays"]["distance"][0]
        assert clearance() == 0, f"sector {sid} started open"
        assert obs["rays"]["hit_type"][0] == expected, f"sector {sid} expected ray type {expected}"
        step(env, "USE")
        if door["lock"]:
            wait(env)
            assert clearance() == 0, f"sector {sid} opened without its key"
            env._game.send_game_command(f"give {door['lock']}card")
            step(env)
            step(env, "USE")
        obs = wait(env)
        assert clearance() >= 56, f"sector {sid} did not open to player height"
        assert obs["rays"]["distance"][0] > closed_range + 32 / 1024, f"ray did not pass sector {sid}"


def check_walk(env, target, condition, button="MOVE_FORWARD"):
    approach(env, target)
    for _ in range(1 if button == "USE" else 10):
        step(env, button)
        state = env.privileged_state()
        if condition(state):
            return
        if state["finished"]:
            break
    raise AssertionError("activation did not fire")


def verify(wad, meta, screenshot):
    results = dict.fromkeys(("load", "normal", "locks", "exit", "monsters", "closets"), "FAIL")
    problems = []
    info = "- - -"

    def check(name, fn, *args):
        try:
            fn(*args)
        except (AssertionError, RuntimeError) as exc:
            problems.append(f"{name}: {exc}")
        else:
            results[name] = "PASS"

    try:
        with ExitStack() as stack:
            caught = stack.enter_context(warnings.catch_warnings(record=True))
            warnings.simplefilter("always")
            env = stack.enter_context(closing(make_env(wad, "MAP01", episode_ticks=2100)))
            obs, _ = env.reset(seed=0)
            engine = env._game.get_state()
            sectors = len(engine.sectors)
            assert sectors == env.mapinfo.num_sectors, "engine/WAD sector counts differ"
            assert env.mapinfo.door_sectors == {d["sector_id"]: LOCK_IDS[d["lock"]] for d in meta["doors"]}
            assert not caught, " | ".join(str(w.message) for w in caught)
            counts = Counter(t["category"] for t in meta["things"])
            assert len(engine.objects) == sum(counts.values()), "engine/WAD thing counts differ"
            info = (f"{sectors} {len(engine.objects)}/{sum(counts.values())} "
                    + ",".join(f"{kind}:{count}" for kind, count in sorted(counts.items())))
            results["load"] = "PASS"
            if screenshot:
                import cv2

                screenshot.parent.mkdir(parents=True, exist_ok=True)
                assert cv2.imwrite(str(screenshot), cv2.cvtColor(obs["rgb"], cv2.COLOR_RGB2BGR))

            def monsters():
                ent = obs["visible_entities"]
                assert any(t in (1, 2, 3) for t in ent["entity_type"][ent["mask"].astype(bool)])

            def doors(locked):
                matching = [d for d in meta["doors"] if d["activation"] == "use" and bool(d["lock"]) == locked]
                assert matching
                if locked and meta["tier"] == 3:
                    target = meta["doors"][0]["approaches"][1].copy()
                    target["angle"] = (target["angle"] + 180) % 360
                    obs_at_hub = approach(env, target, clear_monsters=True)
                    for _ in range(22):
                        if obs_at_hub["rays"]["hit_type"][0] == 3:
                            break
                        obs_at_hub = step(env, "MOVE_FORWARD")
                    else:
                        raise AssertionError("lock not visible on the approach to the hub")
                for door in matching:
                    check_door(env, door)

            def closets():
                for door in meta["doors"]:
                    if door["activation"] == "walk":
                        sid = door["sector_id"]
                        check_walk(env, door["trigger"], lambda s: s["sector_ceiling"][sid] > s["sector_floor"][sid])

            check("monsters", monsters)
            check("normal", doors, False)
            if meta["keys"]:
                check("locks", doors, True)
            else:
                results["locks"] = "-"
            exit = meta["exit"]
            check("exit", check_walk, env, exit["approach"], lambda s: s["exit_reached"],
                  "USE" if exit["type"] == "switch" else "MOVE_FORWARD")
            if meta["tier"] == 4:
                check("closets", closets)
            else:
                results["closets"] = "-"
    except Exception as exc:
        problems.append(f"{type(exc).__name__}: {exc}")
    return results, problems, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps", type=Path)
    parser.add_argument("--shots", type=Path)
    args = parser.parse_args()
    wads = sorted(args.maps.rglob("*.wad"))
    if not wads:
        parser.error(f"no WADs in {args.maps}")
    sampled = Counter()
    passed = 0
    print("map load normal locks exit monsters closets sectors things(engine/wad) breakdown doors locks exit_type")
    for wad in wads:
        meta = json.loads(wad.with_suffix(".json").read_text())
        tier = meta["tier"]
        screenshot = args.shots / f"{wad.stem}.png" if args.shots and sampled[tier] < 3 else None
        sampled[tier] += 1
        results, problems, info = verify(wad, meta, screenshot)
        doors = meta["doors"]
        print(wad.stem, *results.values(), info, len(doors), sum(bool(d["lock"]) for d in doors), meta["exit"]["type"], flush=True)
        for problem in problems:
            print(f"  {problem}", flush=True)
        passed += not problems and "FAIL" not in results.values()
    print(f"{passed}/{len(wads)} maps passed")
    return int(passed != len(wads))


if __name__ == "__main__":
    raise SystemExit(main())
