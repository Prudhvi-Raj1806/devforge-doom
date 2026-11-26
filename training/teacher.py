"""Training-only teacher for the generated maps. Never import from submission."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
from itertools import islice
from math import atan2, cos, degrees, hypot, radians, sin
from pathlib import Path
from random import Random
import sys
from time import process_time

import numpy as np
from doom_env import make_env
from doom_env.spaces import NUM_RAYS, RAY_RANGE

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.scoring import EpisodeTracker

FWD, BACK, SL, SR, TL, TR, ATTACK, USE, NEXT_WEAPON = range(9)
KEY_INDEX = {"blue": 8, "yellow": 9, "red": 10}
RAY_ANGLES = np.arange(NUM_RAYS) * (360 / NUM_RAYS)
SPOKES = np.deg2rad(np.arange(2 * NUM_RAYS) * (180 / NUM_RAYS))
RAY_COS, RAY_SIN = np.cos(SPOKES), np.sin(SPOKES)
SAMPLES = np.arange(0, RAY_RANGE, 12)


def delta(target, angle):
    return (target - angle + 180) % 360 - 180


def bearing(x, y):
    return degrees(atan2(y, x))


class Teacher:
    def __init__(self, sidecar: dict, env):
        self.env, self.seed = env, sidecar.get("seed", 0)
        grid = sidecar["passability"]
        self.size = grid["cell_size"]
        raw = np.pad(np.asarray(grid["rows"], dtype=bool), 1)
        self.origin = tuple(p - self.size for p in grid["origin"])
        self.height, self.width = raw.shape
        # One cell of clearance keeps the player radius away from wall edges.
        safe = np.zeros_like(raw)
        safe[1:-1, 1:-1] = (raw[1:-1, 1:-1] & raw[:-2, 1:-1] & raw[2:, 1:-1]
                            & raw[1:-1, :-2] & raw[1:-1, 2:])
        self.cells = set(np.flatnonzero(safe).tolist())
        w = self.width
        self.links = {}
        for c in self.cells:
            links = [c + n for n in (-1, 1, -w, w) if c + n in self.cells]
            links.extend(c + dx + dy for dx in (-1, 1) for dy in (-w, w)
                         if {c + dx, c + dy, c + dx + dy} <= self.cells)
            self.links[c] = tuple(links)
        self.weapons = [tuple(item["position"]) for item in sidecar["things"] if item["type"] == 2001]
        self.doors = sidecar["doors"]
        self.door_cells = []
        for door in self.doors:
            x, y = door["position"]
            axis = int(door["approaches"][0]["angle"] % 180 == 90)
            along, across = (y, x) if axis else (x, y)
            self.door_cells.append({
                c for c in self.cells
                if along - 16 <= self._point(c)[axis] < along + 16
                and abs(self._point(c)[1 - axis] - across) <= 80
            })
        self.door_at = {cell: i for i, cells in enumerate(self.door_cells) for cell in cells}
        self.exit = sidecar["exit"]
        self.exit_axis = int(self.exit["line"][0][1] == self.exit["line"][1][1])
        self.exit_span = sorted(p[1 - self.exit_axis] for p in self.exit["line"])
        self.keys = sidecar["keys"]
        self.monster_cells = [self._cell(*monster["position"]) for monster in sidecar["monsters"]]
        self.reset()

    def reset(self):
        self.seen = np.zeros(self.width * self.height, dtype=bool)
        self.known_doors, self.known_keys, self.known_monsters = set(), set(), set()
        self.known_exit = False
        self.rng = Random(self.seed)
        self.path, self.goal, self.goal_point = deque(), None, None
        self.step = self.stalled = self.recover = 0
        self.recover_turn = TL
        self.anchor = None
        self.last = np.zeros(9, dtype=np.int8)
        self.tried, self.pressed = {}, {}
        self.frontiers_done, self.opened, self.shut = set(), set(), set()
        self.strafe, self.strafe_until = SL, 0
        self.pickups, self.passed_pickups = {}, set()
        self.shotgun = self.chaingun = False
        self.weapon_step = -20
        self.signature = None

    def _cell(self, x, y):
        return int((x - self.origin[0]) // self.size) + self.width * int((y - self.origin[1]) // self.size)

    def _point(self, cell):
        row, col = divmod(cell, self.width)
        return (self.origin[0] + (col + 0.5) * self.size,
                self.origin[1] + (row + 0.5) * self.size)

    def _near(self, xy):
        x, y = xy
        c = self._cell(x, y)
        candidates = (c, c - 1, c + 1, c - self.width, c + self.width,
                      c - self.width - 1, c - self.width + 1,
                      c + self.width - 1, c + self.width + 1)
        return sorted((n for n in candidates if n in self.cells),
                      key=lambda n: hypot(self._point(n)[0] - x, self._point(n)[1] - y))

    def _observe(self, obs, x, y, angle):
        ca, sa = cos(radians(angle)), sin(radians(angle))
        ray_x, ray_y = ca * RAY_COS - sa * RAY_SIN, sa * RAY_COS + ca * RAY_SIN
        distance = obs["rays"]["distance"] * RAY_RANGE
        hit = obs["rays"]["hit_type"]
        # Clamp every ray at its hit. Wall endpoints still mark the cell containing the wall.
        limits = np.empty(2 * NUM_RAYS)
        limits[::2] = distance
        limits[1::2] = np.minimum(distance, np.roll(distance, -1))
        travel = np.minimum(limits[:, None], SAMPLES[:int(limits.max()) // 12 + 2])
        cols = ((x - self.origin[0] + ray_x[:, None] * travel) / self.size).astype(np.intp)
        rows = ((y - self.origin[1] + ray_y[:, None] * travel) / self.size).astype(np.intp)
        valid = (cols >= 0) & (cols < self.width) & (rows >= 0) & (rows < self.height)
        self.seen[rows[valid] * self.width + cols[valid]] = True

        entities = obs["visible_entities"]
        visible = np.flatnonzero(entities["mask"])
        types = entities["entity_type"][visible]
        features = entities["features"][visible]
        for kind, (d, s, c, _, _) in zip(types, features):
            px = x + d * RAY_RANGE * (ca * c - sa * s)
            py = y + d * RAY_RANGE * (sa * c + ca * s)
            cell = self._cell(px, py)
            if 5 <= kind <= 8:
                point = (round(px), round(py))
                self.pickups[point] = int(kind)
            if 0 <= cell < len(self.seen):
                self.seen[cell] = True
                if 1 <= kind <= 3:
                    self.known_monsters.add(cell)
        for point in self.weapons:
            if self.seen[self._cell(*point)]:
                self.pickups[point] = 8
        for point in self.pickups.keys() - self.passed_pickups:
            if hypot(point[0] - x, point[1] - y) <= 22:
                self.passed_pickups.add(point)
        for i, item in enumerate(self.keys):
            if self.seen[self._cell(*item["position"])]:
                self.known_keys.add(i)
        self.known_monsters.update(c for c in self.monster_cells if self.seen[c])
        self.known_monsters.update(self._cell(x + ray_x[2*j] * distance[j], y + ray_y[2*j] * distance[j])
                                   for j in np.flatnonzero(hit == 4))

        door_hits = np.flatnonzero((hit == 2) | (hit == 3))
        hx = x + distance[door_hits] * ray_x[2 * door_hits]
        hy = y + distance[door_hits] * ray_y[2 * door_hits]
        for i in range(len(self.doors)):
            if i in self.known_doors:
                continue
            door = self.doors[i]
            dx, dy = door["position"]
            px, py = hx - dx, hy - dy
            along, across = (py, px) if door["approaches"][0]["angle"] % 180 else (px, py)
            if np.any((abs(abs(along) - 16) <= 2) & (abs(across) <= 80)) or any(
                self.seen[cell] for cell in self.door_cells[i]
            ):
                self.known_doors.add(i)
        if not self.known_exit:
            axis = self.exit_axis
            start, across = (y, x) if axis else (x, y)
            rays, side = (ray_y[::2], ray_x[::2]) if axis else (ray_x[::2], ray_y[::2])
            t = (self.exit["position"][axis] - start) / np.where(abs(rays) > 1e-8, rays, np.inf)
            coordinate = across + t * side
            low, high = self.exit_span
            for j in np.flatnonzero((t > 0) & (t <= distance + 2) & (low <= coordinate) & (coordinate <= high)):
                near = max(0, min(t[j], distance[j]) - 1)
                if self.seen[self._cell(x + near * ray_x[2 * j], y + near * ray_y[2 * j])]:
                    self.known_exit = True
                    break
        return distance, hit, types, features

    def _plan(self, xy, held, opened, vitals):
        # Previously opened use-doors can be reopened inline when a route crosses them.
        blocked = set().union(*(cells for i, cells in enumerate(self.door_cells)
                               if i not in self.opened and i not in opened))
        start = next((c for c in self._near(xy) if c not in blocked), None)
        if start is None:
            return
        seen = self.seen
        previous = {start: None}
        queue = deque([start])
        frontier = None
        while queue:
            c = queue.popleft()
            for n in self.links[c]:
                if n in blocked:
                    continue
                if not seen[n]:
                    if frontier is None and c not in self.frontiers_done and self.tried.get(("frontier", c), 0) <= self.step:
                        frontier = c
                elif n not in previous:
                    previous[n] = c
                    queue.append(n)

        def target(goal, point):
            if self.tried.get(goal, 0) > self.step:
                return False
            cell = next((c for c in self._near(point) if c in previous), None)
            if cell is None:
                return False
            self.goal, self.goal_point = goal, point
            self.path = deque()
            while cell != start:
                self.path.appendleft(cell)
                cell = previous[cell]
            return True

        if self.known_exit and target(("exit", 0), self.exit["approach"]["position"]):
            return
        for i in sorted(self.known_keys):
            if not held[i] and target(("key", i), self.keys[i]["position"]):
                return
        held_colors = {key["color"] for key, have in zip(self.keys, held) if have}
        doors = [(i * 2 + side, door["lock"], approach["position"])
                 for i in sorted(self.known_doors - self.opened) if self.doors[i]["activation"] == "use"
                 for door in [self.doors[i]] for side, approach in enumerate(door["approaches"])]
        for i, lock, point in doors:
            if lock in held_colors and target(("door", i), point):
                return
        for point, kind in sorted(self.pickups.items(), key=lambda item: (
            item[1] != 8, hypot(item[0][0] - xy[0], item[0][1] - xy[1])
        )):
            useful = (kind == 5 and vitals[0] < 75 or kind == 6 and vitals[1] < 60
                      or kind == 7 and vitals[4] + 4 * vitals[5] < 30 or kind == 8 and self._want_weapon(point, vitals))
            near = hypot(point[0] - xy[0], point[1] - xy[1]) <= 380
            if useful and near and point not in self.passed_pickups and target(("pickup", point), point):
                return
        if frontier is not None and target(("frontier", frontier), self._point(frontier)):
            return
        for i, lock, point in doors:
            if lock is None and target(("door", i), point):
                return

    def _want_weapon(self, point, vitals):
        if point in self.weapons:
            return not self.shotgun or vitals[5] <= 2
        return not self.chaingun or vitals[3] <= 5

    def _turn(self, action, error, tolerance):
        if abs(error) <= tolerance:
            return False
        button = TL if error > 0 else TR
        if abs(error) >= 11 or not (self.last[TL] or self.last[TR]):
            action[button] = 1
        return True

    def _move(self, action, xy, point, angle, vitals):
        dx, dy = point[0] - xy[0], point[1] - xy[1]
        error = delta(bearing(dx, dy), angle)
        self._turn(action, error, 6)
        if abs(error) <= 17 and hypot(dx, dy) > max(5, vitals[14] * 3):
            action[FWD] = 1

    def _clear(self, xy, point):
        dx, dy = point[0] - xy[0], point[1] - xy[1]
        count = max(1, int(hypot(dx, dy) / 12))
        for i in range(1, count + 1):
            c = self._cell(xy[0] + dx * i / count, xy[1] + dy * i / count)
            if c in self.shut or c not in self.cells or not self.seen[c]:
                return False
        return True

    def _use(self, action, xy, point, angle, ident):
        dx, dy = point[0] - xy[0], point[1] - xy[1]
        if self._turn(action, delta(bearing(dx, dy), angle), 6):
            return
        if not self.last[USE] and self.step - self.pressed.get(ident, -30) >= 26:
            action[USE] = 1
            self.pressed[ident] = self.step

    def _waypoint(self, xy):
        while self.path and self.path[0] not in self.shut:
            px, py = self._point(self.path[0])
            if hypot(px - xy[0], py - xy[1]) > 22:
                break
            self.path.popleft()
        for j, cell in reversed(list(enumerate(islice(self.path, 13)))):
            point = self._point(cell)
            if j == 0 or self._clear(xy, point):
                for _ in range(j):
                    self.path.popleft()
                return point
        return None

    def _navigate(self, action, xy, angle, held, opened, vitals):
        if self.recover:
            action[BACK if self.recover > 4 else self.recover_turn] = 1
            self.recover -= 1
            return
        if self.goal and self.goal[0] == "frontier" and all(self.seen[n] for n in self.links[self.goal[1]]):
            self.goal = None
        if self.goal is None:
            self._plan(xy, held, opened, vitals)
        if self.goal is None:
            return
        kind, index = self.goal
        if ((kind == "key" and held[index]) or (kind == "door" and index // 2 in opened)
                or (kind == "pickup" and index in self.passed_pickups)):
            self.goal = None
            return
        if kind == "exit" and self.exit["type"] == "switch":
            ex, ey = self.exit["position"]
            if hypot(ex - xy[0], ey - xy[1]) <= 62:
                self._use(action, xy, (ex, ey), angle, "exit")
                return
        point = self._waypoint(xy)
        first = self.path[0] if self.path else None
        door = self.door_at[first] if first in self.shut else index // 2 if kind == "door" else None
        if door in self.known_doors and door not in opened:
            px, py = self.doors[door]["position"]
            if hypot(px - xy[0], py - xy[1]) <= 70:
                self._use(action, xy, (px, py), angle, door)
                return
        if point is None:
            point = self.goal_point
            if kind == "exit" and self.exit["type"] == "walk":
                point = tuple(2 * a - b for a, b in zip(self.exit["position"], point))
            elif kind == "frontier" and hypot(point[0] - xy[0], point[1] - xy[1]) <= 30:
                self.frontiers_done.add(index)
                self.goal = None
                return
        self._move(action, xy, point, angle, vitals)

    def act(self, obs) -> np.ndarray:
        state = self.env.privileged_state()
        xy, angle = (state["x"], state["y"]), state["angle"]
        distance, hit, types, features = self._observe(obs, *xy, angle)
        self.step += 1
        action = np.zeros(9, dtype=np.int8)
        vitals = obs["vitals"]
        self.shotgun |= vitals[2] == 3
        self.chaingun |= vitals[2] == 4
        held = tuple(bool(vitals[k] or vitals[k + 3]) for k in (KEY_INDEX[key["color"]] for key in self.keys))
        clearance = state["sector_ceiling"] - state["sector_floor"]
        opened = {i for i in self.known_doors if clearance[self.doors[i]["sector_id"]] >= 56}
        self.opened.update(i for i in opened if self.doors[i]["activation"] == "use")
        self.shut = set().union(*(self.door_cells[i] for i in self.known_doors - opened))
        signature = (len(self.known_keys), self.known_exit, held, frozenset(self.opened))
        if signature != self.signature:
            self.goal = None
            self.signature = signature

        enemies = np.flatnonzero((types >= 1) & (types <= 3) & (features[:, 0] <= 600 / RAY_RANGE))
        rays = np.flatnonzero((hit == 4) & (distance <= 600))
        if vitals[3] > 0 and (len(enemies) or len(rays)):
            if len(enemies):
                target = min(enemies, key=lambda i: features[i, 0] * RAY_RANGE
                             - (180 if types[i] == 2 else 0) + 180 * abs(features[i, 1]))
                d, s, c, fwd, right = features[target]
                reach = d * RAY_RANGE
                error = bearing(c * reach + 1.5 * fwd, s * reach - 1.5 * right)
            else:
                ray = rays[np.argmin(distance[rays])]
                error, reach = delta(RAY_ANGLES[ray], 0), distance[ray]
            tolerance = max(2.5, min(9, degrees(atan2(15, reach))))
            turning = self._turn(action, error, tolerance)
            action[ATTACK] = not turning or abs(error) < 6
            left, right = min(distance[14:19]), min(distance[46:51])
            if self.step >= self.strafe_until or (left if self.strafe == SL else right) < 50:
                self.strafe = SL if left > right else SR
                self.strafe_until = self.step + 12
            if abs(error) <= 25 and (vitals[0] < 50 or max(left, right) > 60):
                action[self.strafe] = 1
            if abs(error) < 32:
                if reach < (135 if self.shotgun else 160) and distance[32] > 60:
                    action[BACK] = 1
                if vitals[2] == 3 and reach > 230 and len(enemies) <= 2 and distance[0] > 130:
                    action[FWD] = 1
            advance = self.opened and reach > 160 and len(enemies) <= 2 and vitals[0] >= 42
            if advance and self.goal is None and self.step % 8 == 0:
                self._plan(xy, held, opened, vitals)
            supplies = (p for p, kind in self.pickups.items() if p not in self.passed_pickups
                        and (kind == 8 and self._want_weapon(p, vitals) or kind == 5 and vitals[0] < 65
                             or kind == 6 and vitals[1] < 35))
            point = min(supplies, key=lambda p: hypot(p[0] - xy[0], p[1] - xy[1]), default=None)
            if point is None or hypot(point[0] - xy[0], point[1] - xy[1]) > 380 or not self._clear(xy, point):
                point = None
                if advance and self.goal is not None:
                    waypoint = self._waypoint(xy) or self.goal_point
                    if self._clear(xy, waypoint):
                        point = waypoint
            if point is not None and (abs(error) < 30 or reach > 180):
                dx, dy = point[0] - xy[0], point[1] - xy[1]
                change = radians(delta(bearing(dx, dy), angle))
                if hypot(dx, dy) > 16:
                    action[:4] = [cos(change) > 0.48, cos(change) < -0.48,
                                  sin(change) > 0.48, sin(change) < -0.48]
            if not advance and any(self.last[:4]):
                self.goal = None
            self.anchor, self.stalled = xy, 0
        else:
            if vitals[3] <= 0 and np.any(vitals[4:8] > 0) and self.step - self.weapon_step >= 12:
                self.weapon_step = self.step
                action[NEXT_WEAPON] = 1
            if self.anchor is None or hypot(*(a - b for a, b in zip(xy, self.anchor))) > 16:
                self.anchor, self.stalled = xy, 0
            if any(self.last[:4]):
                self.stalled += 1
            if self.stalled >= 12 and not self.recover:
                if self.goal is not None:
                    self.tried[self.goal] = self.step + 32
                self.goal, self.stalled = None, 0
                self.recover, self.recover_turn = 7, self.rng.choice((TL, TR))
            self._navigate(action, xy, angle, held, opened, vitals)
        self.last = action.copy()
        return action


def _check_one(job):
    wad, episode_ticks = job
    meta = json.loads(wad.with_suffix(".json").read_text())
    teacher_seconds = 0.0
    with closing(make_env(wad, episode_ticks=episode_ticks, render_buffers=False)) as env:
        obs, _ = env.reset(seed=0)
        tracker = EpisodeTracker(env)
        tracker.reset()
        teacher = Teacher(meta, env)
        done = False
        while not done:
            start = process_time()
            action = teacher.act(obs)
            teacher_seconds += process_time() - start
            obs, _, terminated, truncated, info = env.step(action)
            tracker.update(info)
            done = terminated or truncated
        result = tracker.summary()
        reason = ""
        if not result["exit_reached"]:
            reason = "death" if result["died"] else "timeout"
            reason += (f" at ({tracker.state['x']:.0f}, {tracker.state['y']:.0f})"
                       f" goal={teacher.goal} ammo={obs['vitals'][3]:.0f}"
                       f" keys={result['keys_picked']}/{len(meta['keys'])}")
        return meta["tier"], wad.stem, result, teacher_seconds, reason


def teacher_check(wads, episode_ticks=4200, workers=1):
    jobs = [(Path(wad), episode_ticks) for wad in wads]
    if workers == 1:
        results = list(map(_check_one, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_check_one, jobs))
    for tier in sorted({row[0] for row in results}):
        rows = [row for row in results if row[0] == tier]
        summaries = [row[2] for row in rows]
        n = len(rows)
        exits = [r["decisions"] for r in summaries if r["exit_reached"]]
        deaths = sum(r["died"] for r in summaries)
        fields = dict(keys="keys_picked", locks="locks_unlocked", sectors="sectors_visited", kills="kills")
        means = " ".join(f"{label}={np.mean([r[key] for r in summaries]):.2f}" for label, key in fields.items())
        exit_mean = f"{np.mean(exits):.1f}" if exits else "-"
        speed = sum(r["decisions"] for r in summaries) / sum(row[3] for row in rows)
        print(f"T{tier}: exits={len(exits)}/{n} ({len(exits)/n:.1%}) {means}"
              f" deaths={deaths}/{n} ({deaths/n:.1%}) mean_decisions_to_exit={exit_mean}"
              f" teacher_steps/s/core={speed:.0f}")
        for name, reason in [(row[1], row[4]) for row in rows if row[4]][:4]:
            print(f"  {name}: {reason}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", nargs="+", required=True, type=Path)
    parser.add_argument("--per-tier", type=int, default=15)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    wads = [wad for path in args.check for wad in (
        [path] if path.is_file() else sorted(path.glob("*.wad"))[:args.per_tier]
    )]
    if not wads or args.workers < 1:
        parser.error("provide WADs and at least one worker")
    teacher_check(wads, 4200, args.workers)


if __name__ == "__main__":
    main()
