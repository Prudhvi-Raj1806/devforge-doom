"""Training-side score proxy. The hidden evaluator's weights are unknown."""

from math import floor

import numpy as np

EVENTS = ("new_sector", "new_cell", "key", "door", "lock", "kill", "damage", "died", "exit")


class EpisodeTracker:
    def __init__(self, env):
        self.env = env
        self.polygons = None

    def reset(self):
        if self.polygons is None:
            self.polygons, bounds = [], []
            for sid, lines in self.env.sector_polygons():
                if lines.size:
                    points = lines.reshape(-1, 2)
                    bounds.append((*points.min(axis=0), *points.max(axis=0)))
                    self.polygons.append((sid, lines))
            self.bounds = np.array(bounds).reshape(-1, 4)
        self.state = self.env.privileged_state()
        self.initial_ceiling = self.state["sector_ceiling"]
        self.sectors, self.cells = set(), set()
        self.opened = np.zeros_like(self.state["door_lock"], dtype=bool)
        self.totals = dict.fromkeys(EVENTS, 0)
        self.events = self.totals.copy()
        self.decisions = 0
        self._visit(self.state)

    def _visit(self, state):
        x, y = state["x"], state["y"]
        left, bottom, right, top = self.bounds.T
        candidates = np.flatnonzero((left <= x) & (x < right) & (bottom <= y) & (y < top))
        before = len(self.sectors)
        for index in candidates:
            sid, lines = self.polygons[index]
            if sid in self.sectors:
                continue
            x1, y1, x2, y2 = lines[(lines[:, 1] > y) != (lines[:, 3] > y)].T
            crossings = x < x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if np.count_nonzero(crossings) % 2:
                self.sectors.add(sid)
        cell = (floor(x / 64), floor(y / 64))
        new_cell = int(cell not in self.cells)
        self.cells.add(cell)
        return len(self.sectors) - before, new_cell

    def update(self, info):
        state = self.env.privileged_state()
        locks = state["door_lock"]
        raised = state["sector_ceiling"] - self.initial_ceiling >= 40
        opened = (locks >= 0) & raised & ~self.opened
        self.opened |= opened
        new_sector, new_cell = self._visit(state)
        self.events = dict(
            new_sector=new_sector, new_cell=new_cell,
            key=int(np.count_nonzero((state["keys"] > 0) & (self.state["keys"] == 0))),
            door=int(np.count_nonzero(opened)), lock=int(np.count_nonzero(opened & (locks > 0))),
            kill=state["kills"] - self.state["kills"],
            damage=state["damage_taken"] - self.state["damage_taken"],
            died=int(state["dead"] and not self.state["dead"]),
            exit=int(state["exit_reached"] and not self.state["exit_reached"]),
        )
        for event, count in self.events.items():
            self.totals[event] += count
        self.state = state
        self.decisions += 1

    def events_since_last(self):
        return self.events.copy()

    def summary(self):
        t, state = self.totals, self.state
        # Proxy points: exit 100, plus 20 each scaled by health/100 and remaining time.
        # Keys 15, doors 5, locks 15 (in addition to the door), sectors 2, kills 3.
        # Damage costs 0.05/HP. Death costs 20 before halfway and 5 thereafter.
        score = (15 * t["key"] + 5 * t["door"] + 15 * t["lock"]
                 + 2 * len(self.sectors) + 3 * t["kill"] - 0.05 * t["damage"])
        elapsed = state["tic"] / state["episode_ticks"]
        if state["exit_reached"]:
            score += 100 + 20 * state["health"] / 100 + 20 * max(0, 1 - elapsed)
        if state["dead"]:
            score -= 20 if elapsed < 0.5 else 5
        return dict(
            score=score, exit_reached=state["exit_reached"], keys_picked=t["key"],
            doors_opened=t["door"], locks_unlocked=t["lock"], sectors_visited=len(self.sectors),
            cells_visited=len(self.cells), kills=t["kill"], damage_taken=t["damage"],
            died=state["dead"], decisions=self.decisions, tic=state["tic"],
            health=state["health"], timeout=state["timeout"],
        )
