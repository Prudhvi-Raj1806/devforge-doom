"""Train a recurrent PPO policy on contract observations and shaped episode rewards."""

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import deque
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from doom_env import make_env
from doom_env.wad import list_maps, read_wad
from doom_env.wrapper import IWAD

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from training.model import ACTION_MASK, ACTIONS, Policy, obs_to_tensor
ACTION_MASK_NP = ACTION_MASK.numpy()
from training.scoring import EpisodeTracker

ROLLOUT, CHUNK = 512, 32
LEARNER_THREADS = 2
GAMMA, LAMBDA = 0.995, 0.95
REWARDS = dict(new_sector=1, new_cell=0.02, key=3, door=1, lock=3,
               exit=15, kill=1, damage=-0.02, died=-5, time=-0.001,
               stuck=0.0, spin=0.0)  # stuck: move pressed but ~no velocity (wall-humping); spin: pure turn, no movement
EP_STATS = ("return", "sectors", "kills", "deaths")


def maps_for(mode, overrides, gen_dir="maps/gen_d35", fd1=False, exclude_maps=""):
    """Returns {"real": [...], "gen": [...]} of (wad, lump); groups are sampled separately."""
    maps = {"real": [], "gen": []}
    if overrides:
        maps["real"] = [(str(Path(wad).resolve()), lump or "MAP01")
                        for wad, _, lump in (spec.partition(":") for spec in overrides)]
    elif mode in ("real", "mixed"):
        maps["real"] = [(IWAD, f"MAP{n:02d}") for n in (6, 8, 9, *range(11, 15), *range(16, 33))]
        if fd1:
            wad = str(Path(IWAD).with_name("freedoom1.wad"))
            lumps = list_maps(read_wad(wad))
            added = 0
            for lump in lumps:
                try:
                    with make_env(wad, lump, render_buffers=False) as env:
                        env.reset(seed=0)
                except Exception as exc:
                    print(f"freedoom1: skipping {lump}: {exc}", flush=True)
                    continue
                maps["real"].append((wad, lump))
                added += 1
            print(f"freedoom1: verified {added}/{len(lumps)} maps", flush=True)
    if not overrides and mode in ("gen", "mixed"):
        for directory in gen_dir.split(","):
            for wad in sorted((ROOT / directory).rglob("*.wad")):
                maps["gen"].extend((str(wad), lump) for lump in list_maps(read_wad(wad)))
    excluded = {lump.strip().upper() for lump in exclude_maps.split(",")}
    maps["real"] = [(wad, lump) for wad, lump in maps["real"] if lump.upper() not in excluded]
    return maps


class PotentialShaping:
    def __init__(self, grid, coefficient):
        from training.teacher import KEY_INDEX

        self.grid, self.coefficient = grid, coefficient
        self.keys = [KEY_INDEX[key["color"]] - 8 for key in grid.keys]
        self.locks = [(door["sector_id"], KEY_INDEX[door["lock"]] - 8, cells, door["position"])
                      for door, cells in zip(grid.doors, grid.door_cells) if door["lock"]]
        self.positions = {("key", i): key["position"] for i, key in enumerate(grid.keys)}
        self.positions.update({("door", sid): position for sid, _, _, position in self.locks})
        self.positions["exit", 0] = grid.exit["position"]
        self.lock_keys = {sid: key for sid, key, _, _ in self.locks}
        targets = {goal: grid._near(position) for goal, position in self.positions.items()}
        targets["exit", 0] = targets["exit", 0] or grid._near(grid.exit["approach"]["position"])
        self.fields = []
        for mask in range(1 << len(self.locks)):
            blocked = set().union(*(cells for i, (_, _, cells, _) in enumerate(self.locks) if mask & (1 << i)))
            self.fields.append({goal: self._distances(cells, blocked) for goal, cells in targets.items()})

    def _distances(self, candidates, blocked):
        if not candidates:
            return {}
        # A closed door can be the destination, but remains blocked in other fields.
        start = candidates[0]
        distance = {start: 0}
        queue = deque([start])
        while queue:
            cell = queue.popleft()
            for neighbor in self.grid.links[cell]:
                if neighbor not in blocked and neighbor not in distance:
                    distance[neighbor] = distance[cell] + 1
                    queue.append(neighbor)
        return distance

    def _cell(self, state):
        xy = state["x"], state["y"]
        cell = self.grid._cell(*xy)
        return cell if cell in self.grid.cells else next(iter(self.grid._near(xy)), None)

    def subgoal(self, state):
        keys = state["keys"]
        mask = 0
        doors = []
        for i, (sid, key, _, _) in enumerate(self.locks):
            if state["sector_ceiling"][sid] - state["sector_floor"][sid] < 56:
                doors.append(("door", sid))
                if not (keys[key] or keys[key + 3]):
                    mask |= 1 << i
        fields = self.fields[mask]
        goals = [("key", i) for i, key in enumerate(self.keys) if not (keys[key] or keys[key + 3])]
        cell = self._cell(state)
        goal = min(goals or doors or [("exit", 0)], key=lambda g: fields[g].get(cell, float("inf")))
        return goal, fields[goal]

    def potential(self, state, field):
        distance = field.get(self._cell(state))
        return None if distance is None else -distance * self.grid.size / 1024

    def aux_target(self, state):
        goal, field = self.subgoal(state)
        distance = self.potential(state, field)
        if distance is None:
            return None
        x, y = self.positions[goal]
        angle = math.atan2(y - state["y"], x - state["x"]) - math.radians(state["angle"])
        kind, index = goal
        keys = state["keys"]
        if kind == "key":
            has_key = False  # subgoal only selects missing keys
        else:
            needed = [self.lock_keys[index]] if kind == "door" else self.lock_keys.values()
            has_key = bool(needed) and all(keys[key] or keys[key + 3] for key in needed)
        return math.sin(angle), math.cos(angle), min(4.0, -distance), has_key

    def reward(self, before, after):
        # Evaluate both positions with the successor's goal and lock topology.
        _, field = self.subgoal(after)
        old, new = self.potential(before, field), self.potential(after, field)
        return 0.0 if old is None or new is None else self.coefficient * (GAMMA * new - old)


# Teacher buttons -> nearest combo in ACTIONS (Hamming distance, ties to the lower index).
def teacher_label(buttons):
    return int(np.abs(ACTIONS - np.asarray(buttons, np.int64)[None]).sum(1).argmin())


def inside(x, y, lines):
    x1, y1, x2, y2 = lines[(lines[:, 1] > y) != (lines[:, 3] > y)].T
    return np.count_nonzero(x < x1 + (y - y1) * (x2 - x1) / (y2 - y1)) % 2 == 1


def random_start(env, rng):
    """Move the freshly reset player, returning updated observations and the chosen sector."""
    state = env.privileged_state()
    gap = state["sector_ceiling"] - state["sector_floor"]
    sectors = [(sid, lines) for sid, lines in env.sector_polygons()
               if len(lines) and sid < len(gap) and gap[sid] >= 56]
    geometry = env._geometry
    game = env._game
    for index in rng.permutation(len(sectors)):
        sid, lines = sectors[index]
        points = lines.reshape(-1, 2)
        lo, hi = np.ceil(points.min(0)).astype(int), np.floor(points.max(0)).astype(int)
        if np.any(hi - lo <= 32):
            continue
        for x, y in rng.integers(lo + 16, hi - 15, size=(32, 2)):
            if not inside(x, y, lines) or np.hypot(x - state["x"], y - state["y"]) < 32:
                continue
            near = geometry.nearby(x, y, 16)
            blocked = near[geometry.move_block[near]]
            a = geometry.p1[blocked]
            delta = geometry.p2[blocked] - a
            offset = np.array([x, y]) - a
            t = (offset * delta).sum(1) / (delta * delta).sum(1)
            if np.any(np.linalg.norm(offset - t.clip(0, 1)[:, None] * delta, axis=1) < 16):
                continue
            game.send_game_command("sv_cheats 1")
            game.send_game_command(f"warp {x} {y}")
            game.make_action([0] * 9, 1)
            current = game.get_state()
            if current is None:
                return None, None
            obs = env._observe(current)
            result = env.privileged_state()
            if np.hypot(x - result["x"], y - result["y"]) < 1:
                return obs, sid
            return None, None
    return None, None


def teleport_proof():
    with make_env(IWAD, "MAP06", render_buffers=False) as env:
        rng = np.random.default_rng(681)
        for seed in range(5):
            env.reset(seed=seed)
            before = env.privileged_state()
            _, sid = random_start(env, rng)
            after = env.privileged_state()
            assert sid is not None and (after["x"], after["y"]) != (before["x"], before["y"])
            assert inside(after["x"], after["y"], dict(env.sector_polygons())[sid])
            print(f'MAP06 seed={seed} ({before["x"]:.1f}, {before["y"]:.1f}) -> '
                  f'({after["x"]:.1f}, {after["y"]:.1f}) sector={sid}', flush=True)


class Rollout:
    def __init__(self, maps, use_rgb, seed, real_frac=0.4, teacher=False, shaping=0, aux=False):
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.maps, self.use_rgb, self.real_frac, self.use_teacher = maps, use_rgb, real_frac, teacher
        self.policy, self.env, self.teacher = Policy(use_rgb).eval(), None, None
        self.shaping = shaping
        self.aux = aux
        self.map_weights = None

    def reset(self):
        # Building an env (WAD parse + engine init) is costly, so replay the same map 3 times in 4.
        if self.env is None or self.rng.random() < 0.25:
            if self.env is not None:
                self.env.close()
            group = "real" if not self.maps["gen"] or (
                self.maps["real"] and self.rng.random() < self.real_frac) else "gen"
            if self.map_weights is None:
                map_index = self.rng.integers(len(self.maps[group]))
            else:
                map_index = self.rng.choice(len(self.maps[group]), p=self.map_weights[group])
                self.map_group, self.map_index = group, int(map_index)
            wad, lump = self.maps[group][map_index]
            ticks = int(self.rng.integers(1400, 4201))
            self.env = make_env(wad, lump, episode_ticks=ticks, render_buffers=self.use_rgb)
        seed = int(self.rng.integers(2**31))
        self.obs, _ = self.env.reset(seed=seed)
        # Fog-of-war teacher labels (training only) on generated maps that ship a sidecar.
        sidecar = Path(self.env.wad).with_suffix(".json")
        self.teacher, self.shaper = None, None
        if (self.shaping or self.aux) and sidecar.exists():
            from training.teacher import Teacher
            meta = json.loads(sidecar.read_text())
            if "passability" in meta:
                self.shaper = PotentialShaping(Teacher(meta, self.env), self.shaping)
        if self.use_teacher and sidecar.exists():
            from training.teacher import Teacher
            self.teacher = self.shaper.grid if self.shaper else Teacher(json.loads(sidecar.read_text()), self.env)
            self.teacher.reset()
        elif self.rng.random() < 0.5:
            warped, _ = random_start(self.env, self.rng)
            if warped is None:
                self.obs, _ = self.env.reset(seed=seed)
            else:
                self.obs = warped
        self.tracker = EpisodeTracker(self.env)
        self.tracker.reset()
        self.hidden, self.prev, self.first = self.policy.initial_hidden(), 0, True
        self.ep_return = 0.0

    def inputs(self):
        state = self.tracker.state
        obs = {k: v[None, None] for k, v in obs_to_tensor(self.obs, self.use_rgb).items()}
        priv = torch.tensor([
            max(0, 1 - state["tic"] / state["episode_ticks"]), state["health"] / 100,
            *state["keys"], len(self.tracker.sectors) / max(1, len(self.tracker.polygons)),
            len(self.tracker.cells) / 256,
        ], dtype=torch.float32)[None, None]
        return obs, torch.tensor([[self.prev]]), priv

    @torch.inference_mode()
    def collect(self, count):
        if self.env is None:
            self.reset()
        rows, initial_hidden, episodes = [], [], []
        segments = [] if self.map_weights is not None else None
        components = dict.fromkeys(REWARDS, 0.0)
        if self.shaping:
            components["shape"] = 0.0
        for index in range(count):
            obs, prev, priv = self.inputs()
            if index % CHUNK == 0:
                initial_hidden.append(self.hidden[0, 0].numpy())
            label = -1
            if self.teacher is not None:
                try:
                    label = teacher_label(self.teacher.act(self.obs))
                    if bool(ACTION_MASK_NP[self.prev, label]):
                        label = -1  # teacher chose an action the student is masked from taking here
                except Exception:
                    self.teacher = None
            logits, value, self.hidden = self.policy(obs, prev, self.hidden, privileged=priv)
            log_probs = logits[0, 0].log_softmax(-1)
            action = int(torch.multinomial(log_probs.exp(), 1).item())
            self.obs, _, terminated, truncated, info = self.env.step(ACTIONS[action])
            done = terminated or truncated
            before = self.tracker.state
            self.tracker.update(info)
            events = self.tracker.events_since_last()
            events["door"] -= events["lock"]
            events["time"] = 1
            buttons = ACTIONS[action]
            speed = abs(float(self.obs["vitals"][14])) + abs(float(self.obs["vitals"][15]))
            events["stuck"] = int(bool(buttons[:4].any()) and speed < 1.0)
            events["spin"] = int(bool(buttons[4:6].any()) and not buttons[:4].any() and not buttons[6])
            shaped = {name: REWARDS[name] * events[name] for name in REWARDS}
            if self.shaping and self.shaper is not None:
                shaped["shape"] = self.shaper.reward(before, self.tracker.state)
            reward = sum(shaped.values())
            for name, amount in shaped.items():
                components[name] += amount
            self.ep_return += reward
            rows.append({**{k: v[0, 0] for k, v in obs.items()}, "prev": prev[0, 0],
                         "priv": priv[0, 0], "reset": self.first, "action": action,
                         "logp": log_probs[action], "teacher_action": label, "value": value[0, 0],
                         "reward": reward, "done": done})
            if self.aux:
                target = self.shaper.aux_target(before) if self.shaper is not None else None
                rows[-1]["aux_target"] = np.array(target or (0, 0, 0, 0), dtype=np.float32)
                rows[-1]["aux_valid"] = target is not None
            self.prev, self.first = action, False
            if segments is not None and (done or index == count - 1):
                segments.append((index + 1, self.map_group, self.map_index, time.monotonic_ns()))
            if done:
                summary = self.tracker.summary()
                episodes.append((self.ep_return, summary["sectors_visited"], summary["kills"], summary["died"]))
                self.reset()
        obs, prev, priv = self.inputs()
        _, bootstrap, _ = self.policy(obs, prev, self.hidden, privileged=priv)
        data = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
        result = data, np.stack(initial_hidden), bootstrap.item(), episodes, components
        return result if segments is None else (*result, segments)


def worker(pipe, maps, use_rgb, seed, real_frac, teacher, shaping=0, aux=False):
    for item in filter(None, os.environ.get("DOOM_REWARDS", "").split(",")):
        name, value = item.split("=")
        REWARDS[name] = float(value)
    rollout = Rollout(maps, use_rgb, seed, real_frac, teacher, shaping, aux)
    try:
        while (job := pipe.recv()) is not None:
            weights, count, *map_weights = job
            if map_weights:
                rollout.map_weights = map_weights[0]
            rollout.policy.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
            pipe.send(rollout.collect(count))
    except EOFError:
        pass
    finally:
        if rollout.env is not None:
            rollout.env.close()
        pipe.close()


def chunks_with_gae(data, hidden, bootstrap):
    values = data["value"]
    advantage = np.empty_like(values)
    future = 0.0
    # The remaining budget is part of the task, so timeout ends the return.
    for index in reversed(range(len(values))):
        carry = GAMMA * (not data["done"][index])
        delta = data["reward"][index] + carry * bootstrap - values[index]
        future = delta + carry * LAMBDA * future
        advantage[index] = future
        bootstrap = values[index]
    data["advantage"], data["target"] = advantage, advantage + values
    return [
        ({k: torch.as_tensor(v[start:start + CHUNK]) for k, v in data.items()}, torch.from_numpy(h))
        for start, h in zip(range(0, len(values), CHUNK), hidden)
    ]


def update(policy, optimizer, chunks, entropy_coef, bc_coef, aux_coef=0):
    advantages = torch.cat([chunk["advantage"] for chunk, _ in chunks])
    mean, std = advantages.mean(), advantages.std(unbiased=False).clamp_min(1e-6)
    stats = []
    aux_total, aux_count = 0.0, 0
    for _ in range(3):
        for indices in torch.randperm(len(chunks)).split(12):
            batch, hidden = zip(*(chunks[i] for i in indices.tolist()))
            data = {k: pad_sequence([chunk[k] for chunk in batch]) for k in batch[0]}
            lengths = torch.tensor([len(chunk["action"]) for chunk in batch])
            valid = torch.arange(len(data["action"]))[:, None] < lengths
            obs = {k: data[k] for k in ("rays", "entities", "mask", "vitals", "rgb") if k in data}
            result = policy(obs, data["prev"], torch.stack(hidden)[None],
                            data["reset"], data["priv"], predict_aux=bool(aux_coef))
            logits, value, _ = result[:3]
            log_dist = logits[valid].log_softmax(-1)
            logp = log_dist.gather(1, data["action"][valid].unsqueeze(1)).squeeze(1)
            log_ratio = logp - data["logp"][valid]
            ratio = log_ratio.exp()
            adv = (data["advantage"][valid] - mean) / std
            actor = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
            entropy = -(log_dist.exp() * log_dist).sum(-1).mean()
            value_loss = F.mse_loss(value[valid], data["target"][valid])
            loss = actor + 0.5 * value_loss - entropy_coef * entropy
            if bc_coef and "teacher_action" in data:
                labels = data["teacher_action"][valid]
                labeled = labels >= 0
                if labeled.any():
                    loss = loss + bc_coef * F.nll_loss(log_dist[labeled], labels[labeled])
            if aux_coef:
                labeled = valid & data["aux_valid"]
                if labeled.any():
                    pred, target = result[3][labeled], data["aux_target"][labeled]
                    aux_loss = (F.mse_loss(pred[:, :2], target[:, :2])
                                + F.huber_loss(pred[:, 2], target[:, 2])
                                + F.binary_cross_entropy_with_logits(pred[:, 3], target[:, 3]))
                    loss = loss + aux_coef * aux_loss
                    aux_count += len(target)
                    aux_total += aux_loss.item() * len(target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            kl = (ratio - 1 - log_ratio).mean()
            stats.append((entropy.item(), kl.item(), value_loss.item()))
    metrics = np.mean(stats, axis=0)
    return (*metrics, aux_total / max(aux_count, 1)) if aux_coef else metrics


def save(directory, steps, policy):
    state = {"steps": steps, "policy": policy.state_dict(), "use_rgb": policy.use_rgb}
    if steps // 250_000 != (steps - ROLLOUT * 16) // 250_000:
        torch.save(state, directory / f"step_{steps}.pt")
    latest = directory / ".latest.pt"
    torch.save(state, latest)
    latest.replace(directory / "latest.pt")


def load_widened(policy, weights):
    """Load a checkpoint; if the new policy has extra input features (e.g. RGB added), the old
    input-layer columns are copied and the new ones start at zero, so behaviour is unchanged at step 0."""
    own = policy.state_dict()
    if not hasattr(policy, "aux"):
        weights = {k: v for k, v in weights.items() if not k.startswith("aux.")}
    for name, value in weights.items():
        if name in own and own[name].shape != value.shape and name == "input.0.weight":
            widened = torch.zeros_like(own[name])
            widened[:, :value.shape[1]] = value
            weights[name] = widened
    missing, unexpected = policy.load_state_dict(weights, strict=False)
    assert not unexpected and all(k.startswith(("rgb.", "aux.")) for k in missing), (missing, unexpected)
    if any(k.startswith("rgb.") for k in missing):
        print("init: widened input layer, new modules start fresh: ['rgb']")
    if any(k.startswith("aux.") for k in missing):
        print("init: new modules start fresh: ['aux']")


class LevelReplay:
    def __init__(self, maps):
        self.names = {g: [f"{Path(wad).stem}:{lump}" for wad, lump in levels]
                      for g, levels in maps.items() if levels}
        self.scores = {g: np.zeros(len(names)) for g, names in self.names.items()}
        self.last_seen = {g: np.zeros(len(names), dtype=np.int64) for g, names in self.names.items()}
        self.clock = 0

    def update(self, observations):
        # Worker completion order decides which score survives when both visit the same map.
        for _, group, index, score in sorted(observations):
            self.clock += 1
            self.last_seen[group][index] = self.clock
            self.scores[group][index] = score

    def weights(self):
        weights = {}
        for group, scores in self.scores.items():
            seen = self.last_seen[group] > 0
            priority = np.ones(len(scores))
            if seen.any():
                _, ranks = np.unique(-scores[seen], return_inverse=True)
                rank_weight = (ranks + 1.0) ** (-1 / 0.1)
                age = self.clock + 1 - self.last_seen[group][seen]
                priority[seen] = 0.7 * rank_weight / rank_weight.sum() + 0.3 * age / age.sum()
                priority[~seen] = priority[seen].max()
            weights[group] = priority / priority.sum()
        return weights

    def log(self, weights, iteration, steps, path):
        ranked = sorted((weight, name) for group, names in self.names.items()
                        for weight, name in zip(weights[group], names))
        print("plr_top5=" + ",".join(name for _, name in ranked[-1:-6:-1]), flush=True)
        if path:
            table = {g: [dict(name=name, weight=weight, score=score if last else None,
                              staleness=self.clock + 1 - last)
                         for name, weight, score, last in zip(names, weights[g], self.scores[g].tolist(),
                                                              self.last_seen[g].tolist())]
                     for g, names in self.names.items()}
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(path.suffix + ".tmp")
            temp.write_text(json.dumps(dict(iteration=iteration, step=steps, groups=table)))
            temp.replace(path)


def train(args, maps):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    policy = Policy(args.use_rgb, aux=bool(args.aux))
    if args.init:
        state = torch.load(args.init, map_location="cpu", weights_only=True)
        load_widened(policy, state.get("policy", state))
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    directory = ROOT / "checkpoints" / args.run
    directory.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    workers = []
    start = time.perf_counter()
    steps = 0
    plr = LevelReplay(maps) if args.plr else None
    map_weights = (plr.weights(),) if plr else ()
    iteration = 0
    try:
        for index in range(args.workers):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(child, maps, args.use_rgb, args.seed + index + 1,
                                                        args.real_frac, args.bc_coef > 0, args.shaping,
                                                        bool(args.aux)))
            proc.start()
            child.close()
            workers.append((parent, proc))
        # Workers collect the next rollout with the pre-update weights while the learner updates
        # (one iteration of policy lag; the PPO ratio uses the behaviour log-probs, so it stays correct).
        def dispatch(sent):
            weights = {k: v.detach().numpy() for k, v in policy.state_dict().items()
                       if not k.startswith("aux.")}
            counts = [min(ROLLOUT, max(0, args.total_steps - sent - i * ROLLOUT)) for i in range(len(workers))]
            active = [(pipe, count) for (pipe, _), count in zip(workers, counts) if count]
            for pipe, count in active:
                pipe.send((weights, count, *map_weights))
            return active, sent + sum(counts)

        active, sent = dispatch(0)
        while active:
            tick = time.perf_counter()
            chunks, episodes = [], []
            observations = []
            rewards = dict.fromkeys(REWARDS, 0.0)
            for pipe, count in active:
                data, hidden, bootstrap, done, components, *segments = pipe.recv()
                assert len(data["action"]) == count
                chunks.extend(chunks_with_gae(data, hidden, bootstrap))
                if plr:
                    offset = 0
                    for end, group, index, timestamp in segments[0]:
                        score = float(np.abs(data["advantage"][offset:end]).mean())
                        observations.append((timestamp, group, index, score))
                        offset = end
                episodes.extend(done)
                for name, value in components.items():
                    rewards[name] = rewards.get(name, 0.0) + value
            collected = sum(count for _, count in active)
            steps += collected
            iteration += 1
            if plr:
                plr.update(observations)
                map_weights = (plr.weights(),)
            active, sent = dispatch(sent)
            torch.set_num_threads(LEARNER_THREADS)
            entropy_coef = args.entropy + (args.entropy_end - args.entropy) * steps / args.total_steps
            # Imitation weight anneals linearly bc_coef -> bc_end over training.
            bc_coef = args.bc_coef + (args.bc_end - args.bc_coef) * steps / args.total_steps
            entropy, kl, value, *aux = update(policy, optimizer, chunks, entropy_coef, bc_coef, args.aux)
            save(directory, steps, policy)
            sps = collected / (time.perf_counter() - tick)
            ep = np.mean(episodes, axis=0) if episodes else [float("nan")] * len(EP_STATS)
            metrics = " ".join(f"{k}/ep={v:.2f}" for k, v in zip(EP_STATS, ep))
            parts = " ".join(f"{k}={v:+.2f}" for k, v in rewards.items())
            aux_metric = f" aux_loss={aux[0]:.4f}" if aux else ""
            print(f"step={steps} sps={sps:.0f} episodes={len(episodes)} {metrics} "
                  f"entropy={entropy:.3f} kl={kl:.4f} value_loss={value:.3f}{aux_metric} | {parts}", flush=True)
            if plr:
                path = args.plr_log if iteration % 50 == 0 or not active else None
                plr.log(map_weights[0], iteration, steps, path)
    finally:
        for pipe, _ in workers:
            pipe.close()
        for _, proc in workers:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()
                proc.join()
    elapsed = time.perf_counter() - start
    print(f"Done steps={steps} elapsed={elapsed:.1f}s sps={steps / elapsed:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run")
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--total-steps", type=lambda value: int(float(value)), default=2_000_000)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--maps", choices=("real", "gen", "mixed"), default="mixed")
    parser.add_argument("--map", action="append", metavar="WAD[:MAP]")
    parser.add_argument("--use-rgb", action="store_true")
    parser.add_argument("--bc-coef", type=float, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--bc-end", type=float)
    parser.add_argument("--real-frac", type=float, default=0.4)
    parser.add_argument("--plr", action="store_true", help="enable prioritized level replay within each map group")
    parser.add_argument("--plr-log", type=Path, help="write PLR weights as JSON every 50 iterations and at completion")
    parser.add_argument("--gen-dir", default="maps/gen_d35")
    parser.add_argument("--shaping", type=float, default=0, metavar="COEF",
                        help="weight for geodesic potential shaping on maps with sidecars")
    parser.add_argument("--aux", type=float, default=0, metavar="COEF",
                        help="weight for subgoal and key auxiliary losses on maps with sidecars")
    parser.add_argument("--fd1", action="store_true", help="add Freedoom 1 maps to the real group")
    parser.add_argument("--exclude-maps", default="", help="comma-separated real map lumps to exclude")
    parser.add_argument("--reward", action="append", default=[], metavar="NAME=VALUE",
                        help="override a shaped-reward weight, e.g. --reward exit=40 --reward died=-10")
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--entropy-end", type=float)
    parser.add_argument("--seed", type=int, default=681)
    parser.add_argument("--teleport-proof", action="store_true")
    args = parser.parse_args()
    if args.teleport_proof:
        teleport_proof()
        return
    if not args.run or args.workers < 1 or args.total_steps < 1:
        parser.error("training needs --run and positive --workers and --total-steps")
    if not math.isfinite(args.aux) or args.aux < 0:
        parser.error("--aux must be nonnegative and finite")
    maps = maps_for(args.maps, args.map, args.gen_dir, args.fd1, args.exclude_maps)
    if not any(maps.values()):
        parser.error("no maps found")
    for item in args.reward:
        name, value = item.split("=")
        assert name in REWARDS, f"unknown reward {name}; choose from {list(REWARDS)}"
        REWARDS[name] = float(value)
    os.environ["DOOM_REWARDS"] = ",".join(f"{k}={v}" for k, v in REWARDS.items())
    print("rewards:", REWARDS, flush=True)
    if args.bc_end is None:
        args.bc_end = args.bc_coef
    if args.entropy_end is None:
        args.entropy_end = args.entropy
    print(f"run={args.run} workers={args.workers} maps={len(maps["real"])}+{len(maps["gen"])} steps={args.total_steps} rgb={args.use_rgb}", flush=True)
    train(args, maps)


if __name__ == "__main__":
    main()
