"""Training-only acceleration for the official ViZDoom observation contract."""

import ctypes
from functools import cache
import math
import os
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import vizdoom as vd
from doom_env import sensors as D, spaces as S
from doom_env.wrapper import DoomEnv, GV, _V


_INTERSECTIONS = r"""
#include <math.h>
#include <stddef.h>

void cast(size_t count, size_t lines, const double *rays, const double *offset,
          const double *delta, double lower, double upper, double *dist,
          size_t *index, unsigned char *blocked) {
    for (size_t i = 0; i < count; ++i) {
        double rx = rays[2*i], ry = rays[2*i+1], best = upper;
        for (size_t j = 0; j < lines; ++j) {
            double dx = delta[2*j], dy = delta[2*j+1];
            double denom = rx * dy - ry * dx;
            if (!(fabs(denom) > 1e-9))
                continue;
            double wx = offset[2*j], wy = offset[2*j+1];
            double t = (wx * dy - wy * dx) / denom;
            if (!(t > lower && t < best))
                continue;
            double u = (wx * ry - wy * rx) / denom;
            if (!(u >= 0.0 && u <= 1.0))
                continue;
            if (blocked) {
                blocked[i] = 1;
                break;
            }
            index[i] = j;
            best = t;
        }
        if (dist)
            dist[i] = best;
    }
}
"""


@cache
def _load_cast():
    """Build once per process, with the same separate multiply/subtract as NumPy."""
    with TemporaryDirectory(prefix="doom-fastenv-") as tmp:
        library = os.path.join(tmp, "intersections.so")
        try:
            subprocess.run(
                ["cc", "-O3", "-ffp-contract=off", "-shared", "-fPIC", "-x", "c",
                 "-", "-o", library],
                input=_INTERSECTIONS, text=True, capture_output=True, check=True,
            )
            cast = ctypes.CDLL(library).cast
        except (OSError, subprocess.CalledProcessError):
            return None
    cast.argtypes = [ctypes.c_size_t] * 2 + [ctypes.c_void_p] * 3 + [
        ctypes.c_double, ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    cast.restype = None
    return cast


class _Geometry(D.LevelGeometry):
    def prepare(self):
        self.delta = self.p2 - self.p1
        self._b = np.where(self.one_sided, self.sec_a, self.sec_b)
        self._one_block = self.one_sided & ~self.passable_same_sector
        self._two = ~self.one_sided
        self.floor = self.ceil = None

    def update(self, sectors):
        if not self.ordered:
            return super().update(sectors)
        floor = np.array([s.floor_height for s in sectors], np.float64)
        ceil = np.array([s.ceiling_height for s in sectors], np.float64)
        unchanged = np.array_equal(floor, self.floor) and np.array_equal(ceil, self.ceil)
        self.floor, self.ceil = floor, ceil
        if unchanged:
            return
        a, b = self.sec_a, self._b
        opening = np.minimum(ceil[a], ceil[b]) - np.maximum(floor[a], floor[b])
        low = opening < D.PLAYER_HEIGHT
        step = np.abs(floor[a] - floor[b])
        self.move_block = self._one_block | (self._two & (self.flag_blocking | low | (step > D.MAX_STEP_UP)))
        self.sight_block = self._one_block | (self._two & (opening <= 0))
        lock = np.maximum(self.door_lock[a], self.door_lock[b])
        hit = np.full(len(a), D.RAY_WALL, np.int64)
        hit[self._two & low & (lock == 0)] = D.RAY_DOOR
        hit[self._two & low & (lock > 0)] = D.RAY_LOCKED
        self.hit_type = hit


class _Sensors(D.Sensors):
    def _cast(self, origin, vectors, idx, *, sight=False):
        geo = self.geo
        offset = geo.p1[idx] - origin
        delta = geo.delta[idx]
        if sight:
            blocked = np.zeros(len(vectors), bool)
            _load_cast()(len(vectors), len(idx), vectors.ctypes.data, offset.ctypes.data,
                         delta.ctypes.data, 1e-6, 1.0 - 1e-6, None, None, blocked.ctypes.data)
            return blocked
        dist = np.empty(len(vectors), np.float64)
        best = np.zeros(len(vectors), np.uintp)
        _load_cast()(len(vectors), len(idx), vectors.ctypes.data, offset.ctypes.data,
                     delta.ctypes.data, 1e-6, np.inf, dist.ctypes.data, best.ctypes.data, None)
        hit = np.where(np.isfinite(dist), geo.hit_type[idx[best]], D.RAY_NONE) if len(idx) else best.astype(np.int64)
        return dist, hit

    def compute(self, px, py, heading, pvel, objects):
        geo = self.geo
        origin = np.array([px, py], np.float64)
        idx = geo.nearby(px, py, S.RAY_RANGE)
        angles = heading + D._RAY_ANGLES
        dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        dist, hit = self._cast(origin, dirs, idx[geo.move_block[idx]])

        rows, keys = [], {}
        classes = D._CLASS_CACHE
        # ViZDoom 1.3.3 exposes the same values through one binding call per actor.
        for oid, _, x, y, _, _, _, _, vx, vy, _, name, category in map(vd.Object.__getstate__, objects):
            info = classes.get(name)
            if info is None:
                kind = None if category == "Self" else D.classify(name, category)
                info = (D.TYPE_ID[kind], D.MONSTER_RADIUS.get(name, D.DEFAULT_RADIUS)) if kind else (0, 0.0)
                if category != "Monster":
                    classes[name] = info
            if info[0]:
                if info[0] == D._KEY_TYPE:
                    keys[oid] = name
                rows.append((info[0], x, y, vx, vy, info[1]))
        self.present_keys = keys
        arr = np.array(rows, np.float64).reshape(-1, 6)
        etypes = arr[:, 0].astype(np.int64)
        rel_xy = arr[:, 1:3] - origin
        edist = np.hypot(rel_xy[:, 0], rel_xy[:, 1])
        keep = (edist <= D.ENTITY_MAX_DISTANCE) & (edist > 1e-6)
        arr, etypes, rel_xy, edist = arr[keep], etypes[keep], rel_xy[keep], edist[keep]
        rel_angle = (np.arctan2(rel_xy[:, 1], rel_xy[:, 0]) - heading + np.pi) % (2 * np.pi) - np.pi
        radius = arr[:, 5]

        ray_code = D._RAY_CODE_BY_TYPE[etypes]
        solid = ray_code != D.RAY_NONE
        if solid.any():
            c = rel_xy[solid]
            rad = radius[solid]
            tc = dirs @ c.T
            d2 = (c * c).sum(axis=1)[None, :] - tc**2
            inside = (tc > 0) & (d2 <= rad[None, :] ** 2)
            t_hit = np.where(inside, np.maximum(tc - np.sqrt(np.maximum(rad[None, :] ** 2 - d2, 0.0)), 0.0), np.inf)
            k = np.argmin(t_hit, axis=1)
            t_best = t_hit[np.arange(S.NUM_RAYS), k]
            closer = t_best < dist
            dist = np.where(closer, t_best, dist)
            hit = np.where(closer, ray_code[solid][k], hit)
        in_range = dist <= S.RAY_RANGE
        rays = {
            "distance": np.where(in_range, dist / S.RAY_RANGE, 1.0).astype(np.float32),
            "hit_type": np.where(in_range, hit, D.RAY_NONE).astype(np.int64),
        }

        vis = np.flatnonzero(np.abs(rel_angle) <= D.HALF_FOV + np.arctan2(radius, edist))
        if len(vis):
            sidx = geo.nearby(px, py, float(edist[vis].max()))
            sidx = sidx[geo.sight_block[sidx]]
            fx, fy = math.cos(heading), math.sin(heading)
            f1 = (geo.p1[sidx, 0] - px) * fx + (geo.p1[sidx, 1] - py) * fy
            f2 = (geo.p2[sidx, 0] - px) * fx + (geo.p2[sidx, 1] - py) * fy
            sidx = sidx[np.maximum(f1, f2) > 0]
            vis = vis[~self._cast(origin, arr[vis, 1:3] - origin, sidx, sight=True)]
        vis = vis[np.argsort(edist[vis], kind="stable")][:S.MAX_ENTITIES]
        n = len(vis)
        feats = np.zeros((S.MAX_ENTITIES, len(S.ENTITY_FEATURES)), np.float32)
        etype = np.zeros(S.MAX_ENTITIES, np.int64)
        mask = np.zeros(S.MAX_ENTITIES, np.int8)
        if n:
            fwd, right = D.ego_rotate(arr[vis, 3] - pvel[0], arr[vis, 4] - pvel[1], heading)
            ang = rel_angle[vis]
            feats[:n] = np.stack([edist[vis] / S.RAY_RANGE, np.sin(ang), np.cos(ang), fwd, right], axis=1)
            etype[:n] = etypes[vis]
            mask[:n] = 1
        return rays, {"features": feats, "entity_type": etype, "mask": mask}


class _FastEnv(DoomEnv):
    def _observe(self, state, first=False):
        geo = self._geometry
        if type(geo) is D.LevelGeometry:
            geo.__class__ = _Geometry
            geo.prepare()
            self._sensors = _Sensors(geo)

        self._last_vars = v = np.asarray(state.game_variables, np.float64)
        self._last_sectors = sectors = state.sectors
        geo.update(sectors)
        heading = math.radians(v[_V[GV.ANGLE]])
        pvel = (v[_V[GV.VELOCITY_X]], v[_V[GV.VELOCITY_Y]])
        rays, entities = self._sensors.compute(v[_V[GV.POSITION_X]], v[_V[GV.POSITION_Y]], heading, pvel, state.objects)
        if first:
            self._keys.reset(self._sensors.present_keys)
        else:
            self._keys.update(self._sensors.present_keys)
        fwd, right = D.ego_rotate(*pvel, heading)
        vitals = np.empty(len(S.VITALS_FIELDS), np.float32)
        vitals[:8] = v[:8]
        vitals[8:14] = self._keys.held
        vitals[14:17] = (fwd, right, v[_V[GV.VELOCITY_Z]])

        if self.render_buffers:
            rgb = np.ascontiguousarray(state.screen_buffer, dtype=np.uint8)
            depth = np.ascontiguousarray(state.depth_buffer, dtype=np.uint8)
        else:
            rgb = np.zeros((S.SCREEN_HEIGHT, S.SCREEN_WIDTH, 3), np.uint8)
            depth = np.zeros((S.SCREEN_HEIGHT, S.SCREEN_WIDTH), np.uint8)
        self._last_obs = {"rgb": rgb, "depth": depth, "vitals": vitals, "rays": rays, "visible_entities": entities}
        return self._last_obs


def make_fast_env(wad, map_name="MAP01", **kwargs):
    """Create a DoomEnv with the training observation path."""
    factory = _FastEnv if vd.__version__ == "1.3.3" and _load_cast() is not None else DoomEnv
    return factory(wad, map_name, **kwargs)
