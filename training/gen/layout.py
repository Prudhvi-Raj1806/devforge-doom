"""Build a gated room graph, then place sectors and objects in world coordinates."""
import os

from dataclasses import dataclass
from random import Random

PITCH = 864
CELL = 32
DIRECTIONS = [(1, 0), (0, 1), (-1, 0), (0, -1)]
KEYS = {"blue": (5, 26), "yellow": (6, 27), "red": (13, 28)}
STYLES = [
    (("STARTAN2", "STARTAN3", "STARG3"), "FLOOR0_1", "CEIL1_1"),
    (("METAL2", "TEKWALL4", "COMPTALL"), "FLAT5_4", "CEIL3_5"),
    (("BROWN1", "BROWNGRN", "STONE2"), "FLOOR4_8", "CEIL3_3"),
    (("BRICK7", "BSTONE1", "BSTONE2"), "FLAT5_5", "CEIL5_1"),
]


@dataclass
class Sector:
    rectangles: list
    floor: int
    ceiling: int
    light: int
    wall: str
    flat: str
    ceiling_flat: str
    tag: int = 0


def add(point, direction, distance=1):
    return tuple(p + distance * d for p, d in zip(point, direction))


def graph(tier, rng):
    rooms = {(0, 0): "start"}
    edges = []
    end = (0, 0)

    def join(src, dst, kind="room", lock=None):
        assert dst not in rooms
        rooms[dst] = kind
        edges.append((src, dst, lock))
        return dst

    def grow(src, directions=DIRECTIONS, kind="room"):
        choices = [add(src, direction) for direction in directions if add(src, direction) not in rooms]
        return join(src, rng.choice(choices), kind) if choices else None

    if tier <= 2:
        for _ in range(2 if tier == 1 else rng.randint(5, 7)):
            end = grow(end, DIRECTIONS[:2])
        for src in list(rooms)[:-1]:
            if tier == 1 or rng.random() < 0.8:
                branch = grow(src, kind="dead_end")
                if branch and tier == 2 and rng.random() < 0.5:
                    if grow(branch, kind="dead_end"):
                        rooms[branch] = "branch"
    else:
        colors = rng.sample(list(KEYS), 1 if tier == 3 else rng.randint(2, 3))
        for color in colors:
            hub = join(end, add(end, (1, 0)), "hub")
            end = join(hub, add(hub, (1, 0)), lock=color)
            direction = (0, rng.choice([-1, 1]))
            branch = join(hub, add(hub, direction), "branch")
            branch = join(branch, add(branch, direction), "branch")
            if len(colors) < 3 and rng.random() < 0.65:
                branch = grow(branch, [direction, (-1, 0), (1, 0)], "branch")
            rooms[branch] = color
            end = join(end, add(end, (1, 0)))
            if tier == 4:
                direction = (0, -direction[1])
                join(end, add(end, direction), "closet")
                end = join(end, add(end, (1, 0)))
                end = join(end, add(end, (0, direction[1])))
        for _ in range(3 if tier == 3 else 1):
            end = grow(end, DIRECTIONS[:2])
        for src in [cell for cell, kind in rooms.items() if kind == "room" and cell != end]:
            if rng.random() < 0.4:
                grow(src, kind="dead_end")

    rotation = rng.randrange(4)
    sign = rng.choice([-1, 1])

    def orient(point):
        x, y = point[0], point[1] * sign
        return [(x, y), (-y, x), (-x, -y), (y, -x)][rotation]

    return ({orient(cell): role for cell, role in rooms.items()},
            [(orient(src), orient(dst), lock) for src, dst, lock in edges], orient(end))


def build(tier: int, seed: int):
    rng = Random(seed)
    roles, edges, end = graph(tier, rng)
    sectors, rooms, doors, things, keys = [], {}, [], [], []
    specials = {}
    style = rng.randrange(len(STYLES))
    closet_angles = {dst: DIRECTIONS.index((src[0] - dst[0], src[1] - dst[1])) * 90
                     for src, dst, _ in edges if roles[dst] == "closet"}

    def sector(rect, floor, ceiling, style_id=style, tag=0):
        walls, flat, ceiling_flat = STYLES[style_id]
        sectors.append(Sector([rect], floor, ceiling, rng.choice([144, 160, 176, 192, 208]),
                              rng.choice(walls), flat, ceiling_flat, tag))
        return len(sectors) - 1

    for cell, role in roles.items():
        x, y = (v * PITCH for v in cell)
        low = 384 if role == "start" else 192
        w, h = (rng.randrange(low, 769, 32) // 2 for _ in range(2))
        if tier == 1 and role == "start":
            w, h = 384, rng.choice([320, 352, 384])
        if role == "closet":
            w = h = 128
            x, y = add((x, y), DIRECTIONS[closet_angles[cell] // 90], 256)
        rect = x - w, y - h, x + w, y + h
        floor = rng.choice([0, 8, 16, 24])
        palette = (style + rng.choice([0, 0, 1, 2])) % len(STYLES)
        room_id = sector(rect, floor, floor + rng.choice([112, 128, 144, 160, 192]), palette)
        rooms[cell] = {"sector_id": room_id, "rect": rect, "role": role}

    # Freestanding columns provide arena cover without obstructing the centerline.
    pillars = []
    if tier == 1:
        arena = sectors[0]
        left, bottom, right, top = arena.rectangles[0]
        pillars = [(-208, 128, -152, 184), (128, -192, 184, -136)]
        cuts = sorted({bottom, top, *(y for _, a, _, b in pillars for y in (a, b))})
        arena.rectangles = []
        for a, b in zip(cuts, cuts[1:]):
            spans = [(left, right)]
            for x0, y0, x1, y1 in pillars:
                if y0 <= a and b <= y1:
                    spans = [(left, x0), (x1, right)]
            arena.rectangles.extend((x0, a, x1, b) for x0, x1 in spans)

    closet_tags = {src: i + 1 for i, (src, dst, _) in enumerate(edges) if roles[dst] == "closet"}

    def connect(src, dst, lock=None, door=False, trigger=0, closet_tag=0, bend=False):
        axis = 0 if src[0] != dst[0] else 1
        other = 1 - axis
        direction = 1 if dst[axis] > src[axis] else -1
        source, target = rooms[src], rooms[dst]
        start = source["rect"][axis + (2 if direction > 0 else 0)]
        finish = target["rect"][axis + (0 if direction > 0 else 2)]
        mid = src[other] * PITCH
        half = rng.choice([48, 64, 80])
        floor = sectors[source["sector_id"]].floor

        def point(longitudinal, transverse):
            return (longitudinal, transverse) if axis == 0 else (transverse, longitudinal)

        def hall(a, b, c, d, closed=False):
            rect = (*point(min(a, b), c), *point(max(a, b), d))
            ceiling = floor if closed else floor + rng.choice([96, 112, 128])
            return sector(rect, floor, ceiling, tag=closet_tag if closed else 0)

        if door:
            door_end = start + 32 * direction
            door_id = hall(start, door_end, mid - half, mid + half, closed=True)
            sides = [
                {"position": point(edge - 40 * facing, mid),
                 "angle": ((0 if axis == 0 else 90) + (180 if facing < 0 else 0))}
                for edge, facing in [(start, direction), (door_end, -direction)]
            ]
            doors.append({"sector_id": door_id, "position": point(start + 16 * direction, mid),
                          "lock": lock, "approaches": sides, "activation": "walk" if closet_tag else "use"})
            start = door_end

        stop = finish - 64 * direction if trigger else finish
        if bend and abs(stop - start) >= 224:
            first, second = start + 80 * direction, stop - 80 * direction
            offset = rng.choice([-48, -32, 32, 48])
            hall(start, first, mid - half, mid + half)
            hall(first, second, mid - half + min(0, offset), mid + half + max(0, offset))
            start = second
            mid += offset
        before = hall(start, stop, mid - half, mid + half)
        if trigger:
            hall(stop, finish, mid - half, mid + half)
            specials[frozenset([point(stop, mid - half), point(stop, mid + half)])] = (2, trigger, before)
            return point(stop - 40 * direction, mid), ((0 if axis == 0 else 90) + (180 if direction < 0 else 0))

    triggers = {}
    for i, (src, dst, lock) in enumerate(edges):
        closet = roles[dst] == "closet"
        trigger = closet_tags.get(dst, 0)
        door = bool(i == 0 or lock or closet or (not trigger and rng.random() < (0.28 if tier < 3 else 0.18)))
        approach = connect(src, dst, lock, door, trigger, closet_tags.get(src, 0) if closet else 0,
                           bend=i != 0 and not lock and not closet and rng.random() < 0.52)
        if trigger:
            triggers[dst] = approach
        if closet:
            position, angle = triggers[src]
            doors[-1]["trigger"] = {"position": position, "angle": angle}

    x0, y0, x1, y1 = rooms[end]["rect"]
    directions = [d for d in DIRECTIONS if add(end, d) not in rooms]
    dx, dy = rng.choice(directions)
    ox, oy = (v * PITCH for v in end)
    entry = (x1 if dx > 0 else x0 if dx < 0 else ox, y1 if dy > 0 else y0 if dy < 0 else oy)
    tip = add(entry, (dx, dy), 192)
    perpendicular = (-dy, dx)
    corners = [add(point, perpendicular, side) for point in (entry, tip) for side in (-64, 64)]
    xs, ys = zip(*corners)
    floor = sectors[rooms[end]["sector_id"]].floor
    exit_sector = sector((min(xs), min(ys), max(xs), max(ys)), floor, floor + 112)
    exit_kind = rng.choice(["walk", "switch"])
    line = corners[:2] if exit_kind == "walk" else corners[2:]
    position = entry if exit_kind == "walk" else tip
    angle = {(1, 0): 0, (0, 1): 90, (-1, 0): 180, (0, -1): 270}[(dx, dy)]
    specials[frozenset(line)] = (52, 0, rooms[end]["sector_id"]) if exit_kind == "walk" else (11, 0, exit_sector)
    exit_info = {"type": exit_kind, "position": position, "line": line, "sector_id": exit_sector,
                 "approach": {"position": add(position, (dx, dy), -40), "angle": angle}}

    facing = edges[0][1]
    start_angle = DIRECTIONS.index(facing) * 90

    def thing(kind, position, category, angle=None, **extra):
        things.append({"type": kind, "position": position, "category": category,
                       "angle": rng.randrange(8) * 45 if angle is None else angle, **extra})

    player = add((0, 0), facing, -112)
    thing(1, player, "player", start_angle)
    # GEN_MONSTER_DENSITY scales how many monsters spawn (curriculum knob; 1.0 = original density).
    density = float(os.environ.get("GEN_MONSTER_DENSITY", "1"))
    if rng.random() < density:
        thing(3001 if tier > 1 else 3004, add((0, 0), facing, 100), "monster", (start_angle + 180) % 360)

    common = [3004, 3004, 9, 3001, 3001, 3002]
    for cell, room in rooms.items():
        x0, y0, x1, y1 = room["rect"]
        slots = [(x, y) for x in range(x0 + 72, x1 - 64, 64) for y in range(y0 + 72, y1 - 64, 64)
                 if cell != (0, 0) or (
                     (abs(x * facing[0] + y * facing[1]) > 128 or abs(x * facing[1] + y * facing[0]) > 64)
                     and all(not (a - 32 <= x <= c + 32 and b - 32 <= y <= d + 32) for a, b, c, d in pillars))]
        rng.shuffle(slots)
        role = roles[cell]
        if role in KEYS:
            thing(KEYS[role][0], slots.pop(), "key", 0, color=role)
            keys.append(things[-1])
        count = (rng.randint(5, 8) if tier == 1 and cell == (0, 0)
                 else rng.randint(1, 3 if tier == 4 else 2))
        if role == "closet":
            count = 3
        count = sum(rng.random() < density for _ in range(count))
        for _ in range(min(count, len(slots))):
            pool = common + ([65, 58, 3006] if tier == 4 else [])
            thing(rng.choice(pool), slots.pop(), "monster", closet_angles.get(cell), ambush=role == "closet")
        if role != "closet":
            pickups = [rng.choice([2007, 2008, 2010, 2011, 2012, 2018])]
            if cell == (0, 0) and rng.random() < (0.9 if tier == 1 else 0.65):
                pickups += [2001, 2008]
            if rng.random() < 0.22:
                pickups.append(2035)
            if tier < 4 or rng.random() < 0.42 or cell == (0, 0):
                for kind in pickups[:len(slots)]:
                    thing(kind, slots.pop(), "barrel" if kind == 2035 else "pickup")

    return sectors, specials, {
        "tier": tier, "seed": seed, "rooms": list(rooms.values()), "doors": doors, "keys": keys,
        "exit": exit_info, "things": things, "monsters": [t for t in things if t["category"] == "monster"],
        "player_start": things[0], "passability": passability(sectors),
    }


def passability(sectors):
    rects = [r for sector in sectors for r in sector.rectangles]
    x0 = min(r[0] for r in rects) // CELL * CELL
    y0 = min(r[1] for r in rects) // CELL * CELL
    width = (max(r[2] for r in rects) - x0 + CELL - 1) // CELL
    height = (max(r[3] for r in rects) - y0 + CELL - 1) // CELL
    grid = [[0] * width for _ in range(height)]
    # Sample cell centers. Door cells describe the open-door topology.
    for left, bottom, right, top in rects:
        a, b = ((x - x0 + CELL // 2 - 1) // CELL for x in (left, right))
        c, d = ((y - y0 + CELL // 2 - 1) // CELL for y in (bottom, top))
        for row in grid[c:d]:
            row[a:b] = [1] * (b - a)
    return {"cell_size": CELL, "origin": (x0, y0), "rows": grid}
