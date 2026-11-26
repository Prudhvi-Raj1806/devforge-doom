"""Turn shared sector edges into Doom-namespace UDMF and pack a MAP01 PWAD."""

from collections import defaultdict
from json import dumps

from doom_env.wad import Lump, write_wad

from .layout import KEYS

DOOR_TEXTURES = {"blue": "DOORBLU2", "red": "DOORRED2", "yellow": "DOORYEL2"}


def boundaries(sectors):
    # Splitting collinear edges at every endpoint keeps doorways and bends watertight.
    axes = defaultdict(list)
    for i, sector in enumerate(sectors):
        for x0, y0, x1, y1 in sector.rectangles:
            axes[0, y0].append((x0, x1, False, i))
            axes[0, y1].append((x0, x1, True, i))
            axes[1, x0].append((y0, y1, True, i))
            axes[1, x1].append((y0, y1, False, i))
    for (axis, fixed), spans in axes.items():
        cuts = sorted({value for lo, hi, _, _ in spans for value in (lo, hi)})
        for a, b in zip(cuts, cuts[1:]):
            owners = [(forward, i) for lo, hi, forward, i in spans if lo <= a and b <= hi]
            if not owners or len(owners) == 2 and owners[0][1] == owners[1][1]:
                continue
            assert len(owners) == 1 or len(owners) == 2 and owners[0][0] != owners[1][0]
            segment = ((a, fixed), (b, fixed)) if axis == 0 else ((fixed, a), (fixed, b))
            yield segment, owners


def textmap(sectors, specials, metadata):
    text = ['namespace = "doom";']
    vertices = {}
    side_count = 0
    doors = {door["sector_id"]: door for door in metadata["doors"]}
    unused = set(specials)

    def block(kind, **fields):
        text.append(kind + " { " + " ".join(f"{key} = {dumps(value)};" for key, value in fields.items()) + " }")

    def vertex(point):
        if point not in vertices:
            vertices[point] = len(vertices)
            block("vertex", x=float(point[0]), y=float(point[1]))
        return vertices[point]

    def side(sec_id, middle="-", upper=None):
        nonlocal side_count
        texture = sectors[sec_id].wall
        index = side_count
        side_count += 1
        block("sidedef", sector=sec_id, texturemiddle=middle, texturetop=upper or texture, texturebottom=texture)
        return index

    for s in sectors:
        block("sector", heightfloor=s.floor, heightceiling=s.ceiling, lightlevel=s.light,
              texturefloor=s.flat, textureceiling=s.ceiling_flat, id=s.tag)

    for segment, owners in boundaries(sectors):
        edge = frozenset(segment)
        special, tag, preferred = specials.get(edge, (0, 0, None))
        if special:
            unused.remove(edge)
        owners.sort(key=lambda item: (item[1] != preferred, item[1] in doors))
        forward, front = owners[0]
        a, b = segment if forward else segment[::-1]
        fields = {"v1": vertex(a), "v2": vertex(b)}
        if len(owners) == 1:
            fields.update(sidefront=side(front, "SW1EXIT" if special == 11 else sectors[front].wall),
                          blocking=True)
        else:
            _, back = owners[1]
            upper = None
            if back in doors:
                door = doors[back]
                if door["activation"] == "use":
                    lock = door["lock"]
                    special = KEYS[lock][1] if lock else 1
                    upper = DOOR_TEXTURES.get(lock, "BIGDOOR2")
            fields.update(sidefront=side(front, upper=upper), sideback=side(back), twosided=True)
        if special:
            fields.update(special=special, id=tag, arg0=tag)  # Wrapper reads id, engine uses arg0.
        block("linedef", **fields)
    assert not unused, "A scripted linedef did not match a sector edge"

    for thing in metadata["things"]:
        x, y = thing["position"]
        block("thing", x=float(x), y=float(y), angle=thing["angle"], type=thing["type"],
              skill1=True, skill2=True, skill3=True, skill4=True, skill5=True,
              single=True, ambush=thing.get("ambush", False))
    return ("\n".join(text) + "\n").encode("ascii")


def pack(path, sectors, specials, metadata):
    write_wad(path, [Lump("MAP01", b""), Lump("TEXTMAP", textmap(sectors, specials, metadata)), Lump("ENDMAP", b"")])
