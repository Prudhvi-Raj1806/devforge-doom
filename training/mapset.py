"""Fixed benchmark maps and the disjoint Freedoom training set."""

from pathlib import Path

import vizdoom
from doom_env import make_env
from doom_env.wad import list_maps, map_lumps, read_wad

ROOT = Path(__file__).resolve().parents[1]
VIZDOOM = Path(vizdoom.__file__).resolve().parent
IWAD = VIZDOOM / "freedoom2.wad"
BENCH_NUMBERS = {1, 2, 3, 4, 5, 7, 10, 15}
SCENARIOS = ("my_way_home", "defend_the_center", "deadly_corridor", "health_gathering")
BENCH_MAPS = [("two_rooms", ROOT / "maps/two_rooms.wad", "MAP01", 2100)]
TRAIN_REAL_MAPS = []

_lumps = read_wad(IWAD)
for number in range(1, 33):
    lump = f"MAP{number:02d}"
    name = f"freedoom2/{lump}"
    sectors = len(map_lumps(_lumps, lump)["SECTORS"]) // 26  # Doom-format sector record size
    if sectors > 2048:
        print(f"Skipping {name}: {sectors} sectors exceeds the ViZDoom limit of 2048")
        continue
    (BENCH_MAPS if number in BENCH_NUMBERS else TRAIN_REAL_MAPS).append((name, IWAD, lump, 4200))
del _lumps

for name in SCENARIOS:
    wad = VIZDOOM / "scenarios" / f"{name}.wad"
    lump, = list_maps(read_wad(wad))
    BENCH_MAPS.append((name, wad, lump, 2100))


if __name__ == "__main__":
    for name, wad, lump, ticks in BENCH_MAPS + TRAIN_REAL_MAPS:
        with make_env(wad, lump, episode_ticks=ticks, render_buffers=False) as env:
            env.reset(seed=0)
            sectors = len(env.privileged_state()["sector_ceiling"])
            assert sectors == env.mapinfo.num_sectors <= 2048, name
            print(f"{name:22} {lump:5} {sectors:4} sectors")
