"""Generate seeded MAP01 WADs and JSON sidecars for a training tier."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .layout import build
from .udmf import pack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", required=True, type=int, choices=range(1, 5))
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    out = args.out or Path(f"maps/gen/t{args.tier}")
    out.mkdir(parents=True, exist_ok=True)
    for seed in range(args.seed, args.seed + args.count):
        sectors, specials, meta = build(args.tier, seed)
        wad = out / f"t{args.tier}-{seed}.wad"
        pack(wad, sectors, specials, meta)
        wad.with_suffix(".json").write_text(json.dumps(meta, separators=(",", ":")) + "\n")
        counts = Counter(t["category"] for t in meta["things"])
        things = ",".join(f"{kind}:{count}" for kind, count in sorted(counts.items()))
        locks = sum(door["lock"] is not None for door in meta["doors"])
        print(f"{wad.name} sectors={len(sectors)} things={len(meta['things'])} [{things}] "
              f"doors={len(meta['doors'])} locks={locks} exit={meta['exit']['type']}")


if __name__ == "__main__":
    main()
