#!/bin/sh
# 6-seed generated-map comparison for a list of candidate dirs; prints one line per candidate.
cd "$(dirname "$0")/.."
for a in "$@"; do for t in t1 t2 t3 t4; do
  [ -f results/G6_${a}_$t.json ] || nice -n 5 .venv/bin/python training/benchmark.py --agent candidates/$a --maps gen:training/gen/bench_d35/$t --seeds 6 --workers 3 --out results/G6_${a}_$t.json >/dev/null
done; done
.venv/bin/python - "$@" <<'PY'
import json, sys, statistics as st
for a in sys.argv[1:]:
    g=[x for t in range(1,5) for x in json.load(open(f"results/G6_{a}_t{t}.json"))["episodes"]]
    seeds=sorted({x["seed"] for x in g}); per=[sum(float(x["score"]) for x in g if x["seed"]==s) for s in seeds]
    n=len(seeds)
    print(f"{a:12s} gen/seed {st.mean(per):6.1f} ±{st.pstdev(per):5.1f} (n={n}) exits {sum(int(x['exit_reached']) for x in g)/n:.2f} keys {sum(int(x['keys_picked']) for x in g)/n:.2f} deaths {sum(int(x['died']) for x in g)/n:.2f}")
PY
