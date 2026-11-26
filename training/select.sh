#!/bin/sh
# Final-selection scorer on FRESH seeds (default offset 1000): real bench 3 seeds + gen d35 3 seeds.
# Weighted metric mirrors "harder tiers weigh more": real x1.0, gen t1 x0.5, t2 x1.0, t3 x1.5, t4 x2.0.
#   sh training/select.sh NAME CKPT [export flags...]     (results/SEL_NAME*.json, line appended to results/selection.tsv)
cd "$(dirname "$0")/.."
NAME=$1; CKPT=$2; shift 2; PY=.venv/bin/python; W=${W:-3}; OFF=${OFF:-1000}
$PY training/export.py "$CKPT" "candidates/$NAME/" --temperature ${TEMP:-0.8} "$@" > /dev/null || exit 1
nice -n 5 $PY training/benchmark.py --agent candidates/$NAME --seeds 3 --seed-offset $OFF --workers $W --out results/SEL_$NAME.json > /dev/null
for t in t1 t2 t3 t4; do nice -n 5 $PY training/benchmark.py --agent candidates/$NAME --maps gen:training/gen/bench_d35/$t --seeds 3 --seed-offset $OFF --workers $W --out results/SEL_${NAME}_$t.json > /dev/null; done
$PY - "$NAME" <<'PY' | tee -a results/selection.tsv
import json, sys, statistics as st
n = sys.argv[1]; load = lambda p: json.load(open(p))["episodes"]
real = load(f"results/SEL_{n}.json"); seeds = sorted({x["seed"] for x in real})
per_seed = lambda eps: [sum(float(x["score"]) for x in eps if x["seed"] == s) for s in seeds]
r = per_seed(real); g = {t: per_seed(load(f"results/SEL_{n}_t{t}.json")) for t in range(1, 5)}
w = {1: .5, 2: 1., 3: 1.5, 4: 2.}
tot = [r[i] + sum(w[t] * g[t][i] for t in g) for i in range(len(seeds))]
ex = sum(int(x["exit_reached"]) for x in real) / len(seeds)
print(f"{n}\tweighted {st.mean(tot):7.1f} ±{st.pstdev(tot):5.1f}\treal {st.mean(r):6.1f}\tgen t1-4 " +
      "/".join(f"{st.mean(g[t]):.0f}" for t in g) + f"\treal_exits {ex:.2f}")
PY
