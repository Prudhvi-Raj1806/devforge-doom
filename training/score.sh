#!/bin/sh
# Export (optionally an ensemble) and score: real bench 3 seeds + gen d35 2 seeds. One summary line.
#   sh training/score.sh NAME CKPT [--temperature 0.8 --ensemble a.pt,b.pt]
cd "$(dirname "$0")/.."
NAME=$1; CKPT=$2; shift 2; PY=.venv/bin/python; W=${W:-3}
$PY training/export.py "$CKPT" "candidates/$NAME/" "$@" > /dev/null || exit 1
nice -n 5 $PY training/benchmark.py --agent "candidates/$NAME" --seeds 3 --workers $W --out "results/S_$NAME.json" > /dev/null
for t in t1 t2 t3 t4; do nice -n 5 $PY training/benchmark.py --agent "candidates/$NAME" --maps "gen:training/gen/bench_d35/$t" --seeds 2 --workers $W --out "results/S_${NAME}_gen_$t.json" > /dev/null; done
$PY - "$NAME" <<'PY'
import json, sys, statistics as st
n = sys.argv[1]; e = json.load(open(f"results/S_{n}.json"))["episodes"]
seeds = sorted({x["seed"] for x in e}); per = [sum(float(x["score"]) for x in e if x["seed"] == s) for s in seeds]
f = lambda k: sum(float(x.get(k, 0)) for x in e) / len(seeds)
g = [x for t in range(1, 5) for x in json.load(open(f"results/S_{n}_gen_t{t}.json"))["episodes"]]
print(f"{n:14s} real {st.mean(per):6.1f} ±{st.pstdev(per):5.1f} exits {f('exit_reached'):.2f} sectors {f('sectors_visited'):5.1f} deaths {f('died'):4.1f} | "
      f"gen {sum(float(x['score']) for x in g)/2:6.1f} exits {sum(int(x['exit_reached']) for x in g)/2:.1f} keys {sum(int(x['keys_picked']) for x in g)/2:.1f}")
PY
