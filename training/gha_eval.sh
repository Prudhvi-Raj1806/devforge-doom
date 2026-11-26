#!/bin/bash
# Usage: [SEED_OFFSET=2000] [SEEDS_PER_JOB=2] gha_eval.sh candidate1,candidate2
set -euo pipefail

repo=MaybeSomeone-arc18/doom-compute
remote="https://github.com/$repo.git"
clone='/private/tmp/claude-501/-Users-sanskarkharya-vaani/3dc69442-460c-4988-a8fd-c7dad7871801/scratchpad/doom-eval'
doom="$(cd "$(dirname "$0")/.." && pwd)"
offset=${SEED_OFFSET:-2000}
count=${SEEDS_PER_JOB:-2}
names=${1:-}
if [[ $# != 1 || ! $names =~ ^[A-Za-z0-9_.-]+(,[A-Za-z0-9_.-]+)*$ ||
      ! $offset =~ ^(0|[1-9][0-9]*)$ || ! $count =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: SEED_OFFSET=2000 SEEDS_PER_JOB=2 $0 candidate1,candidate2" >&2
    exit 2
fi
IFS=, read -r -a candidates <<< "$names"
paths=()
for candidate in "${candidates[@]}"; do
    if [[ $candidate == . || $candidate == .. || ! -f "$doom/candidates/$candidate/agent.py" ]]; then
        echo "Invalid candidate: $candidate" >&2
        exit 2
    fi
    for path in "${paths[@]+"${paths[@]}"}"; do
        if [[ $path == "candidates/$candidate" ]]; then
            echo "Duplicate candidate: $candidate" >&2
            exit 2
        fi
    done
    paths+=("candidates/$candidate")
done

cd "$clone"
lock=$(git rev-parse --git-path gha-eval.lock)
mkdir "$lock"
trap 'rmdir "$lock"' EXIT
git switch main
git pull --ff-only "$remote" main
for path in "${paths[@]}"; do
    mkdir -p "$path"
    rsync -a --delete --exclude=__pycache__/ --exclude=.DS_Store --exclude=.git/ "$doom/$path/" "$path/"
done
git add -A -- "${paths[@]}"
if ! git diff --cached --quiet -- "${paths[@]}"; then
    git commit -m "Update benchmark candidates: $names" -- "${paths[@]}"
fi
git push "$remote" HEAD:refs/heads/main
dispatch=$(gh workflow run eval.yml -R "$repo" --ref main -f "candidates=$names" \
    -f "seed_offset=$offset" -f "seeds_per_job=$count")
printf '%s\n' "$dispatch"
rmdir "$lock"
trap - EXIT
run_id=$(printf '%s\n' "$dispatch" | sed -nE 's|.*github\.com/MaybeSomeone-arc18/doom-compute/actions/runs/([0-9]+).*|\1|p')
if [[ ! $run_id =~ ^[0-9]+$ ]]; then
    echo "The workflow dispatch did not return a run URL." >&2
    exit 1
fi

watch_status=0
gh run watch "$run_id" -R "$repo" --exit-status --interval 15 || watch_status=$?
results="$doom/results/gha/$run_id"
mkdir -p "$results"
gh run download "$run_id" -R "$repo" --dir "$results"
gh run view "$run_id" -R "$repo" --json jobs,url,conclusion > "$results/run.json"
python3 - "$results" "$offset" "$count" "${candidates[@]}" <<'PY'
from datetime import datetime
import json
import math
from pathlib import Path
import random
import statistics as stats
import sys

directory = Path(sys.argv[1])
offset, count = map(int, sys.argv[2:4])
names = sys.argv[4:]
run = json.loads((directory / "run.json").read_text())
seconds = [
    (datetime.fromisoformat(job["completedAt"]) - datetime.fromisoformat(job["startedAt"])).total_seconds()
    for job in run["jobs"] if job["startedAt"] and job["completedAt"]
]
print(f"Actions time: {sum(math.ceil(n / 60) for n in seconds)} rounded job-minutes "
      f"({sum(seconds) / 60:.2f} unrounded)")
if run["conclusion"] != "success":
    raise SystemExit(f"Workflow concluded: {run['conclusion']}")

weights = {"real": 1, "t1": .5, "t2": 1, "t3": 1.5, "t4": 2}
seeds = list(range(offset, offset + 5 * count))
rng = random.Random(0)
samples = [rng.choices(range(len(seeds)), k=len(seeds)) for _ in range(10_000)]

def confidence_interval(values):
    means = sorted(stats.mean(values[i] for i in sample) for sample in samples)
    return f"[{means[249]:.1f}, {means[9749]:.1f}]"

rows = []
baseline = None
reference = {}
for name in names:
    scores = {tier: [] for tier in weights}
    exits = keys = 0
    for shard in range(5):
        expected = seeds[shard * count : (shard + 1) * count]
        for tier in weights:
            path = directory / f"{name}-shard{shard}" / f"{tier}.json"
            episodes = json.loads(path.read_text())["episodes"]
            if sorted({ep["seed"] for ep in episodes}) != expected:
                raise SystemExit(f"Unexpected seeds in {path}")
            for ep in episodes:
                if ep["crash"]:
                    raise SystemExit(f"Agent crash in {path}: {ep['map']} seed {ep['seed']} {ep['crash']}")
            maps = sorted((ep["seed"], ep["map"], ep["wad_sha256"]) for ep in episodes)
            if reference.setdefault((shard, tier), maps) != maps:
                raise SystemExit(f"Episode maps differ across candidates in {path}")
            scores[tier].extend(sum(float(ep["score"]) for ep in episodes if ep["seed"] == seed)
                                for seed in expected)
            if tier == "real":
                exits += sum(ep["exit_reached"] for ep in episodes)
                keys += sum(ep["keys_picked"] for ep in episodes)
    real = scores["real"]
    weighted = [sum(weights[tier] * scores[tier][i] for tier in weights) for i in range(len(seeds))]
    if baseline is None:
        baseline = real
    delta = [score - base for score, base in zip(real, baseline)]
    rows.append(f"| {name} | {stats.mean(real):.1f} ± {stats.pstdev(real):.1f} | "
                f"{confidence_interval(real)} | {stats.mean(delta):+.1f} {confidence_interval(delta)} | "
                f"{stats.mean(weighted):.1f} ± {stats.pstdev(weighted):.1f} | "
                f"{exits / len(seeds):.2f} | {keys / len(seeds):.2f} |")

print(f"Seeds {seeds[0]}–{seeds[-1]}. Exits and keys are real-map counts per seed.")
print(f"| Candidate | Real mean ± SD | Real 95% CI | Δ vs. {names[0]} (paired 95% CI) | Weighted mean ± SD | Exits | Keys |")
print("|---|---:|---:|---:|---:|---:|---:|")
print("\n".join(rows))
PY
exit "$watch_status"
