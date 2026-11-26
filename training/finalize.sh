#!/bin/bash
# One-command finish: candidate + docs + code -> submit_staging -> validate (+docker) -> push branch `sanskar` -> clean-clone check.
#   bash training/finalize.sh [candidates/<name>] [--docker]      (default candidate: candidates/r11_1m)
# Never touches `main` of the team repo.
set -euo pipefail
DOOM="$(cd "$(dirname "$0")/.." && pwd)"; STAGE="$HOME/Yugaantar/submit_staging"
CAND="${1:-candidates/r11_1m}"; DOCKER="${2:-}"
PY="$DOOM/.venv/bin/python"; REPO=https://github.com/Prudhvi-Raj1806/devforge-doom.git
[ -f "$DOOM/$CAND/agent.py" ] && ls "$DOOM/$CAND"/weights/*.pt >/dev/null || { echo "bad candidate $CAND"; exit 1; }

echo "== 1. submission <- $CAND"
rm -rf "$STAGE/submission/weights" && mkdir -p "$STAGE/submission/weights"
cp "$DOOM/$CAND/agent.py" "$STAGE/submission/agent.py"
cp "$DOOM/$CAND"/weights/*.pt "$STAGE/submission/weights/"
cp "$DOOM/submission/requirements.txt" "$STAGE/submission/requirements.txt"

echo "== 2. docs + code"
rsync -a "$DOOM/README.md" "$DOOM/STATUS.md" "$STAGE/"
rsync -a --delete --exclude '._*' --exclude '.DS_Store' "$DOOM/docs/" "$STAGE/docs/"
rsync -a --delete --exclude '__pycache__' --exclude '._*' --exclude 'gen/maps' --exclude 'gen/shots' "$DOOM/training/" "$STAGE/training/"
rsync -a --exclude '*.pt' --exclude 'aws_hosts.txt' --exclude '*key*' --exclude 'wheels' --exclude '__pycache__' --exclude '._*' "$DOOM/remote/" "$STAGE/remote/"
mkdir -p "$STAGE/results" && cp "$DOOM/results/F_inference.md" "$STAGE/results/" 2>/dev/null || true
# public copy: drop the morning-refresh markers (the values next to them are current)
grep -rl "{{FINAL}}" "$STAGE/README.md" "$STAGE/docs" 2>/dev/null | while read -r f; do sed -i '' 's/{{FINAL}} *//g' "$f"; done
cmp -s "$DOOM/validate.py" "$STAGE/validate.py" && diff -rq "$DOOM/env" "$STAGE/env" -x __pycache__ -x '*.egg-info' >/dev/null || { echo "env/validate drifted from template copy"; exit 1; }

echo "== 3. validate"
cd "$STAGE"
"$PY" validate.py --device cpu 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | tee /tmp/finalize_validate.txt | grep -E "✓|✗|PASSED|FAILED"
grep -q "^PASSED" /tmp/finalize_validate.txt || { echo "VALIDATION FAILED — not pushing"; exit 1; }
if [ "$DOCKER" = "--docker" ]; then
  docker info >/dev/null 2>&1 || { open -a Docker; for i in $(seq 1 40); do docker info >/dev/null 2>&1 && break; sleep 5; done; }
  "$PY" validate.py --docker --no-gpu --image devforge-doom 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | tee /tmp/finalize_docker.txt | grep -E "✓|✗|PASSED|FAILED"
  grep -q "^PASSED" /tmp/finalize_docker.txt || { echo "DOCKER VALIDATION FAILED — not pushing"; exit 1; }
fi

echo "== 4. commit + push to sanskar (fast-forward on the current sanskar tip)"
git add -A && git commit -qm "Final submission: $(basename "$CAND") + docs refresh" || echo "(nothing new to commit locally)"
git remote get-url team >/dev/null 2>&1 || git remote add team "$REPO"
git fetch -q --no-tags team refs/heads/main:refs/remotes/team/main
PARENT=$(git ls-remote team refs/heads/sanskar | awk '{print $1}')
if [ -n "$PARENT" ]; then git fetch -q --no-tags team refs/heads/sanskar:refs/remotes/team/sanskar; else PARENT=$(git rev-parse team/main); fi
COMMIT=$(git commit-tree "$(git write-tree)" -p "$PARENT" -m "Final submission: $(basename "$CAND") (validated) + docs refresh")
git lfs push team --all >/dev/null
git push team "$COMMIT:refs/heads/sanskar"
echo "pushed $COMMIT"

echo "== 5. clean-clone check from GitHub"
T=$(mktemp -d); git clone -q --depth 1 -b sanskar "$REPO" "$T/c" && cd "$T/c" && git lfs pull -q
[ "$(git rev-parse HEAD)" = "$COMMIT" ] || { echo "remote head mismatch"; exit 1; }
"$PY" validate.py --device cpu 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E "Episode|latency|PASSED|FAILED"
cmp -s submission/weights/policy.pt "$DOOM/$CAND/weights/policy.pt" && echo "remote weights == $CAND ✓"
git log --oneline -1; cd /; rm -rf "$T"
echo FINALIZE_DONE
