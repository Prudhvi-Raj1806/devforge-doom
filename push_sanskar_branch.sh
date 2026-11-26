#!/bin/bash
# Push the validated staging tree to branch "sanskar" on Prudhvi-Raj1806/devforge-doom. Never touches main.
set -e
cd "$(dirname "$0")"
URL=https://github.com/Prudhvi-Raj1806/devforge-doom.git
git remote get-url team >/dev/null 2>&1 || git remote add team $URL
git fetch --no-tags team refs/heads/main:refs/remotes/team/main
TREE=$(git write-tree)
PARENT=$(git rev-parse team/main)
COMMIT=$(git commit-tree $TREE -p $PARENT -m "Safety copy: r11_1m PPO agent (validated) + training pipeline and docs")
git lfs push team --object-id $(git lfs ls-files -l | awk '{print $1}') 2>/dev/null || git lfs push team --all
git push team $COMMIT:refs/heads/sanskar
echo "pushed $COMMIT to sanskar"
gh api repos/Prudhvi-Raj1806/devforge-doom/branches/sanskar --jq '.name + " " + .commit.sha'
gh api "repos/Prudhvi-Raj1806/devforge-doom/contents/submission/weights/policy.pt?ref=sanskar" --jq '.size' | xargs -I{} echo "policy.pt pointer size on GitHub: {} bytes (LFS pointer ~130 B = correct)"
