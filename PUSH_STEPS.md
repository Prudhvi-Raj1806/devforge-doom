# Push the DevForge submission

Run from `~/Yugaantar/submit_staging` after Prudhvi approves the push and confirms that the target is public and its default branch is `main`. Authenticate Git and the `gh` CLI as a user with write access.

## Optional final candidate swap

Set `candidate` to the selected export. Copy its agent and replace the weights directory contents so every packaged weight belongs to that export.

```sh
cd ~/Yugaantar/submit_staging
git status --short
candidate="$HOME/Yugaantar/doom/candidates/<name>"
test -f "$candidate/agent.py" && test -d "$candidate/weights" &&
  cp "$candidate/agent.py" submission/agent.py &&
  rsync -a --delete "$candidate/weights/" submission/weights/
```

Stop if the copy fails. If the candidate has new dependencies, update `submission/requirements.txt` using the pinned package versions required by the submission guide. Commit the candidate locally and run both validators against the commit.

```sh
cd ~/Yugaantar/submit_staging
git add -A -- submission
git diff --cached --stat
git lfs ls-files
git commit -m "Select final DevForge candidate"
export PYTHONDONTWRITEBYTECODE=1
python="$HOME/Yugaantar/doom/.venv/bin/python"
"$python" validate.py --device cpu
DOCKER_DEFAULT_PLATFORM=linux/amd64 "$python" validate.py --docker --no-gpu --image devforge-doom
git lfs fsck
git status --short
```

The Docker command uses the locally built scorer image in CPU mode on the Mac. Build it first with `docker build --platform linux/amd64 -t devforge-doom .` if needed. Stop if either validator or the LFS check fails.

## Publish after approval

Confirm `git status --short` is empty before proceeding. Add the remote once. On a retry, confirm `git remote get-url origin` is the target, then start at the fetch.

```sh
cd ~/Yugaantar/submit_staging
git switch main
git status --short
git lfs fsck
git lfs ls-files
git remote add origin https://github.com/Prudhvi-Raj1806/devforge-doom.git
git fetch --no-tags origin refs/heads/main
git diff --name-status FETCH_HEAD HEAD
```

Review that diff, especially any `D` entries. The publish commit should have exactly the staged files. Stop if a destination-only file needs to be retained. When approved, create a commit with the validated tree and the target's current tip as its parent, upload LFS objects, then fast-forward the target branch.

```sh
publish_commit=$(git commit-tree 'HEAD^{tree}' -p FETCH_HEAD -m "Submit DevForge DOOM agent") &&
  git diff --exit-code HEAD "$publish_commit" &&
  git lfs push --all origin main &&
  git push origin "${publish_commit}:refs/heads/main"
```

If the push is rejected because the target advanced, fetch again and review the new diff before retrying. Confirm GitHub shows the expected commit and that every published weight is an LFS pointer with a binary payload. The following checks use the GitHub Git Data API and fetch the published weights back through LFS.

```sh
target=Prudhvi-Raj1806/devforge-doom
gh repo view "$target" --json visibility,defaultBranchRef
test "$(gh api "repos/$target/git/ref/heads/main" --jq .object.sha)" = "$publish_commit" &&
  git fetch --no-tags origin refs/heads/main &&
  verify_lfs=$(mktemp -d) &&
  git -c lfs.storage="$verify_lfs" lfs fetch origin "$publish_commit" &&
  git -c lfs.storage="$verify_lfs" lfs fsck "$publish_commit"
gh api "repos/$target/git/trees/$publish_commit?recursive=1" \
  --jq '.tree[] | select(.type == "blob" and (.path | startswith("submission/weights/"))) | [.sha, .path] | @tsv' |
while read -r blob weight; do
  printf '%s\n' "$weight"
  gh api "repos/$target/git/blobs/$blob" --jq .content | base64 -D
done
```

Each weight blob should begin with `version https://git-lfs.github.com/spec/v1` and show its SHA-256 and byte size. Open the weights directory on GitHub to confirm the LFS labels and submit the public repository URL to the organizers.

[Weights on GitHub](https://github.com/Prudhvi-Raj1806/devforge-doom/tree/main/submission/weights)
