#!/bin/sh
# Morning harvest + final selection. Run at ~05:20 IST:   sh training/morning.sh
# 1) pull Kaggle outputs  2) harvest Codespaces  3) collect M4 latest + r11/r13 snapshots
# 4) export at T=0.8  5) AWS screening on seeds 5000+  6) GHA eval on seeds 6000–6009.
cd "$(dirname "$0")/.."
K=.venv/bin/kaggle; P=checkpoints/final; mkdir -p $P checkpoints/remote/kaggle
for k in v2-1-polish2 v2-3-base2 v2-4-polish2 v2-5-polish v2-6-rgbpolish v2-7-polish3 v2-8-polish4; do
  st=$($K kernels status sanskarkharya/doom-$k 2>&1 | grep -oE 'RUNNING|COMPLETE|ERROR|QUEUED'); echo "kaggle $k: $st"
  [ "$st" = COMPLETE ] && $K kernels output sanskarkharya/doom-$k -p checkpoints/remote/kaggle/$k > /dev/null 2>&1 &&
    f=$(ls checkpoints/remote/kaggle/$k/out/*_latest.pt 2>/dev/null | head -1) && [ -n "$f" ] && cp "$f" $P/kg_${k#v2-}.pt
done
for cs in doom1-697q7jjq9rjf4vrx doom2-g45jx9gjjxx72pw9j; do
  timeout 120 gh codespace cp -e -c $cs 'remote:~/out/*_latest.pt' checkpoints/remote/cs/ > /dev/null 2>&1 && echo "harvested $cs"; done
for f in checkpoints/remote/cs/remote_polish_*_latest.pt checkpoints/remote/cs/remote_rgb_*_latest.pt; do [ -f "$f" ] && cp "$f" $P/cs_$(basename $f | cut -d_ -f2).pt; done
for r in r11_polish r11r_polish r13_polish r14_bc r15_polish r16_polish; do cp checkpoints/$r/latest.pt $P/${r}_latest.pt 2>/dev/null; done
for ip in $(awk '{print $3}' remote/aws_hosts.txt 2>/dev/null); do
  timeout 120 scp -q -i ~/.ssh/doom_amd -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 "ubuntu@$ip:~/out/*_latest.pt" checkpoints/remote/aws/ 2>/dev/null; done
for f in checkpoints/remote/friend/*.pt checkpoints/remote/aws_final/*_latest.pt checkpoints/remote/aws/*_latest.pt checkpoints/remote/e2b/*.pt; do [ -f "$f" ] && cp "$f" $P/$(basename $f .pt | cut -c1-24).pt; done
# r11 snapshots: one per 250k bucket
.venv/bin/python - <<'PY'
import glob, os, shutil, re
seen = set()
for run in ["r11_polish", "r11r_polish", "r13_polish", "r15_polish", "r16_polish"]:
    seen = set()
    for f in sorted(glob.glob(f"checkpoints/{run}/step_*.pt"), key=lambda p: int(re.findall(r"\d+", p)[-1])):
        b = int(re.findall(r"\d+", f)[-1]) // 250000
        if b >= 2 and b not in seen:
            seen.add(b); shutil.copy(f, f"checkpoints/final/{run.replace("_polish", "")}_s{b*250}k.pt")
print("snapshots collected")
PY
screen_list=$(mktemp) || exit 1
trap 'rm -f "$screen_list"' 0
for f in "$P"/*.pt; do
  [ -f "$f" ] || continue
  n=f_$(basename "$f" .pt)
  if .venv/bin/python training/export.py "$f" "candidates/$n/" --temperature 0.8 > /dev/null 2>&1; then
    echo "exported $n"
    printf '%s\n' "candidates/$n" >> "$screen_list"
  else
    echo "EXPORT FAIL $n" >&2
  fi
done
[ -s "$screen_list" ] || { echo "No candidates exported" >&2; exit 1; }
printf '%s\n' candidates/r11_1m candidates/r11_1m_pistol >> "$screen_list"
if [ -n "${DRY:-}" ]; then  # dress rehearsal: 2 candidates + baseline, test-bed host only, separate results
  head -2 "$screen_list" > "$screen_list.dry"; printf '%s\n' candidates/r11_1m >> "$screen_list.dry"; mv "$screen_list.dry" "$screen_list"
  grep "$(cat /tmp/aws_testbed_ip)" remote/aws_hosts.txt > /tmp/dry_hosts.txt; export HOSTS_FILE=/tmp/dry_hosts.txt SCREEN_OUT=results/aws_screen_dry
fi
if sh training/aws_screen.sh "$screen_list"; then
LIST=r11_1m$(awk -F '\t' -v N="${TOPN:-10}" 'NR > 1 && $2 != "r11_1m" && ++n <= N {printf ",%s", $2}' "${SCREEN_OUT:-results/aws_screen}/RANKING.tsv")
else
  # FALLBACK: AWS screening failed -> send r11_1m + the latest checkpoint of each run (no snapshots), max 12, straight to GHA
  echo "AWS SCREEN FAILED -> fallback list" >&2
  LIST=r11_1m$(grep -v '_s[0-9]*k$' "$screen_list" | sed 's#candidates/##' | grep -v '^r11_1m' | head -${TOPN:-12} | awk '{printf ",%s", $0}')
fi
echo "GHA eval: $LIST"
SEED_OFFSET=6100 SEEDS_PER_JOB=${GHA_SPJ:-2} bash training/gha_eval.sh "$LIST"

