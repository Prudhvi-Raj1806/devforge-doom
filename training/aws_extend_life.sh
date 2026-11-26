#!/bin/sh
# Run before 23:50 UTC. HOSTS_FILE can restrict the rollout to selected hosts.
root=$(cd "$(dirname "$0")/.." && pwd) || exit 1
hosts_file=${HOSTS_FILE:-"$root/remote/aws_hosts.txt"}
hosts=$(awk 'NF && $1 !~ /^#/ {
  if (NF != 3 || $3 !~ /^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$/) exit 2
  if (!seen[$3]++) print $3
}' "$hosts_file") || exit 1
if [ -z "$hosts" ]; then
  echo "No AWS hosts in $hosts_file" >&2
  exit 1
fi

pids=
for ip in $hosts; do
  (
    if output=$(ssh -i ~/.ssh/doom_amd -o BatchMode=yes -o StrictHostKeyChecking=accept-new \
      -o ConnectTimeout=8 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 "ubuntu@$ip" \
      'sudo -n shutdown -c; sudo -n env TZ=UTC shutdown -h 01:15' 2>&1); then
      printf '%s: scheduled shutdown for 01:15 UTC\n%s\n' "$ip" "$output"
    else
      printf '%s: shutdown extension failed\n%s\n' "$ip" "$output" >&2
      exit 1
    fi
  ) &
  pids="$pids $!"
done
status=0
for pid in $pids; do wait "$pid" || status=1; done
exit "$status"
