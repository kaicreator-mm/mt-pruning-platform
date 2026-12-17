#!/usr/bin/env bash
# Restart the three waiting R38-R7 queues in dependency order with the same unit names.
# None of them held a lease when they were stopped. Run on V100.
set -u
R=/home/cc/.cache/mt-pruning
O=/home/cc/mt-ops
A03=$R/r38-r7-source-a03-v7; A03C=0127f61b91643dc492b8172bc2da3905dbe85d62
B02=$R/r38-r7-source-b02-v6; B02C=3448e4dee1b6ca6c78c58d63a4f9db8509dd128b
for u in a03-baseline-queue2 b02-queue2 l01-queue2; do
  if systemctl --user is-active --quiet "$u.service"; then echo "$u is active; stop first" >&2; exit 2; fi
done
for i in 1 2 3; do
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
  echo "gpu apps $apps"
  break
done
start() { # name src log script commit args...
  local name="$1" src="$2" log="$3" script="$4" commit="$5"; shift 5
  systemd-run --user --unit "$name" --collect -p "WorkingDirectory=$src" \
    -p "StandardOutput=append:$log" -p "StandardError=append:$log" \
    /bin/bash "$script" "$src" "$commit" "$@" || return $?
  sleep 3
  systemctl --user is-active "$name.service"
}
start a03-baseline-queue2 "$A03" "$O/r7-a03-baseline-queue.log" "$O/r7_a03_baseline_queue.sh" "$A03C" 1 1 n01n02-fullprefix-queue3.service || exit $?
start b02-queue2 "$B02" "$O/r7-b02-queue.log" "$O/r7_b02_queue.sh" "$B02C" 1 a03-baseline-queue2.service || exit $?
start l01-queue2 "$B02" "$O/r7-l01-queue.log" "$O/r7_l01_queue.sh" "$B02C" 1 b02-queue2.service || exit $?
sleep 20
systemctl --user list-units --no-pager --all 2>/dev/null | grep -E "queue[0-9]" | cut -c1-120
for l in r7-a03-baseline-queue r7-b02-queue r7-l01-queue; do echo "-- $l"; tail -n 4 "$O/$l.log" | cut -c1-220; done
date -u +%FT%TZ
