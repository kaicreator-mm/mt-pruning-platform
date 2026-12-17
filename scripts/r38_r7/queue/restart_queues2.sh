#!/usr/bin/env bash
# Start the three R38-R7 queues in dependency order after the isolated-interpreter and
# argument-forwarding fix (commit 972fe22e): the A03 baselines, then B02, then L01.
# The first B02 profile batch (v1) failed in argument parsing before any GPU work, so the
# profile runs as v2 and the later B02 phases read it. Run on V100 with the GPU free.
set -u
R=/home/cc/.cache/mt-pruning
O=/home/cc/mt-ops
COMMIT=$(cat "$O/r7-fix-commit.txt")
A03=$R/r38-r7-source-a03-v8
B02=$R/r38-r7-source-b02-v7
for u in a03-baseline-queue3 b02-queue3 l01-queue3; do
  if systemctl --user is-active --quiet "$u.service"; then echo "$u is active; stop first" >&2; exit 2; fi
done
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
if [ "$apps" -gt 0 ]; then echo "the GPU is in use ($apps compute apps); not starting" >&2; exit 3; fi
[ -f "$A03/scripts/r38_r7/a03/baseline_worker.py" ] && [ -f "$B02/scripts/r38_r7/l01/l01_worker.py" ] || { echo "source missing" >&2; exit 4; }
start() { # name src log script args...
  local name="$1" src="$2" log="$3" script="$4"; shift 4
  systemd-run --user --unit "$name" --collect -p "WorkingDirectory=$src" \
    -p "StandardOutput=append:$log" -p "StandardError=append:$log" \
    /bin/bash "$script" "$src" "$COMMIT" "$@" || return $?
  sleep 4
  systemctl --user is-active "$name.service"
}
# each queue proves its own preflight inside a transient unit before it is started for real
for q in "l01 $B02 $O/r7_l01_queue.sh 1" "b02 $B02 $O/r7_b02_queue.sh 1 1" "a03 $A03 $O/r7_a03_baseline_queue.sh 1 1"; do
  set -- $q
  log=$O/.preflight-$1-r7.log
  rm -f "$log"
  systemd-run --user --unit "preflight-$1-r7" --collect --wait -p "WorkingDirectory=$2" \
    -p "StandardOutput=append:$log" -p "StandardError=append:$log" \
    -E PREFLIGHT_ONLY=1 /bin/bash "$3" "$2" "$COMMIT" "${@:4}" >/dev/null 2>&1
  echo "preflight $1: rc $? :: $(grep -v '^$' "$log" | tail -n 2 | tr '\n' ' ' | cut -c1-240)"
  grep -q "preflight only" "$log" || { echo "preflight of $1 failed; nothing started" >&2; exit 5; }
  rm -f "$log"
done
start a03-baseline-queue3 "$A03" "$O/r7-a03-baseline-queue3.log" "$O/r7_a03_baseline_queue.sh" 1 1 || exit $?
start b02-queue3 "$B02" "$O/r7-b02-queue3.log" "$O/r7_b02_queue.sh" 1 a03-baseline-queue3.service 2 || exit $?
start l01-queue3 "$B02" "$O/r7-l01-queue3.log" "$O/r7_l01_queue.sh" 1 b02-queue3.service || exit $?
sleep 75
systemctl --user list-units --no-pager --all 2>/dev/null | grep -E "queue[0-9]" | cut -c1-110
for l in r7-a03-baseline-queue3 r7-b02-queue3 r7-l01-queue3; do echo "-- $l"; tail -n 3 "$O/$l.log" | cut -c1-220; done
date -u +%FT%TZ
