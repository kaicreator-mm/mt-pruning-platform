#!/usr/bin/env bash
# Cross-project V100 shared lease: audio-kg <-> mt-pruning-platform.
#
# One GPU host (CC-LAN200, Tesla V100) serves two projects whose own locks
# (audio-kg manual-full.lock, mt-pruning pipeline.lock/batch.lock) do not know
# about each other. This wrapper is the single mutual-exclusion point:
#   * an exclusive flock on the neutral shared lease.lock (never deleted);
#   * the pre-existing mt-pruning lock files are held for the whole lease too,
#     so dispatchers that only know those files are excluded, not bypassed;
#   * a persistent lease.json names the current holder/batch/deadline;
#   * history.ndjson is the append-only acquire/release ledger with receipts.
# The command runs in a transient user unit (KillMode=control-group) so the
# whole process tree is terminated at the deadline and verified gone before
# the lease is released. Rotation unit = one complete bounded batch.
#
# audio-kg commands take their own project lock (residency_probe.py and
# unified.py flock manual-full.lock themselves; a second holder would block
# them). Harnesses that do not must pass --hold-akg-lock so the lease holds it.
#
# Usage:
#   v100_lease.sh status
#   v100_lease.sh history
#   v100_lease.sh run --holder ID --project NAME --batch ID --kind cpu|gpu \
#        --max-minutes N [--unit NAME] [--mem-max BYTES] [--tasks-max N] \
#        [--allow-cpu-busy] [--hold-akg-lock] -- command [args...]
# Exit: command's status, or 75 (lease busy/quiescence failed), 64 (usage).
set -uo pipefail
LEASE_DIR=${V100_LEASE_DIR:-/home/cc/.cache/v100-shared-lease}
LOCK=$LEASE_DIR/lease.lock; STATE=$LEASE_DIR/lease.json; HISTORY=$LEASE_DIR/history.ndjson
MT_DIR=/home/cc/.cache/mt-pruning/r23-admissions
MT_LOCKS=("$MT_DIR/pipeline.lock" "$MT_DIR/batch.lock")
AKG_LOCK=/home/cc/audio-kg-full-two-r10/manual-full.lock
LOAD_MAX=${V100_LEASE_LOAD_MAX:-6.0}      # 1-min loadavg on a 16-core host
MIN_FREE_BYTES=$((12*1024*1024*1024))
HELD=()
# T01-only successor: one bounded acquisition deadline, separate immutable attempt identity.
WAIT_MS=30000
BASE=/home/cc/.cache/mt-pruning/r38-r2-t01-readiness-candidate-v1
ATTEMPTS=$BASE/attempts
READINESS=$BASE/readiness
PROBE=/home/cc/.cache/mt-pruning/r38-r2-t01-readiness-successor-v1/readiness_probe.py
mono_ms(){ /usr/bin/python3 -c 'import time;print(time.monotonic_ns()//1000000)'; }
attempt_event(){
  # Separate per-attempt log; never alter the original acquire/release history schema.
  printf '{"time":"%s","event":"%s","unit":"%s","holder":"%s","reason":%s}\n' "$(utc)" "$1" "$UNIT" "$holder" "$(json_str "$2")" >>"$ATTEMPT/events.ndjson" || return 1
  sync -f "$ATTEMPT/events.ndjson"
}
usage(){ echo "usage: v100_lease.sh status|history|run --holder ID --project P --batch B --kind cpu|gpu --max-minutes N [--unit U] [--mem-max B] [--tasks-max N] [--allow-cpu-busy] [--hold-akg-lock] -- cmd" >&2; exit 64; }
utc(){ date -u +%Y-%m-%dT%H:%M:%SZ; }
now_ms(){ date +%s%3N; }
num(){ if printf '%s' "$1" | grep -Eq '^[0-9]+([.][0-9]+)?$'; then printf '%s' "$1"; else printf 'null'; fi; }
json_str(){ printf '"%s"' "$(printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g')"; }
gpu_state(){
  local used util apps
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | grep -c .)
  GPU_USED=$(num "${used:-}"); GPU_UTIL=$(num "${util:-}"); GPU_APPS=$(num "${apps:-0}")
}
mt_active(){
  # Bounded mt-pruning waves run as transient units named rNN-... (system or user scope).
  MT_UNITS=$( { systemctl list-units --state=activating,active --no-legend --plain 2>/dev/null; systemctl --user list-units --state=activating,active --no-legend --plain 2>/dev/null; } | awk '{print $1}' | grep -E '^r[0-9]+-' | sort -u | paste -sd, - )
  MT_PROCS=$(ps -eo args 2>/dev/null | grep -Ec '^/home/cc/.cache/mt-pruning/|^/home/cc/miniconda3/envs/mt-pruning/bin/python .*(/home/cc/.cache/mt-pruning/|/opt/mt-pruning/|r[0-9]+-)' || true)
  MT_PROCS=${MT_PROCS:-0}
}
lock_free(){ flock -n "$1" true 2>/dev/null; }
locks_free(){
  local f out=() ok=1
  for f in "$LOCK" "${MT_LOCKS[@]}" "$AKG_LOCK"; do
    if [[ ! -e $f ]]; then out+=("MISSING $f"); ok=0; elif lock_free "$f"; then out+=("FREE $f"); else out+=("HELD $f"); ok=0; fi
  done
  LOCKS_FREE=$ok; LOCKS_DESC="${out[*]}"
}
snapshot(){
  gpu_state; mt_active; locks_free
  LOAD=$(num "$(cut -d' ' -f1 /proc/loadavg)")
  FREE=$(num "$(df -B1 --output=avail "$LEASE_DIR" 2>/dev/null | awk 'NR==2{print $1}')")
}
status_json(){
  local holder=null; [[ -s $STATE ]] && holder=$(cat "$STATE")
  printf '{"time":"%s","lease":%s,"locks_all_free":%s,"locks":%s,"gpu_used_mib":%s,"gpu_util_pct":%s,"gpu_compute_apps":%s,"mt_active_units":%s,"mt_procs":%s,"load1":%s,"free_bytes":%s}\n' \
    "$(utc)" "$holder" "$LOCKS_FREE" "$(json_str "$LOCKS_DESC")" "$GPU_USED" "$GPU_UTIL" "$GPU_APPS" "$(json_str "${MT_UNITS:-}")" "$MT_PROCS" "$LOAD" "$FREE"
}
close_fds(){ local fd; for fd in "${HELD[@]:-}"; do [[ -n $fd ]] && eval "exec $fd>&-"; done; HELD=(); }
acquire(){
  # Single overall monotonic deadline, original lock order, no reacquisition.
  local f fd remaining wait deadline now lock_rc want=("$LOCK" "${MT_LOCKS[@]}")
  (( HOLD_AKG )) && want+=("$AKG_LOCK")
  now=$(mono_ms) || return 1
  deadline=$((now+WAIT_MS))
  for f in "${want[@]}"; do
    [[ -e $f ]] || { close_fds; return 1; }
    eval "exec {fd}>>\"$f\"" || { close_fds; return 1; }
    now=$(mono_ms) || { eval "exec $fd>&-"; close_fds; return 1; }
    remaining=$((deadline-now))
    if (( remaining<=0 )); then eval "exec $fd>&-"; close_fds; return 76; fi
    wait=$(printf '%d.%03d' "$((remaining/1000))" "$((remaining%1000))")
    flock -E 76 -w "$wait" "$fd"; lock_rc=$?
    if (( lock_rc != 0 )); then eval "exec $fd>&-"; close_fds; return "$lock_rc"; fi
    HELD+=("$fd")
  done
  # Unexpected residual state is evidence, not safe to remove in this maintenance scope.
  if [[ -e $STATE ]]; then close_fds; return 1; fi
  return 0
}
run(){
  local holder='' project='' batch='' kind='' max_min='' unit='' mem='' tasks='' allow_cpu_busy=0
  HOLD_AKG=0
  while [[ $# -gt 0 ]]; do
    case $1 in
      --holder) holder=$2; shift 2;; --project) project=$2; shift 2;;
      --batch) batch=$2; shift 2;; --kind) kind=$2; shift 2;;
      --max-minutes) max_min=$2; shift 2;; --unit) unit=$2; shift 2;;
      --mem-max) mem=$2; shift 2;; --tasks-max) tasks=$2; shift 2;;
      --allow-cpu-busy) allow_cpu_busy=1; shift;; --hold-akg-lock) HOLD_AKG=1; shift;;
      --) shift; break;;
      *) usage;;
    esac
  done
  [[ -n $holder && -n $project && -n $batch && $kind =~ ^(cpu|gpu)$ && $max_min =~ ^[1-9][0-9]*$ && $# -gt 0 ]] || usage
  (( max_min <= 180 )) || { echo "lease bound: max 180 minutes per batch" >&2; exit 64; }
  [[ $LEASE_DIR == /home/cc/.cache/v100-shared-lease && -f $LOCK && -f $HISTORY ]] || exit 75
  # Readiness wait and lock acquisition precede formal attempt reservation.
  [[ $unit =~ ^lease-r38-r2-t01-repair-g3-(19-s3|(2[0-9]|3[0-8])-s2)$ && $holder == "${unit#lease-}" && $batch == "$holder" && $project == mt-pruning-platform && $kind == gpu && $max_min == 15 && $HOLD_AKG == 1 && $allow_cpu_busy == 0 ]] || exit 64
  UNIT=$unit
  ATTEMPT=$ATTEMPTS/$UNIT
  [[ -d $ATTEMPTS && -d $READINESS && ! -e $ATTEMPT ]] || exit 75
  # Separate audit session, never an attempt identity. No shared locks held during polling.
  READY_LOG=$(mktemp "$READINESS/observe-$UNIT.XXXXXXXX.ndjson") || exit 75
  chmod 600 "$READY_LOG" || exit 75
  trap 'close_fds' EXIT
  /usr/bin/python3 -B "$PROBE" wait >>"$READY_LOG"
  ready_rc=$?
  sync -f "$READY_LOG" || exit 75
  if (( ready_rc == 76 )); then echo "PARK_READINESS $READY_LOG"; exit 76; fi
  (( ready_rc == 0 )) || exit 75
  acquire; lock_rc=$?
  if (( lock_rc != 0 )); then
    printf '{"event":"LOCK_ACQUISITION_STOP","rc":%s}\n' "$lock_rc" >>"$READY_LOG"
    sync -f "$READY_LOG" || exit 75
    if (( lock_rc == 76 )); then echo "PARK_READINESS $READY_LOG"; exit 76; fi
    exit 75
  fi
  # Read the same predicates again under all four locks, before reserving.
  snapshot_json=$(/usr/bin/python3 -B "$PROBE" once)
  ready_rc=$?
  printf '%s\n' "$snapshot_json" >>"$READY_LOG" || exit 75
  sync -f "$READY_LOG" || exit 75
  if (( ready_rc == 76 )); then echo "PARK_READINESS $READY_LOG"; exit 76; fi
  (( ready_rc == 0 )) || exit 75
  # Decode checked observation for the inherited shared lease receipt.
  fields=$(printf '%s' "$snapshot_json" | /usr/bin/python3 -c 'import json,sys;x=json.load(sys.stdin);assert x["ready"] is True;print(x["gpu_used_mib"],x["gpu_apps"],x["mt_procs"],x["load1"],x["free_bytes"])') || exit 75
  read -r GPU_USED GPU_APPS MT_PROCS LOAD FREE <<<"$fields"
  MT_UNITS=''
  mkdir -m700 "$ATTEMPT" || exit 75
  sync -f "$ATTEMPTS" || exit 75
  cp -- "$READY_LOG" "$ATTEMPT/readiness.ndjson" || exit 75
  sync -f "$ATTEMPT/readiness.ndjson" || exit 75
  attempt_event PRELEASE_BEGIN readiness_and_locks_pass || exit 75
  attempt_event LOCKS_ACQUIRED all_four_postlock_pass || exit 75
  local acquired; acquired=$(now_ms)
  local props=(-p KillMode=control-group -p Restart=no -p NoNewPrivileges=yes -p RuntimeMaxSec=$((max_min*60)) -p MemorySwapMax=0)
  [[ -n $mem ]] && props+=(-p "MemoryMax=$mem")
  [[ -n $tasks ]] && props+=(-p "TasksMax=$tasks")
  printf '{"format":"v100-shared-lease/1","holder":"%s","project":"%s","batch":"%s","kind":"%s","unit":"%s","acquired_utc":"%s","max_minutes":%s,"deadline_utc":"%s","precheck":{"gpu_used_mib":%s,"gpu_apps":%s,"mt_units":%s,"mt_procs":%s,"load1":%s,"free_bytes":%s},"locks_held":["shared","mt-pipeline","mt-batch"%s]}\n' \
    "$holder" "$project" "$batch" "$kind" "$UNIT" "$(utc)" "$max_min" "$(date -u -d "+$max_min minutes" +%Y-%m-%dT%H:%M:%SZ)" "$GPU_USED" "$GPU_APPS" "$(json_str "${MT_UNITS:-}")" "$MT_PROCS" "$LOAD" "$FREE" "$([[ $HOLD_AKG == 1 ]] && printf ',"akg-manual-full"')" >"$STATE.tmp"
  mv "$STATE.tmp" "$STATE"
  printf '{"time":"%s","event":"acquire","holder":"%s","project":"%s","batch":"%s","kind":"%s","unit":"%s","max_minutes":%s,"gpu_used_mib":%s,"mt_units":%s,"mt_procs":%s,"load1":%s}\n' \
    "$(utc)" "$holder" "$project" "$batch" "$kind" "$UNIT" "$max_min" "$GPU_USED" "$(json_str "${MT_UNITS:-}")" "$MT_PROCS" "$LOAD" >>"$HISTORY"
  # 3. Bounded batch: the unit owns the whole process tree. RemainAfterExit keeps
  #    MemoryPeak/TasksMax readable after a clean exit, so we poll for the
  #    exited state ourselves instead of systemd-run --wait.
  systemd-run --user --quiet --remain-after-exit --unit="$UNIT" "${props[@]}" -- "$@" >/dev/null 2>&1 || { echo "LEASE_UNIT_START_FAILED" >&2; rc=125; }
  local rc=${rc:-0} active= sub= ctrl= result= status= peak= cpu= over=0 deadline=$(( $(date +%s) + max_min*60 + 90 ))
  while (( ${rc:-0} != 125 )); do
    while IFS='=' read -r k v; do case $k in ActiveState) active=$v;; SubState) sub=$v;; ControlPID) ctrl=$v;; esac; done < <(systemctl --user show "$UNIT" -p ActiveState -p SubState -p ControlPID 2>/dev/null)
    [[ ${ctrl:-0} == 0 && ${sub:-} =~ ^(exited|dead|failed)$ ]] && break
    if (( $(date +%s) > deadline )); then systemctl --user stop "$UNIT" 2>/dev/null; over=1; break; fi
    sleep 1
  done
  # 4. Verify termination before releasing: no control PID and exited/dead/failed.
  while IFS='=' read -r k v; do case $k in ActiveState) active=$v;; SubState) sub=$v;; ControlPID) ctrl=$v;; Result) result=$v;; ExecMainStatus) status=$v;; MemoryPeak) peak=$v;; CPUUsageNSec) cpu=$v;; esac; done < <(systemctl --user show "$UNIT" -p ActiveState -p SubState -p ControlPID -p Result -p ExecMainStatus -p MemoryPeak -p CPUUsageNSec 2>/dev/null)
  rc=${status:-1};[[ ${rc:-0} == 0 && ${over:-0} == 0 && -z ${status:-} ]] && rc=1   # the service's own exit status, not systemd-run's start status
  [[ ${over:-0} == 1 || ${result:-} == timeout ]] && rc=124
  local tree=false;[[ ${ctrl:-0} == 0 && ${sub:-} =~ ^(exited|dead|failed)$ ]] && tree=true
  local released; released=$(now_ms)
  printf '{"time":"%s","event":"release","holder":"%s","project":"%s","batch":"%s","kind":"%s","unit":"%s","rc":%s,"result":"%s","exec_status":"%s","active_state":"%s","sub_state":"%s","control_pid":"%s","memory_peak_bytes":%s,"cpu_nsec":%s,"wall_ms":%s,"tree_terminated":%s}\n' \
    "$(utc)" "$holder" "$project" "$batch" "$kind" "$UNIT" "$rc" "$result" "$status" "$active" "$sub" "${ctrl:-}" "$(num "${peak:-}")" "$(num "${cpu:-}")" "$((released-acquired))" "$tree" >>"$HISTORY"
  attempt_event LEASE_TERMINAL "rc=$rc tree=$tree" || { echo ATTEMPT_RECEIPT_FAILURE >&2; rc=1; }
  rm -f "$STATE"
  close_fds; trap - EXIT
  systemctl --user stop "$UNIT" 2>/dev/null; systemctl --user reset-failed "$UNIT" 2>/dev/null || true
  exit "$rc"
}
case ${1:-status} in
  status) snapshot; status_json;;
  history) cat "$HISTORY" 2>/dev/null;;
  run) shift; run "$@";;
  *) usage;;
esac
