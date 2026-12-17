#!/usr/bin/env bash
# R38-R7 B02 redo: the expert adapters F3 and F4 from scratch on the corrected composite path,
# then the full-prefix generation of F0, F3@64 and F4@64 on SCREEN-64 and the B02 analysis.
#
# Why again: the composite path of the first registration returned the residual stream without
# the output norm. Its check had recorded that the path was not the plain path (four check
# rows, all false) and the gate of that time only required the zero adapter to leave that
# path unchanged, so F3 and F4 trained and F0 was generated on logits that were not the
# model's (experience/b02-composite-path-norm-20261218.yaml). The check now stops on that
# condition over every position of the check rows and on a short generation, and the gate
# before training and generation requires it.
#
# New identities only: check v4, training v2 for F3 and F4 from scratch (the v1 checkpoints
# are never continued), generation v2 for F0, F3@64 and F4@64. F2 was trained on the plain
# path: its training batch v1 and its generation batch F2@64 v1 stand, and the analysis reads
# them. The stage before this one is named by WAIT_UNIT.
#
# Do not stop this unit while a controller is running: the lease wrapper is a child of this
# unit, and killing it leaves a lease without a release record.
# Usage: r7_b02_redo_queue.sh SOURCE_DIR COMMIT [WAIT_UNIT]
set -u
SRC="$1"; COMMIT="$2"; WAIT_UNIT="${3:-}"
PANEL=1
A03=3                  # the row-set batches of the A03 baseline S0
PROFILE=3              # the routing-mass profile that selected the experts of F4
CHECK=4                # v1, v2 and v3 exist; v3 is the check that recorded the inequality
TRAIN=2                # F3 and F4 from scratch; v1 trained on the path without the output norm
GENERATION=2           # F0, F3@64 and F4@64; F2@64 keeps its v1 batch
PY=/usr/bin/python3
PYCPU=/home/cc/venvs/mt-pruning-cuda/bin/python
ROOT=/home/cc/.cache/mt-pruning
B02_WORKER="$SRC/scripts/r38_r7/b02/b02_worker.py"
unit=$(sed -E 's#.*/([^/]+)\.service$#\1#' /proc/self/cgroup | tail -1)
if [[ "$unit" =~ ^r[0-9]+- ]]; then
  printf '%s unit %s matches the lease pattern\n' "$(date -u +%FT%TZ)" "$unit"; exit 2
fi
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
foreign() {
  local apps workflows
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
  workflows=$(pgrep -af 'xmodel_ext.workflow|df1[0-9]_arms' | grep -v pgrep | grep -c .)
  echo $((apps + workflows))
}
run() {
  local name="$1" minutes="$2" timeout="$3" attempt=0 rc=1 quiet=0
  shift 3; [ "${1:-}" = "--" ] && shift
  rm -f "$ROOT/.r38-r7-$name-$$.stderr"
  while :; do
    if [ "$(foreign)" -gt 0 ]; then
      quiet=0; log "$name deferred: another project holds the GPU"; sleep 60; continue
    fi
    quiet=$((quiet + 1))
    if [ "$quiet" -lt 2 ]; then log "$name: GPU free; waiting for a quiet minute"; sleep 60; continue
    fi
    log "start $name"
    "$@" --source-commit "$COMMIT" --max-minutes "$minutes" --timeout-s "$timeout" \
      2>"$ROOT/.r38-r7-$name-$$.stderr"
    rc=$?
    quiet=0
    if [ "$rc" -eq 0 ]; then log "end $name"; return 0; fi
    if grep -q busy "$ROOT/.r38-r7-$name-$$.stderr" && [ "$attempt" -lt 240 ]; then
      attempt=$((attempt + 1)); log "$name deferred: busy ($attempt)"; sleep 60; continue
    fi
    log "end $name rc=$rc"; cat "$ROOT/.r38-r7-$name-$$.stderr" >&2; return "$rc"
  done
}
finished() {
  "$PY" -I -c 'import json,sys
try: d = json.load(open(sys.argv[1]))
except Exception: sys.exit(1)
sys.exit(0 if d.get("status") == "CHAIN_TERMINAL" else 1)' "$ROOT/$1.chain_receipt.json"
}
resume() { # batch name minutes timeout -- command...
  local batch="$1"; shift
  if finished "$batch"; then log "$batch already terminal; not repeated"; return 0; fi
  run "$@"
}
status_of() {
  "$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$1"
}
last_step_of() {
  "$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["last_step"])' "$1"
}
# A training chain runs versions until one ends COMPLETE; a later batch resumes the last
# PARTIAL_RESUMABLE one. At most four versions.
train_chain() { # first-version worker prefix label-prefix extra-arguments...
  local first="$1" worker="$2" prefix="$3" label="$4" rv=0 state step
  local v="$first"
  shift 4
  while :; do
    resume "$prefix-v$v" "$label-v$v" 175 10200 -- "$PY" -I -B "$worker" controller --phase train \
      --version "$v" --resume-version "$rv" "$@" || return $?
    state=$(status_of "$ROOT/$prefix-v$v/worker_receipt.json")
    step=$(last_step_of "$ROOT/$prefix-v$v/worker_receipt.json")
    log "$prefix-v$v: $state at update $step"
    [ "$state" = COMPLETE ] && return 0
    rv=$v; v=$((v + 1))
    [ "$v" -le $((first + 3)) ] || { log "$prefix chain too long; queue stops"; return 4; }
  done
}
analyze() { # label script out-name args...
  local label="$1" script="$2" out="$3"
  shift 3
  [ -d "$ROOT/$out" ] && { log "$out exists; analysis not repeated"; return 0; }
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 15 "$PYCPU" -I -B "$SRC/scripts/r38_r7/$script" \
    "$out" "$@" > "$ROOT/.r38-r7-$label-$$.json"
  local rc=$?
  if [ "$rc" -ne 0 ]; then
    cat "$ROOT/.r38-r7-$label-$$.json"; rm -f "$ROOT/.r38-r7-$label-$$.json"
    log "$label failed; queue stops"; return 7
  fi
  tail -c 4000 "$ROOT/.r38-r7-$label-$$.json"; rm -f "$ROOT/.r38-r7-$label-$$.json"
}
if [ -n "$WAIT_UNIT" ]; then
  waited=0
  while systemctl --user is-active --quiet "$WAIT_UNIT" && [ "$waited" -lt 1500 ]; do
    sleep 60; waited=$((waited + 1))
  done
  log "waited ${waited} minutes for $WAIT_UNIT"
fi
# Torch-free preflight: the assets open, the standing F2@64 batch is terminal, and the gate
# of the worker refuses the check of the first registration.
"$PY" -I -B -c '
import sys; sys.path[:0] = sys.argv[1:5]
import panels, dataset_factory, b02_worker
panel, preflight = panels.load_panels(int(sys.argv[5]))
rows, manifest = dataset_factory.load_dataset(1)
b02_worker.terminal("r38-r7-b02-generate-f2-64-v1")      # raises unless it ended CHAIN_TERMINAL
try:
    b02_worker.admitted_check(3)
except RuntimeError:
    pass
else:
    raise SystemExit("the check of the first registration would still admit training")
print("panel", preflight["panel_sha256"][:16], "rows", len(panel["rows"]), "dataset", manifest["train_sha256"][:16])
' "$SRC/scripts/r38_r7/a03" "$SRC/scripts/r38_r7" "$SRC/scripts/r38_r7/a01" "$SRC/scripts/r38_r7/b02" \
  "$PANEL" || exit 5
rm -f "$ROOT"/.r38-r7-*-"$$.stderr"

resume "r38-r7-b02-check-v$CHECK" "b02-check-v$CHECK" 90 5100 -- "$PY" -I -B "$B02_WORKER" controller \
  --phase check --version "$CHECK" --profile-version "$PROFILE" --grouped || exit $?
[ "$(status_of "$ROOT/r38-r7-b02-check-v$CHECK/worker_receipt.json")" = ZERO_ADAPTER_EQUALS_BASE ] \
  || { log "B02 check v$CHECK did not pass; queue stops"; exit 3; }
log "B02 check v$CHECK passed"
for arm in F3 F4; do
  train_chain "$TRAIN" "$B02_WORKER" "r38-r7-b02-train-${arm,,}" "b02-train-${arm,,}" \
    --arm "$arm" --profile-version "$PROFILE" --check-version "$CHECK" --grouped || exit $?
done
for arm in F0 F3@64 F4@64; do
  tag=${arm,,}; tag=${tag/@/-}
  resume "r38-r7-b02-generate-$tag-v$GENERATION" "b02-$tag" 175 10200 -- "$PY" -I -B "$B02_WORKER" controller \
    --phase generate --version "$GENERATION" --profile-version "$PROFILE" --check-version "$CHECK" \
    --train-version "$TRAIN" --grouped --arms "$arm" || exit $?
done
analyze b02-analysis b02/b02_analyze.py r38-r7-b02-derived-v1 "$GENERATION" "$PANEL" "$A03" "$COMMIT" \
  || exit $?
rm -f "$ROOT"/.r38-r7-*-"$$.stderr"
log "b02 redo stage complete"
