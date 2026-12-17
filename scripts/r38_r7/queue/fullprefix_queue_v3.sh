#!/usr/bin/env bash
# R38-R7 full-prefix queue in three stages, each one systemd unit:
#   pre   the decoder check of the A03 panels (for the record) and S0 on SCREEN-64
#   b02   the B02 zero check at its first free version, the gate, training of F2/F3/F4, the
#         full-prefix generation of F0, F2@64, F3@64 and F4@64, the B02 analysis
#   post  the native baselines T0 and T1, S1 on SCREEN-64, the baseline analysis, the L01
#         check, training, generation and analysis
# The cached decoder failed its check on the A03 panels (KV_CACHE_DIVERGENCE_DO_NOT_USE, not a
# tie), so every torch-side output is generated with the full-prefix path, one arm and at most
# one row set per lease. A phase whose batch already ended CHAIN_TERMINAL is not repeated.
#
# Do not stop this unit while a controller is running: the lease wrapper is a child of this
# unit, and killing it leaves a lease without a release record.
# Usage: r7_fullprefix_queue2.sh SOURCE_DIR COMMIT STAGE A03_VERSION B02_VERSION PROFILE_VERSION [WAIT_UNIT]
set -u
SRC="$1"; COMMIT="$2"; STAGE="${3:-all}"; A03="${4:-3}"; B02="${5:-1}"; PROFILE="${6:-3}"; WAIT_UNIT="${7:-}"
PANEL=1
PY=/usr/bin/python3
PYCPU=/home/cc/venvs/mt-pruning-cuda/bin/python
ROOT=/home/cc/.cache/mt-pruning
A03_WORKER="$SRC/scripts/r38_r7/a03/baseline_worker.py"
B02_WORKER="$SRC/scripts/r38_r7/b02/b02_worker.py"
L01_WORKER="$SRC/scripts/r38_r7/l01/l01_worker.py"
case "$STAGE" in all|pre|b02|post) ;; *) echo "unknown stage $STAGE"; exit 2 ;; esac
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
exists() { [ -e "$ROOT/$1" ] || [ -e "$ROOT/$1.chain_receipt.json" ]; }
# A training chain runs versions until one ends COMPLETE; a later batch resumes the last
# PARTIAL_RESUMABLE one. At most five versions.
train_chain() { # worker versions-prefix label-prefix extra-arguments... (--arm NAME where the worker takes it)
  local worker="$1" prefix="$2" label="$3" rv=0 v=1 state step
  shift 3
  while :; do
    resume "$prefix-v$v" "$label-v$v" 175 10200 -- "$PY" -I -B "$worker" controller --phase train \
      --version "$v" --resume-version "$rv" "$@" || return $?
    state=$(status_of "$ROOT/$prefix-v$v/worker_receipt.json")
    step=$(last_step_of "$ROOT/$prefix-v$v/worker_receipt.json")
    log "$prefix-v$v: $state at update $step"
    [ "$state" = COMPLETE ] && return 0
    rv=$v; v=$((v + 1))
    [ "$v" -le 5 ] || { log "$prefix chain too long; queue stops"; return 4; }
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
  while systemctl --user is-active --quiet "$WAIT_UNIT" && [ "$waited" -lt 720 ]; do
    sleep 60; waited=$((waited + 1))
  done
  log "waited ${waited} minutes for $WAIT_UNIT"
fi
# Torch-free preflight: the assets open.
"$PY" -I -B -c '
import sys; sys.path[:0] = sys.argv[1:6]
import panels, dataset_factory, b02_worker, l01_worker, baseline_worker
panel, preflight = panels.load_panels(int(sys.argv[6]))
rows, manifest = dataset_factory.load_dataset(1)
screen = baseline_worker.row_set(panel["rows"], "screen")
print("panel", preflight["panel_sha256"][:16], "rows", len(panel["rows"]), "screen", len(screen), "dataset", manifest["train_sha256"][:16])
' "$SRC/scripts/r38_r7/a03" "$SRC/scripts/r38_r7" "$SRC/scripts/r38_r7/a01" "$SRC/scripts/r38_r7/b02" \
  "$SRC/scripts/r38_r7/l01" "$PANEL" || exit 5
[ "${PREFLIGHT_ONLY:-}" = 1 ] && { log "preflight only"; exit 0; }
rm -f "$ROOT"/.r38-r7-*-"$$.stderr"

# ---- pre
if [ "$STAGE" != post ]; then
  resume "r38-r7-a03-kvcheck-v$A03" a03-kvcheck 60 3300 -- "$PY" -I -B "$A03_WORKER" controller \
    --phase kvcheck --version "$A03" --panel-version "$PANEL" --grouped || exit $?
  log "kvcheck: $(status_of "$ROOT/r38-r7-a03-kvcheck-v$A03/worker_receipt.json")"
  resume "r38-r7-a03-torch-s0-screen-v$A03" a03-s0-screen 175 10200 -- "$PY" -I -B "$A03_WORKER" controller \
    --phase torch --version "$A03" --panel-version "$PANEL" --arms S0 --rows screen --grouped || exit $?
  [ "$STAGE" = pre ] && { log "pre stage complete"; exit 0; }
fi

# ---- b02: the zero check gates the training; no arm trains before it passes
# The B02 analysis takes no commit filter: S0 was generated by the pre stage at its own commit
# and the B02 batches at this one; each receipt names its commit and the result lists the batches.
if [ "$STAGE" = all ] || [ "$STAGE" = b02 ]; then
  v=1; while exists "r38-r7-b02-check-v$v"; do v=$((v + 1)); done
  resume "r38-r7-b02-check-v$v" "b02-check-v$v" 90 5100 -- "$PY" -I -B "$B02_WORKER" controller \
    --phase check --version "$v" --profile-version "$PROFILE" --grouped || exit $?
  CHECK="$v"
  [ "$(status_of "$ROOT/r38-r7-b02-check-v$CHECK/worker_receipt.json")" = ZERO_ADAPTER_EQUALS_BASE ] \
    || { log "B02 check v$CHECK did not pass; queue stops"; exit 3; }
  log "B02 check v$CHECK passed"
  for arm in F2 F3 F4; do
    train_chain "$B02_WORKER" "r38-r7-b02-train-${arm,,}" "b02-train-${arm,,}" \
      --arm "$arm" --profile-version "$PROFILE" --check-version "$CHECK" --grouped || exit $?
  done
  for arm in F0 F2@64 F3@64 F4@64; do
    tag=${arm,,}; tag=${tag/@/-}
    resume "r38-r7-b02-generate-$tag-v$B02" "b02-$tag" 175 10200 -- "$PY" -I -B "$B02_WORKER" controller \
      --phase generate --version "$B02" --profile-version "$PROFILE" --check-version "$CHECK" \
      --grouped --arms "$arm" || exit $?
  done
  analyze b02-analysis b02/b02_analyze.py "r38-r7-b02-derived-v$B02" "$B02" "$PANEL" "$A03" || exit $?
  [ "$STAGE" = b02 ] && { log "b02 stage complete"; exit 0; }
fi

# ---- post
resume "r38-r7-a03-native-t0-v$A03" a03-native-t0 170 9900 -- "$PY" -I -B "$A03_WORKER" controller \
  --phase native --version "$A03" --panel-version "$PANEL" --arms T0 || exit $?
resume "r38-r7-a03-native-t1-v$A03" a03-native-t1 170 9900 -- "$PY" -I -B "$A03_WORKER" controller \
  --phase native --version "$A03" --panel-version "$PANEL" --arms T1 || exit $?
resume "r38-r7-a03-torch-s1-screen-v$A03" a03-s1-screen 175 10200 -- "$PY" -I -B "$A03_WORKER" controller \
  --phase torch --version "$A03" --panel-version "$PANEL" --arms S1 --rows screen --grouped || exit $?
analyze a03-analysis a03/analyze_baselines.py "r38-r7-a03-baselines-derived-v$A03" "$A03" "$PANEL" "$COMMIT" \
  || exit $?
resume r38-r7-l01-check-v1 l01-check 90 5100 -- "$PY" -I -B "$L01_WORKER" controller --phase check --version 1 --grouped || exit $?
[ "$(status_of "$ROOT/r38-r7-l01-check-v1/worker_receipt.json")" = L01_ZERO_LOOP_EQUALS_BASE ] \
  || { log "L01 check failed; queue stops"; exit 3; }
train_chain "$L01_WORKER" L1 r38-r7-l01-train l01-train --grouped || exit $?
resume r38-r7-l01-generate-v1 l01-generate 175 10200 -- "$PY" -I -B "$L01_WORKER" controller --phase generate \
  --version 1 --grouped --arms L0 L1@64 L1@32 || exit $?
analyze l01-analysis l01/l01_analyze.py r38-r7-l01-derived-v1 1 "$PANEL" "$COMMIT" || exit $?
rm -f "$ROOT"/.r38-r7-*-"$$.stderr"
log "$STAGE stage complete"
