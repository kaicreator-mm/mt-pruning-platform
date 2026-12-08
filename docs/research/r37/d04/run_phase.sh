#!/bin/bash
# D04 phase driver. Every phase runs inside a shared V100 lease unit; logs are appended, never rewritten.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
W=/home/cc/.cache/mt-pruning/r37-d04-matched-eval-v1
P=$W/venv/bin/python
phase=${1:?phase required}
log="$W/$phase.log"
printf 'CHECKPOINT PHASE_START %s\n' "$phase" | tee -a "$log"
set +e
case "$phase" in
  test)
    "$P" -I -B "$W/operator/test_d04.py" -v >>"$log" 2>&1
    ;;
  prepare)
    "$P" -I -B "$W/operator/prepare.py" "$W/inputs" "$W" >>"$log" 2>&1
    ;;
  fusion|direct|donor)
    "$P" -I -B "$W/operator/generate.py" "$W" "$phase" "${R37_BATCH:-r37-d04-$phase}" >>"$log" 2>&1
    ;;
  score)
    "$P" -I -B "$W/operator/score.py" "$W" >>"$log" 2>&1
    ;;
  packet)
    for role in fresh_zh-my fresh_my-zh retention_zh-my retention_my-zh; do
      "$P" -I -B "$W/operator/review.py" packet "$W" "$role" >>"$log" 2>&1 || break
    done
    ;;
  finalize)
    "$P" -I -B "$W/operator/review.py" finalize "$W" >>"$log" 2>&1
    ;;
  *)
    printf 'UNKNOWN_PHASE %s\n' "$phase" >>"$log"
    exit 64
    ;;
esac
rc=$?
printf 'CHECKPOINT PHASE_END %s RC=%s\n' "$phase" "$rc" | tee -a "$log"
cat "$log"
exit "$rc"
