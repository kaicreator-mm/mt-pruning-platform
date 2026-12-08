#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
P=/home/cc/.cache/mt-pruning/r29-k64-qlora-feas-v1/venv/bin/python
W=/home/cc/.cache/mt-pruning/r37-d03-donor-migration-v1
phase=${1:?phase required}
batch=${R37_BATCH:-$phase}
log="$W/$phase.log"
printf 'CHECKPOINT PHASE_START %s\n' "$phase" | tee -a "$log"
set +e
case "$phase" in
  preflight)
    "$P" -I "$W/operator/train.py" preflight "$W/inputs" "$W" "$batch" >>"$log" 2>&1
    ;;
  direct-0)
    "$P" -I "$W/operator/train.py" direct "$W/inputs" "$W" "$batch" --start 0 --updates 6 >>"$log" 2>&1
    ;;
  direct-1)
    start=$("$P" -I -c "import json; print(json.load(open('$W/direct/partial-result.json'))['completed_updates'])")
    "$P" -I "$W/operator/train.py" direct "$W/inputs" "$W" "$batch" --start "$start" --updates "$((11-start))" >>"$log" 2>&1
    ;;
  donor-0)
    "$P" -I "$W/operator/train.py" donor "$W/inputs" "$W" "$batch" --start 0 --updates 6 >>"$log" 2>&1
    ;;
  donor-1)
    start=$("$P" -I -c "import json; print(json.load(open('$W/donor/partial-result.json'))['completed_updates'])")
    "$P" -I "$W/operator/train.py" donor "$W/inputs" "$W" "$batch" --start "$start" --updates "$((11-start))" >>"$log" 2>&1
    ;;
  export-direct)
    export CUDA_VISIBLE_DEVICES=""
    "$P" -I "$W/operator/export.py" "$W" direct >>"$log" 2>&1
    ;;
  export-donor)
    export CUDA_VISIBLE_DEVICES=""
    "$P" -I "$W/operator/export.py" "$W" donor >>"$log" 2>&1
    ;;
  native-direct)
    "$P" -I "$W/operator/native_verify.py" "$W" direct "$batch" >>"$log" 2>&1
    ;;
  native-donor)
    "$P" -I "$W/operator/native_verify.py" "$W" donor "$batch" >>"$log" 2>&1
    ;;
  verify)
    export CUDA_VISIBLE_DEVICES=""
    "$P" -I "$W/operator/verify_terminal.py" "$W" >>"$log" 2>&1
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
