#!/usr/bin/env bash
# One bounded step under the cross-project V100 shared lease.
# Usage: lease-step.sh <batch-name> <cpu|gpu> <max_minutes> [extra lease args...] -- command [args...]
# Waits for the 1-min loadavg to fall below 5.0 before acquiring (a 16-thread
# quantize build leaves load1>6 for ~2 min, which otherwise refuses the next
# lease with CPU_BUSY). Prints STEP_BEGIN/STEP_END lines; exits with the step rc.
set -uo pipefail
name=$1;kind=$2;maxmin=$3;shift 3;extra=()
while [[ $# -gt 0 && $1 != -- ]];do extra+=("$1");shift;done
[[ ${1:-} == -- ]]&&shift
LEASE=/home/cc/.cache/mt-pruning/r29-depth-study-v1/lease-json-fixed-v2.sh
export XDG_RUNTIME_DIR=/run/user/1000
echo "STEP_BEGIN $name $(date -u +%FT%TZ) waiting_for_load"
while :;do l=$(cut -d' ' -f1 /proc/loadavg)
  awk -v l="$l" 'BEGIN{exit !(l<5.0)}'&&{ echo "LOAD_OK $(date -u +%FT%TZ) load1=$l";break;};sleep 15;done
bash "$LEASE" run --holder mt-r30-zcode --project mt-pruning-platform --batch "$name" --kind "$kind" --max-minutes "$maxmin" --unit "$name" ${extra[@]+"${extra[@]}"} -- "$@"
rc=$?;echo "STEP_END $name rc=$rc $(date -u +%FT%TZ)";exit $rc
