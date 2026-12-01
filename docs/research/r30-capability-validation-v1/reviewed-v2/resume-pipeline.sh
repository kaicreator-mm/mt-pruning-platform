#!/usr/bin/env bash
# Resume the serial R30 native delivery pipeline after the Gateway job
# job_01M8S4F7G900EDAF53EFY1WWY9 stopped: the reference merge lease was refused
# with CPU_BUSY load1=8.02>=6.0 right after the 16-thread teacher Q4 build.
# Teacher F16 merge + Q4 were already terminal and hash verified, so only the
# remaining steps run: reference F16 merge -> reference Q4 -> native84.
# Same commands, receipt pins and shared lease as the original controller.
# Run detached on CC-LAN200 (nohup/setsid), poll <log>; never start twice.
set -uo pipefail
R=/home/cc/.cache/mt-pruning
LEASE=$R/r29-depth-study-v1/lease-json-fixed-v2.sh
TPY=$R/r29-k64-qlora-feas-v1/venv/bin/python
EPY=/home/cc/miniconda3/envs/mt-pruning/bin/python
D=$R/r30-k64-distill-v2
LOG=$D/pipeline-resume.log
HOLDER=mt-r30-zcode
export XDG_RUNTIME_DIR=/run/user/1000
exec >>"$LOG" 2>&1
echo "RESUME_START $(date -u +%FT%TZ) host=$(hostname) load1=$(cut -d' ' -f1 /proc/loadavg)"
wait_load(){ # 1-min loadavg decays slowly after a 16-thread build; keep lease guard intact
  while :; do l=$(cut -d' ' -f1 /proc/loadavg)
    awk -v l="$l" 'BEGIN{exit !(l<5.0)}' && { echo "LOAD_OK $(date -u +%FT%TZ) load1=$l"; return 0; }
    sleep 15; done
}
step(){ # name kind maxmin cmd...
  local name=$1 kind=$2 maxmin=$3; shift 3
  wait_load
  echo "STEP_BEGIN $name $(date -u +%FT%TZ)"
  bash "$LEASE" run --holder "$HOLDER" --project mt-pruning-platform --batch "$name" --kind "$kind" --max-minutes "$maxmin" --unit "$name" ${EXTRA:-} -- "$@"
  local rc=$?; echo "STEP_END $name rc=$rc $(date -u +%FT%TZ)"
  [[ $rc == 0 ]] || { echo "PIPELINE_STOPPED at $name rc=$rc"; exit "$rc"; }
}
[[ -e $D/delivery/reference ]] && { echo "ALREADY_PRESENT reference delivery; refusing duplicate start"; exit 3; }
[[ -e $R/r30-distill-native84-v2/run ]] && { echo "ALREADY_PRESENT native84 run; refusing duplicate start"; exit 3; }

EXTRA= step r30-k64-merge-reference-v2 cpu 20 "$TPY" -I -B "$D/merge.py" --arm reference \
  --receipt-sha 4e1f5a087465b134c0c63118784a10028afc025f24c712ebd34ff968f634ab29 \
  --checkpoint-sha d309c4073446a24567c572529e094b5aa5453990d969199e89beb9d111d18f3d
MSHA=$(sha256sum "$D/delivery/reference/merge-receipt.json" | cut -d' ' -f1)
echo "REFERENCE_MERGE_RECEIPT_SHA256 $MSHA"
EXTRA= step r30-k64-q4-reference-v2 cpu 20 "$TPY" -I -B "$D/quantize.py" --arm reference --merge-sha "$MSHA"
EXTRA="--hold-akg-lock" step r30-distill-native84-v2 gpu 30 "$EPY" -I -B "$R/r30-distill-native84-v2/evaluate-distill.py"
echo "PIPELINE_COMPLETE $(date -u +%FT%TZ)"
