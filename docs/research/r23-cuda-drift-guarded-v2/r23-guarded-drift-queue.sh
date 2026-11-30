#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
R=$HOME/.cache/mt-pruning
CPU=$HOME/miniconda3/envs/mt-pruning/bin/python
GPU=$HOME/miniconda3/envs/voxcpm/bin/python
export PYTHONPATH="$HOME/mt-pruning-platform" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
sha256sum -c source.sha256
cg=$(awk -F: '$1==0 {print $3}' /proc/self/cgroup)
base="/sys/fs/cgroup$cg"
test "$(cat "$base/memory.max")" = 51539607552
test "$(cat "$base/memory.high")" = 42949672960
test "$(cat "$base/cpu.max")" = "400000 100000"
echo "$(date -Is) RESOURCE_LIMITS_CONFIRMED $cg" >> stages.log
test "$(sha256sum "$R/r23-cuda-chunk-search-v1/raw-replay.json" | cut -d' ' -f1)" = 22af51cb2e47dbcb14e7774fee58eb62917a84e8842a28f6712ae892fbb1a07c
exec 8>"$R/r23-admissions/pipeline.lock"; flock -n 8
exec 9>"$R/r23-admissions/batch.lock"; flock -n 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
# Bounded monitoring in the same cgroup, never touches other jobs.
(
 while :; do
  echo "$(date -Is) memory_current=$(cat "$base/memory.current") memory_available_kib=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo) cpu_pressure=$(head -1 /proc/pressure/cpu) io_pressure=$(head -1 /proc/pressure/io) memory_pressure=$(head -1 /proc/pressure/memory)"
  sleep 5
 done
) > resources.log &
WATCH=$!
trap 'kill "$WATCH" 2>/dev/null || true' EXIT
stage() {
 local n=$1;shift
 echo "$(date -Is) START $n" >> stages.log
 local rc=0
 "$@" > "$n.log" 2> "$n.stderr" || rc=$?
 echo "$rc" > "$n.exit"
 echo "$(date -Is) END $n rc=$rc" >> stages.log
 return "$rc"
}
stage cpu-capture env CUDA_VISIBLE_DEVICES="" timeout 2100 "$CPU" -B r23-throttled-capture.py
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv -l 2 > gpu-samples.csv &
MON=$!
trap 'kill "$MON" "$WATCH" 2>/dev/null || true' EXIT
stage gpu-drift env CUDA_VISIBLE_DEVICES=0 timeout 1800 "$GPU" -B r23-drift-probe.py
echo COMPLETE_DIAGNOSTIC_ONLY > terminal.txt
