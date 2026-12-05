#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning
D=$R/r32-capability-recovery-v2
V=$R/r30-k64-distill-v2
P=$R/r29-k64-qlora-feas-v1/venv/bin/python
"$P" -I -B -c 'import torch; assert torch.version.cuda is not None; print("CUDA_BUILD",torch.__version__,torch.version.cuda)'
printf '%s  %s\n' 08d6d355198c57e2751a032e779fa023a7163e08febc67cdf0600ebc44506ae0 "$D/i05-matched-pilot.py" 72a0ac45bb06cb3fcc4959756b68710431449b5c6d5547da89153c8285fbb86b "$D/i04-semantic-contrast.py" | sha256sum -c
df -h "$D"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
test "$(df -Pk "$D" | awk 'NR==2{print $4}')" -ge 1048576
for arm in ce contrast; do
  rc=75
  for attempt in 1 2 3; do
    test ! -e "$D/i05-$arm-v1"
    if bash "$V/lease-step.sh" "r32-i05-$arm-v1" gpu 45 --hold-akg-lock -- "$P" -I -B "$D/i05-matched-pilot.py" "$arm"; then rc=0; break; else rc=$?; fi
    test "$rc" -eq 75 || exit "$rc"
    sleep 30
  done
  test "$rc" -eq 0
  test -s "$D/i05-$arm-v1/result.json"
  sha256sum "$D/i05-$arm-v1/result.json"
done
