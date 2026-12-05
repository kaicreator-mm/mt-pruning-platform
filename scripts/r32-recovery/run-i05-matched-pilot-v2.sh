#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning
D=$R/r32-capability-recovery-v2
V=$R/r30-k64-distill-v2
P=$R/r29-k64-qlora-feas-v1/venv/bin/python
"$P" -I -B -c 'import torch; assert torch.version.cuda is not None; print("CUDA_BUILD",torch.__version__,torch.version.cuda)'
printf '%s  %s\n' 4939179e319b0b7e65809f9e8dd6bb52918b82bba55b3267c8e414fee1528652 "$D/i05-matched-pilot-v2.py" 4ed4804e0a1176ce45817f502da27b616f1d39753511c026b4b3729cdbe0f40d "$D/i04-semantic-contrast-v2.py" | sha256sum -c
df -h "$D"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
test "$(df -Pk "$D" | awk 'NR==2{print $4}')" -ge 1048576
for arm in ce contrast; do
  rc=75
  for attempt in 1 2 3; do
    test ! -e "$D/i05-$arm-v2"
    if bash "$V/lease-step.sh" "r32-i05-$arm-v2" gpu 45 --hold-akg-lock -- "$P" -I -B "$D/i05-matched-pilot-v2.py" "$arm"; then rc=0; break; else rc=$?; fi
    test "$rc" -eq 75 || exit "$rc"
    sleep 30
  done
  test "$rc" -eq 0
  test -s "$D/i05-$arm-v2/result.json"
  sha256sum "$D/i05-$arm-v2/result.json"
done
