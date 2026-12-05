#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; V=$R/r30-k64-distill-v2; P=$R/r29-k64-qlora-feas-v1/venv/bin/python
printf '%s  %s\n' 7e853cabfa673a649c5b458abd0de3d917eb328e5626c8ad8577ef55d69f3a2a "$D/i10-retention-train-v1.py" 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh" | sha256sum -c
for arm in ce retain; do test ! -e "$D/i10-retention-train-$arm-v1"; done
for arm in ce retain; do
  rc=75
  for i in 1 2 3; do
    test ! -e "$D/i10-retention-train-$arm-v1"
    if bash "$V/lease-step.sh" "r32-i10-retention-train-$arm-v1" gpu 25 --hold-akg-lock -- "$P" -I -B "$D/i10-retention-train-v1.py" "$arm"; then rc=0; break; else rc=$?; fi
    test "$rc" -eq 75 || exit "$rc"; sleep 30
  done
  test "$rc" -eq 0
  test -s "$D/i10-retention-train-$arm-v1/result.json"
  sha256sum "$D/i10-retention-train-$arm-v1/result.json"
done
