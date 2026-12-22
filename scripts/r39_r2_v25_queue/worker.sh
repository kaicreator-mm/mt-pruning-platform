#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
S=$1; D=$2; NAME=$3
exec >> "$D/logs/$NAME.worker.log" 2>&1
P="$HOME/venvs/mt-r39-dense-r1/bin/python"
MODEL="$HOME/.cache/mt-pruning/r39-r1-hf/hy-mt3-1.8b"
if [ "$NAME" = base ]; then
  "$P" -B "$S/evaluate.py" --name base
else
  "$P" -B "$S/train.py" --prepared "$D/prepared" --plan "$D/plans/$NAME" --model "$MODEL" \
    --output "$D/training/$NAME" --arm reviewed_augmented --execute
  "$P" -B "$S/evaluate.py" --name "$NAME" --adapter "$D/training/$NAME/adapter"
fi
