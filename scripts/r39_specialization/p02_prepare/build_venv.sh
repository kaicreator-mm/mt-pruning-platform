#!/usr/bin/env bash
# R39-R1 P02: one CUDA training environment for this batch, built once from wheels already on the host.
#
# The mt-pruning interpreter /home/cc/venvs/mt-pruning-cuda is torch 2.10.0+cpu, and the r29 venv
# that trained R38 is historical evidence with its own pip freeze; neither is changed. This builds
# an isolated venv from the wheelhouse of the xModel-Ext venv (read only): the same torch 2.10.0+cu126
# wheel, pinned by sha256, that already runs on this V100; bitsandbytes and sacrebleu come from the
# index. Whether bitsandbytes 0.45.5 works with this torch on a V100 is measured by P02, not assumed.
#
# Network and disk only: no GPU is used and no lease is taken. Run it under a transient user unit
# whose name avoids ^r[0-9]+- (the shared lease reads such a name as a running wave). The venv
# lives under /home/cc/venvs like the other project venvs: the lease counts a process whose
# command line starts with /home/cc/.cache/mt-pruning/ as a busy mt-pruning process, and a pip
# install of a few minutes must not refuse the other project its batches.
set -uo pipefail
DEST=/home/cc/venvs/mt-r39-dense-r1
WHEELS=/home/cc/venvs/xmodel-ext-v010-volta/wheelhouse-r3
OPS=/home/cc/mt-ops/r39-r1
INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
PY=/home/cc/miniconda3/envs/mt-pruning/bin/python3.13
TORCH_WHEEL=torch-2.10.0+cu126-cp313-cp313-manylinux_2_28_x86_64.whl
TORCH_SHA256=8568052253534abe27b3ac56d301f69d35ef5ce16479e6a3d7808fb052310919

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }

[ -e "$DEST" ] && { log "$DEST exists; not repeated"; exit 3; }
echo "$TORCH_SHA256  $WHEELS/$TORCH_WHEEL" | sha256sum -c - >/dev/null 2>&1 || { log "the torch wheel is not the pinned file"; exit 4; }
mkdir -p "$OPS"
log "building $DEST"
"$PY" -m venv --copies "$DEST" || { log "venv failed"; exit 4; }
# the torch stack comes from the wheelhouse only: with an index in play pip fetched the large
# NVIDIA wheels from the index at a few hundred kilobytes a second instead of the local files
"$DEST/bin/python" -m pip install --quiet --no-index --find-links "$WHEELS" \
  "$WHEELS/$TORCH_WHEEL" transformers==5.24.1 peft==0.21.2 accelerate==1.13.0 safetensors==0.8.0 numpy==2.5.5 \
  || { log "the torch stack is not complete in the wheelhouse"; exit 4; }
"$DEST/bin/python" -m pip install --quiet --index-url "$INDEX" bitsandbytes==0.45.5 sacrebleu==2.6.0 \
  || { log "bitsandbytes or sacrebleu failed"; exit 4; }
"$DEST/bin/python" -m pip freeze > "$DEST/pip-freeze.txt"
"$DEST/bin/python" -I -B -c '
import importlib.metadata as m, json, sys
r = {"python": sys.version.split()[0], "executable": sys.executable}
try:
    import torch
    r.update(torch=torch.__version__, cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available())
    if torch.cuda.is_available():
        r.update(device=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                 bf16=torch.cuda.is_bf16_supported())
except Exception as e:
    r["torch"] = "IMPORT_FAILED: %s: %s" % (type(e).__name__, e)
for p in ("transformers", "peft", "accelerate", "bitsandbytes", "safetensors", "numpy", "sacrebleu", "triton",
          "nvidia-cudnn-cu12", "nvidia-cublas-cu12"):
    try:
        r[p] = m.version(p)
    except Exception:
        r[p] = None
print(json.dumps(r))
' > "$OPS/venv-probe.json" 2> "$OPS/venv-probe.stderr"
rc=$?
log "probe rc=$rc: $(cat "$OPS/venv-probe.json")"
exit "$rc"
