#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/ngram-fusion-structure-v1; V=$R/r30-k64-distill-v2; P=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87 "$O/plan.json"
check 6a537e64db5afe42cf183199118e37c27814c680567e89bfbfd9ea21d0f4a8ad "$O/inputs.txt"
check 3bb84cfc4aadddc761391976936f34559231c6611296cfd9663a97e160d21884 "$D/ngram-fusion-structure.py"
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
M=$D/anchor-fusion-v1/k64-q4mp.gguf
check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$M"
"$P" -I -B - "$D" "$O" <<'PY'
import pathlib as P,json,hashlib,sys,shutil
D,O=map(P.Path,sys.argv[1:]);p=json.loads((O/"plan.json").read_text())
assert len(p["rows"])==160 and all(r["prompt_ids"].index(63)<r["prompt_ids"].index(120007) for r in p["rows"])
assert shutil.disk_usage(O).free>20*2**30
old=json.loads((D/"plan.json").read_text())
for n,h in old["runtime_hashes"].items():assert hashlib.sha256((D.parent/"r28-flex/build/bin"/n).read_bytes()).hexdigest()==h
PY
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
bash "$V/lease-step.sh" r32-ngram-fusion-structure-v1 gpu 40 --hold-akg-lock -- "$D/capture-wave" "$M" 64 "$O/inputs.txt" "$O/fusion" on >"$O/fusion.log" 2>&1
"$P" -I -B - "$D" "$O" <<'PY'
import pathlib as P,json,hashlib,sys
D,O=map(P.Path,sys.argv[1:])
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
p=json.loads((O/"plan.json").read_text());files={}
assert len(list((O/"fusion").glob("*.bin")))==160
for i in range(160):
 f=O/"fusion"/f"{i}-1.bin";files[str(f.relative_to(D))]={"sha256":sha(f),"bytes":f.stat().st_size}
with (O/"capture-complete.json").open("x") as f:json.dump({"status":"ACTUAL_FUSION_ON_HOOK_COMPLETE","plan_sha256":sha(O/"plan.json"),"model_sha256":p["model_sha256"],"files":files},f,sort_keys=True,indent=2)
print("CAPTURE",sha(O/"capture-complete.json"),flush=True)
PY
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" "$P" -I -B "$D/ngram-fusion-structure.py"
echo FUSION_STRUCTURE_COMPLETE
