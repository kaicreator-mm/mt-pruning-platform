#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; S=$D/ngram-shadow-sidecar-v1; O=$D/ngram-shadow-hook-v1; V=$R/r30-k64-distill-v2; P=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 73df71ebe612aabfea9e6ef41fd8c6ec3ce4f3c1c5502d18fcb2f51e72fed8b2 "$D/ngram-shadow-hook"
check dbd4d332e159688cb734508dcceba94ec4643eb182692d4a1c8bfeaf2828d0e6 "$S/manifest.json"
check e22da81e6e3c4b4e8ce8cd1dd0eeb8748ca678fb49968a3b2f2345f364af4c13 "$S/layer-18.bin"
check 0f88fa22c974a9875f9fe0395fcfbb5588912053f4462ddea30a0c212212d1e2 "$S/layer-22.bin"
check f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87 "$D/ngram-fusion-structure-v1/plan.json"
M=$D/anchor-fusion-v1/k64-q4mp.gguf; check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$M"
"$P" -I -B - "$D" "$O" <<'PY'
import pathlib as P,json,hashlib,sys
D,O=map(P.Path,sys.argv[1:]);p=json.loads((D/"ngram-fusion-structure-v1/plan.json").read_text());rows=[]
for d in ("zh-my","my-zh"):
 a=sorted([r for r in p["rows"] if r["direction"]==d and r["split"]=="holdout"],key=lambda r:hashlib.sha256(("shadow-hook-smoke:"+r["id"]).encode()).hexdigest());assert len(a)==16
 rows.extend(a[:2])
O.mkdir(mode=0o700)
with (O/"inputs.txt").open("x") as f:
 f.write(str(len(rows))+"\n")
 for r in rows:
  s=len(r["prompt_ids"]);k=len(r["prefix"]);f.write(f'{0 if r["direction"]=="zh-my" else 1} {s} {k}\n'+" ".join(map(str,r["prompt_ids"]+r["prefix"]))+"\n")
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
old=json.loads((D/"plan.json").read_text())
for n,h in old["runtime_hashes"].items():assert sha(D.parent/"r28-flex/build/bin"/n)==h
with (O/"plan.json").open("x") as f:json.dump({"rows":rows,"modes":{"0":"off","1":"observe","2":"reroute","3":"joint"},"input_sha256":sha(O/"inputs.txt"),"sidecar_sha256":sha(D/"ngram-shadow-sidecar-v1/manifest.json"),"limits":"Four exposed dev sources, fixed prefixes; diagnostic callback mutation, no free generation or deployment."},f,sort_keys=True,indent=2)
print("PLAN",sha(O/"plan.json"),"INPUT",sha(O/"inputs.txt"),flush=True)
PY
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
bash "$V/lease-step.sh" r32-ngram-shadow-hook-v1 gpu 25 --hold-akg-lock -- "$D/ngram-shadow-hook" "$M" "$S" "$O/inputs.txt" "$O/raw"
"$P" -I -B - "$O" <<'PY'
import pathlib as P,json,hashlib,sys,struct,numpy as np
O=P.Path(sys.argv[1]);p=json.loads((O/"plan.json").read_text());files={};out=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for i,r in enumerate(p["rows"]):
 v={};s=len(r["prompt_ids"]);k=len(r["prefix"])
 for m in range(4):
  f=O/"raw"/f"{i}-{m}.bin";files[str(f.relative_to(O))]=sha(f);b=f.read_bytes();assert struct.unpack_from("<5i",b)==(0x5233534c,120832,s,s+k,m)
  o=20;pos=0;a=[]
  while True:
   pp,=struct.unpack_from("<i",b,o);o+=4
   if pp==-1:break
   assert pp==pos+(min(32,s-pos) if pos<s else 1);pos=pp
   z=np.frombuffer(b,dtype="<f4",count=120832,offset=o).astype(np.float64);o+=120832*4
   assert np.isfinite(z).all()
   if s<=pos<s+k:a.append(z)
  assert pos==s+k and o==len(b) and len(a)==k;v[m]=a
 for j,t in enumerate(r["prefix"]):
  a=v[1][j];z={}
  for m in range(4):
   x=v[m][j];q=x-x.max();q=q-np.log(np.exp(q).sum())
   z[str(m)]={"nll":float(-q[t]),"top1":int(x.argmax()),"max_logit_delta_vs_observe":float(np.max(np.abs(x-a))),"rms_logit_delta_vs_observe":float(np.sqrt(np.mean((x-a)**2)))}
  out.append({"id":r["id"],"direction":r["direction"],"position":j,"modes":z})
summary={}
for m in range(4):
 a=[r["modes"][str(m)] for r in out];summary[str(m)]={"positions":len(a),"mean_nll":float(np.mean([r["nll"] for r in a])),"max_logit_delta":max(r["max_logit_delta_vs_observe"] for r in a),"argmax_changes_vs_observe":sum(r["top1"]!=out[i]["modes"]["1"]["top1"] for i,r in enumerate(a))}
assert len(files)==16
with (O/"result.json").open("x") as f:json.dump({"status":"ACTUAL_RUNTIME_SHADOW_SIDECAR_FIXED_PREFIX_FEASIBILITY","plan_sha256":sha(O/"plan.json"),"files":files,"summary":summary,"rows":out,"limits":p["limits"]+" Same-hook observe baseline isolates callback scheduling; backend write/readback verification; no task qualification."},f,indent=2,sort_keys=True)
print("RESULT",sha(O/"result.json"),json.dumps(summary),flush=True)
PY
echo SHADOW_HOOK_COMPLETE
