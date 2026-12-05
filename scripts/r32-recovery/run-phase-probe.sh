#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; A=$D/first-response-adapter-v1; E=$R/r32-matched-pilot-native200-v1; V=$R/r30-k64-distill-v2
S=$V/mp/robust64-q4mp.gguf; PY=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check fd29f7b7efd3e7b2b793dd454bc5eb22613ae9f27259a3f609b125cb893f1fce "$A/plan.json"
check 7e8cc69f16812d6f484a01a208c6ba20223a219c2bd41bdf1cabc779c634d3f7 "$A/layer9-first-response.gguf"
check 499ebf3109f8bec87bbbbc1fc701e74627781e2d9413f11b3d37a0c32b02b246 "$A/inputs.txt"
check 902bbe79c2eae3edafab87dbff038c78bde0bc2fdc5c2f8f62aaf290d167375e "$A/phase-probe.cpp"
check 21eca3a10ec5f1dcf92a678a481ba426c643e16da6d97bcc487af732c4ff19c6 "$A/phase-probe"
check de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d "$S"
"$PY" -I -B - "$R" "$D" "$E" <<'PY'
import pathlib as P,json,hashlib,sys
R,D,E=map(P.Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();read=lambda p:json.loads(p.read_text())
l=read(P.Path.home()/".cache/v100-shared-lease/lease.json");assert l["project"]=="mt-pruning-platform" and l["batch"]==l["unit"]=="r32-first-response-probe-v1" and l["kind"]=="gpu"
p=D/"matched-pilot-v1/eval-plan.json";assert sha(p)=="2a0ff66f1ad4f5c91b7336a034b9ce069a7011939bdbe28a5e8f4bd807b52d29"
c=read(E/"complete.json");assert sha(E/"result.json")==c["result_sha256"]
for n,h in read(D/"plan.json")["runtime_hashes"].items():assert sha(R/"r28-flex/build/bin"/n)==h
PY
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
"$A/phase-probe" "$S" "$A/layer9-first-response.gguf" "$A/inputs.txt" "$A/native" >"$A/native.log" 2>&1
"$PY" -I -B - "$A" "$D" <<'PY'
import pathlib as P,json,hashlib,sys,struct,numpy as np
A,D=map(P.Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();read=lambda p:json.loads(p.read_text())
p=read(A/"plan.json");q=read(D/"plan.json");c=read(D/"capture-complete.json");ids={r["id"]:i for i,r in enumerate(q["rows"])}
files={};rows=[]
def parse(f,arm,r):
 b=f.read_bytes();s=len(r["prompt_ids"]);assert struct.unpack_from("<4i",b)==(0x52333241,arm,s,120832)
 o=16;z=[]
 for i in range(9):
  pos=struct.unpack_from("<i",b,o)[0];o+=4;assert pos==s-1+i
  x=np.frombuffer(b,dtype="<f4",count=120832,offset=o).astype(np.float64);o+=120832*4;assert np.isfinite(x).all();z.append(x)
 assert struct.unpack_from("<i",b,o)[0]==-1 and o+4==len(b)
 return z
def teacher(r):
 name=f'teacher/{ids[r["id"]]}-0.bin';f=D/name;b=f.read_bytes();assert sha(f)==c["files"][name]["sha256"];s=len(r["prompt_ids"]);assert struct.unpack_from("<6i",b)==(0x52333231,120832,s,s+8,128,0)
 o=24;pos=0;z=[]
 while True:
  start=struct.unpack_from("<i",b,o)[0];o+=4
  if start==-1:break
  n,nt=struct.unpack_from("<2i",b,o);o+=8;assert start==pos and nt==0;pos+=n
  x=np.frombuffer(b,dtype="<f4",count=120832,offset=o).astype(np.float64);o+=120832*4
  if pos>=s:z.append(x)
 assert len(z)==9 and pos==s+8 and o==len(b);return z
def lp(x):
 m=x.max();return x-(m+np.log(np.exp(x-m).sum()))
for i,r in enumerate(p["probe_rows"]):
 ts=[]
 for arm in range(3):
  f=A/"native"/f"{i}-{arm}.bin";ts.append(parse(f,arm,r));files[f.name]={"sha256":sha(f),"bytes":f.stat().st_size}
 for j,(base,zero,active,t) in enumerate(zip(*ts,teacher(r))):
  assert np.array_equal(base,zero),"zero path differs"
  a,b,h=lp(base),lp(active),lp(t);prob=np.exp(h)
  z=dict(id=r["id"],direction=r["direction"],step=j,zero_exact=True,active_max_abs=float(np.max(np.abs(base-active))),baseline_teacher_kl=float(np.sum(prob*(h-a))),active_teacher_kl=float(np.sum(prob*(h-b))),baseline_argmax=int(base.argmax()),active_argmax=int(active.argmax()),teacher_argmax=int(t.argmax()))
  if j<8:z.update(target=int(r["prefix"][j]),base_target_logp=float(a[r["prefix"][j]]),active_target_logp=float(b[r["prefix"][j]]))
  rows.append(z)
assert len(files)==12 and len(rows)==36 and any(r["active_max_abs"]>0 for r in rows if r["step"]==0)
result={"status":"NATIVE_PHASE_SWITCH_FIXED_PREFIX_DIAGNOSTIC","plan_sha256":sha(A/"plan.json"),"files":files,"rows":rows,"limits":"4 historical fit-disjoint calibration prompts, matched split prefill baseline/zero/active, only last prompt token activated, forced 8 historical prefix tokens. Teacher raw chunking differs, Q4 vs MP. KV position preserved, downstream change expected. Not free-generation or quality qualification."}
f=A/"native-result.json"
with f.open("x") as h:json.dump(result,h,indent=2,allow_nan=False)
print("PHASE_PROBE_COMPLETE",sha(f),flush=True)
PY
