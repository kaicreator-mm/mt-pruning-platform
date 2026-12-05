#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; V=$R/r32-capability-recovery-v1; D=$R/r32-capability-recovery-v2
T=$R/r30-fast-teacher-v1/k128-q4_k_m.gguf; S=$R/r30-k64-distill-v2/mp/robust64-q4mp.gguf
PY=$HOME/miniconda3/envs/mt-pruning/bin/python
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
umask 077
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check a6b6ef4ab72b148ff39bb716923fb8a5cfa36c5531339146b0fc6aa925753dfb "$V/plan.json"
check ded19e978dd1cc260b70f04796a8e41edd66b3fc720632118b5656c9f0832baa "$V/capture-complete.json"
check 2081e80ce5aae626661e3e5b34b9d368861aab5721b2471499c13ca9ccb7ef20 "$V/inputs.txt"
check 1deb73ef6920b24adc880646417848c30e50ae865ae0bb3a815fa572aec916d4 "$V/probe"
check 5e99c883f201e47075fff880a8a80b00789d12f34b9e616897e77fefb5f43563 "$D/capture-wave.cpp"
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
check 5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619 "$T"
check de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d "$S"
"$PY" -I -B - "$R" "$V" "$D" <<'PY'
import pathlib as P,json,sys,hashlib,unicodedata as U,collections as C
R,V,D=map(P.Path,sys.argv[1:]);read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();rows=lambda p:list(map(json.loads,p.open()))
l=read(P.Path.home()/".cache/v100-shared-lease/lease.json");assert l["project"]=="mt-pruning-platform" and l["batch"]==l["unit"]=="r32-calibration-wave-v2" and l["kind"]=="gpu"
old=read(V/"plan.json")
for n,h in old["runtime_hashes"].items():assert sha(R/"r28-flex/build/bin"/n)==h
c=R/"run-d01b-r19/corpus/corpus.jsonl";b=R/"run-d01b-r19/baseline/records.jsonl";p=R/"r31-k64-small-v1/flores-zhmy200.json"
assert sha(c)==old["corpus_sha256"] and sha(b)==old["baseline_sha256"] and sha(p)=="2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63"
cs=rows(c);bs={r["id"]:r for r in rows(b)[1:]};norm=lambda s:"".join(x for x in U.normalize("NFKC",s).casefold() if not x.isspace() and not U.category(x).startswith("P"))
protected={norm(r[k]) for r in read(p)["rows"]+[r for r in cs if r["split"]!="calibration"] for k in ("source","reference")}
allrows=[]
for r in cs:
 if r["split"]!="calibration" or r["direction"] not in ("zh-my","my-zh"):continue
 t=bs[r["id"]];ids=r["prompt_ids"];prefix=t["tokens"][:8]
 assert r["flores_split"]=="dev" and norm(r["source"]) not in protected and norm(r["reference"]) not in protected
 assert t["finish"]=="eos" and t["direction"]==r["direction"] and 0<len(ids)<=504 and len(prefix)==8
 assert all(type(x)==int and 0<=x<120832 for x in ids+prefix)
 allrows.append(dict(id=r["id"],direction=r["direction"],split="calibration",prompt_ids=ids,prefix=prefix))
assert C.Counter(x["direction"] for x in allrows)=={"zh-my":24,"my-zh":24}
oldrows={x["id"]:x for x in old["rows"]}
for x in allrows:
 if x["id"] in oldrows:assert x["prompt_ids"]==oldrows[x["id"]]["prompt_ids"] and x["prefix"]==oldrows[x["id"]]["prefix"]
wave=[r for r in allrows if r["id"] not in oldrows];assert len(wave)==46
with (D/"inputs.txt").open("x") as f:
 f.write(str(len(wave))+"\n")
 for x in wave:f.write(f'{len(x["prompt_ids"])} 8\n'+" ".join(map(str,x["prompt_ids"]+x["prefix"]))+"\n")
plan={"status":"CALIBRATION_ONLY_NOT_TRAINING","models":old["models"],"runtime_hashes":old["runtime_hashes"],"source_plan_sha256":sha(V/"plan.json"),"source_capture_sha256":sha(V/"capture-complete.json"),"input_sha256":sha(D/"inputs.txt"),"corpus_sha256":sha(c),"baseline_sha256":sha(b),"native200_sha256":sha(p),"rows":wave,"reused_two_ids":list(oldrows),"repeat_policy":{"no_observer_all_argmax_equal":True,"max_full_kl":0.005,"purpose":"bounded engineering repeat gate, not formal quality criterion"},"limits":"48 historical calibration examples; 46 new matched traces; first eight frozen teacher tokens; exact normalized text exclusion, no claim of semantic near-dedup; Q4 vs MP confound remains; both observation modes kept distinct"}
with (D/"plan.json").open("x") as f:json.dump(plan,f,ensure_ascii=False,sort_keys=True,indent=2)
print("WAVE_PLAN",sha(D/"plan.json"),flush=True)
PY
echo REPEAT_TEACHER_BEGIN
"$V/probe" "$T" 128 "$V/inputs.txt" "$D/repeat-teacher" >"$D/repeat-teacher.log" 2>&1
echo REPEAT_STUDENT_BEGIN
"$V/probe" "$S" 64 "$V/inputs.txt" "$D/repeat-student" >"$D/repeat-student.log" 2>&1
"$PY" -I -B - "$V" "$D" <<'PY'
import pathlib as P,json,sys,hashlib,struct,numpy as np
V,D=map(P.Path,sys.argv[1:]);read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
c=read(V/"capture-complete.json");p=read(V/"plan.json")
def trace(f):
 b=f.read_bytes();magic,nv,prompt,total,width,on=struct.unpack_from("<6i",b);assert magic==0x52333231 and nv==120832 and on in (0,1)
 o=24;pos=0;out=[]
 while True:
  start=struct.unpack_from("<i",b,o)[0];o+=4
  if start==-1:break
  n,nt=struct.unpack_from("<2i",b,o);o+=8;assert start==pos and n==(min(32,prompt-pos) if pos<prompt else 1) and nt==(378 if on else 0)
  x=np.frombuffer(b,dtype="<f4",count=nv,offset=o).astype(np.float64);o+=nv*4;assert np.isfinite(x).all();out.append(x)
  for _ in range(nt):
   sz=struct.unpack_from("<i",b,o)[0];o+=4+sz;k=struct.unpack_from("<i",b,o)[0];o+=4+k*4
  pos+=n
 assert pos==total and o==len(b)
 return out
def lse(x):
 m=x.max();return m+np.log(np.exp(x-m).sum())
results=[];files={}
for model in ("teacher","student"):
 for i in range(2):
  for on in (0,1):
   name=f"{i}-{on}.bin";a=V/model/name;b=D/("repeat-"+model)/name
   assert sha(a)==c["files"][model+"/"+name]["sha256"];x,y=trace(a),trace(b);assert len(x)==len(y)
   files[str(b.relative_to(D))]={"sha256":sha(b),"bytes":b.stat().st_size}
   for j,(t,s) in enumerate(zip(x,y)):
    lt=t-lse(t);ls=s-lse(s);results.append(dict(model=model,sample=p["rows"][i]["id"],observer=on,step=j,exact=bool(np.array_equal(t,s)),argmax_equal=bool(t.argmax()==s.argmax()),max_abs=float(np.abs(t-s).max()),kl=float(np.sum(np.exp(lt)*(lt-ls)))))
off=[x for x in results if not x["observer"]];gate=all(x["argmax_equal"] and x["kl"]<=.005 for x in off)
summary={"status":"PASS_NO_OBSERVER_REPEAT_GATE" if gate else "HOLD_NO_OBSERVER_REPEAT","files":files,"policy":read(D/"plan.json")["repeat_policy"],"comparisons":results}
with (D/"repeat-result.json").open("x") as f:json.dump(summary,f,indent=2)
print("REPEAT_RESULT",sha(D/"repeat-result.json"),summary["status"],flush=True)
for model in ("teacher","student"):
 for on in (0,1):
  rr=[x for x in results if x["model"]==model and x["observer"]==on];print("REPEAT",model,on,len(rr),sum(x["exact"] for x in rr),sum(x["argmax_equal"] for x in rr),max(x["kl"] for x in rr),max(x["max_abs"] for x in rr),flush=True)
assert gate,"repeat gate failed; stop wave"
PY
echo WAVE_TEACHER_BEGIN
"$D/capture-wave" "$T" 128 "$D/inputs.txt" "$D/teacher" both >"$D/teacher.log" 2>&1
echo WAVE_STUDENT_BEGIN
"$D/capture-wave" "$S" 64 "$D/inputs.txt" "$D/student" both >"$D/student.log" 2>&1
"$PY" -I -B - "$D" <<'PY'
import pathlib as P,json,hashlib,sys
D=P.Path(sys.argv[1]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();files={str(p.relative_to(D)):{"bytes":p.stat().st_size,"sha256":sha(p)} for n in ("teacher","student") for p in sorted((D/n).glob("*.bin"))};assert len(files)==184
with (D/"capture-complete.json").open("x") as f:json.dump({"status":"CALIBRATION_CAPTURE_COMPLETE_ANALYSIS_PENDING","plan_sha256":sha(D/"plan.json"),"repeat_sha256":sha(D/"repeat-result.json"),"files":files},f,indent=2)
print("WAVE_COMPLETE",sha(D/"capture-complete.json"),flush=True)
PY
