"""I14 source-only frozen new TRAIN witnesses; no native/dev or training mutation.
Four sources excluded from prior I01/I10/p0 panel. Reuse I13 binary/sidecars.
K128 on-hook routing is diagnostic; not an independent formal quality panel."""
import pathlib as P,json,hashlib,sys,importlib.util
import numpy as np
from tokenizers import Tokenizer
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";I=D/"i13-cross-layer-v1";J=D/"i12-expert-swap-v1";O=D/"i14-cross-layer-new-source-v1";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen"
s=importlib.util.spec_from_file_location("route",D/"i11-task-route.py");m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
assert m.sha(D/"i11-task-route.py")=="5c32f9831594c0822280b337bfefadf1ec89da86b65995ae1f8657c34fe5c633"
SPECS=[
 ("gemini-scale01-zh-my-000575","time","ကိုးနာရီ","ရှစ်နာရီ","c62896d6105f3fb359ef7f36a217b4f22fc993db8e03e9e5362a0810a7c117ea"),
 ("gemini-scale01-zh-my-001941","fraction","တစ်ဝက်","လေးပုံတစ်ပုံ","338be2a0afac695fb9c442816a8fde6bd1e30c07ae7a2c4726e9800bfb50135a"),
 ("gemini-scale01-my-zh-001233","time_control","五点半","六点半","51c4187e97f8104b0ac82f9c4dc909d58bc4c4a653ddc5fd523f2efd3b18abdb"),
 ("gemini-scale01-my-zh-001305","time_control","四点半","五点半","edd4b5cd513dcaba1a6107fe6c231217c67889d6b5fcb4e0a29d14296a6230a8")]
def prepare():
 old=m.rd(I/"result.json","e036a135fd827d7a7b3115b9e9f1b99a4024e2f9e36781de0908e2cb5dc7f147");assert old["witness_gate"] and old["interaction_gate"]
 p=m.rd(I/"plan.json",old["plan_sha256"])
 assert m.sha(F/"train-lineage.jsonl")=="81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018"
 assert m.sha(F/"dev-lineage.jsonl")=="d06c120da16c862c18c0a702c9e29cc390f5aee918f109af01d2fd323f5731f0"
 train={q["id"]:q for q in map(json.loads,(F/"train-lineage.jsonl").read_text().splitlines())}
 excl=set(q["id"] for q in map(json.loads,(F/"dev-lineage.jsonl").read_text().splitlines()))
 for f in (D/"i01-source-target-v1/train.jsonl",D/"i10-retention-source-v1/retain.jsonl"):
  excl.update(q["id"] for q in map(json.loads,f.read_text().splitlines()))
 excl.update(q["id"] for q in m.rd(D/"p0-risk-source-panel-v1/paired-result.json","b7e4db85cfb6976bc3d30667b8815754f40a0089b4d3658ec841af5853394e51")["rows"])
 tokfile=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json";assert m.sha(tokfile)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(tokfile))
 rows=[]
 for id,kind,a,b,h in SPECS:
  assert id not in excl;q=train[id];assert q["source_sha256"]==h and q["target"].count(a)==1
  correct=q["target"];wrong=correct.replace(a,b,1);aa=tok.encode(correct,add_special_tokens=False).ids;bb=tok.encode(wrong,add_special_tokens=False).ids
  assert tok.decode(aa)==correct and tok.decode(bb)==wrong
  n=next(i for i,(x,y) in enumerate(zip(aa,bb)) if x!=y)
  prompt=q["input_ids"][:q["response_start"]]+aa[:n];assert len(prompt)<512
  rows.append(dict(id=id,kind=kind,direction=q["direction"],source=q["source"],target=correct,contrast=wrong,source_sha256=h,prompt=prompt,correct=aa[n],wrong=bb[n]))
 O.mkdir(mode=0o700)
 with (O/"inputs.txt").open("x") as f:
  f.write("4\n")
  for q in rows:f.write(f'{len(q["prompt"])} {q["correct"]} {q["wrong"]}\n'+" ".join(map(str,q["prompt"]))+"\n")
 with (O/"teacher-inputs.txt").open("x") as f:
  f.write("4\n")
  for q in rows:f.write(f'{len(q["prompt"])} 1\n'+" ".join(map(str,q["prompt"]+[q["correct"]]))+"\n")
 print("PLAN",m.put(O/"plan.json",dict(rows=rows,input_sha256=m.sha(O/"inputs.txt"),teacher_input_sha256=m.sha(O/"teacher-inputs.txt"),prior_result_sha256=m.sha(I/"result.json"),expert40_sha256=p["expert40_sha256"],expert43_sha256=p["expert43_sha256"],binary_sha256=p["binary_sha256"],gates=p["gates"],limits="Four builder source-confirmed TRAIN contrast pairs selected before new inference; excluded exact IDs of I01/I10/p0/dev, not independent gold or all historical exposure exclusion. Reuse same interaction threshold; teacher observed positive margin and both deleted experts selected are required for target-mechanism replication.")),flush=True)
def analyze():
 p=m.rd(O/"plan.json");g=p["gates"];rows=[];files={}
 for i,q in enumerate(p["rows"]):
  logits={};rec={}
  for a in range(4):
   f=O/"raw"/f"{i}-{a}.json";b=f.with_suffix(".bin");files[str(f.relative_to(O))]=m.sha(f);files[str(b.relative_to(O))]=m.sha(b);r=m.rd(f);x=np.fromfile(b,dtype="<f4").astype(np.float64);assert len(x)==120832 and np.isfinite(x).all() and r["mode"]==a and [z["patches"] for z in r["layers"]]==[int(bool(a&1)),int(bool(a&2))]
   assert abs(r["margin"]-(x[q["correct"]]-x[q["wrong"]]))<1e-7 and r["argmax"]==int(x.argmax());rec[a]=r;logits[a]=x
  f=O/"teacher"/f"{i}-1.bin";files[str(f.relative_to(O))]=m.sha(f);_,t,ts=m.trace(f,len(q["prompt"]),len(q["prompt"])+1,128,1)[-1];teacher_margin=float(t[q["correct"]]-t[q["wrong"]]);routes={str(l):list(map(int,ts["ffn_moe_topk-"+str(l)])) for l in (40,43)}
  f=O/"off"/f"{i}-0.bin";files[str(f.relative_to(O))]=m.sha(f);_,off,_=m.trace(f,len(q["prompt"]),len(q["prompt"])+1,64,0)[-1]
  v=[rec[a]["margin"] for a in range(4)];d=[v[a]-v[0] for a in (1,2,3)];inter=d[2]-d[0]-d[1];om=float(off[q["correct"]]-off[q["wrong"]])
  kl=m.kl(off,logits[0]);obs=kl<=g["observer_kl_max"] and abs(v[0]-om)<=g["observer_margin_abs_max"] and int(off.argmax())==rec[0]["argmax"] and (v[0]>0)==(om>0)
  order=rec[1]["layers"][0]==rec[3]["layers"][0] and rec[0]["layers"][0]==rec[2]["layers"][0]
  target=i<2;mechanism=teacher_margin>0 and 114 in routes["40"] and 122 in routes["43"]
  gate=(mechanism and d[2]>=g["target_joint_gain_min"] and d[2]-max(d[:2])>=g["target_joint_over_best_single_min"] and inter>=g["target_interaction_min"]) if target else d[2]>=-g["control_max_drop"]
  rows.append(dict(id=q["id"],kind=q["kind"],target=target,teacher_margin=teacher_margin,teacher_routes=routes,mechanism_match=mechanism,off_margin=om,observer_kl=kl,observer_gate=obs,upstream_order_gate=order,margin_deltas=d,interaction=inter,joint_over_best_single=d[2]-max(d[:2]),gate=gate,modes=rec))
 out=dict(status="ACTUAL_I14_NEW_TRAIN_SOURCE_REPLICATION",plan_sha256=m.sha(O/"plan.json"),files=files,rows=rows,witness_gate=all(r["observer_gate"] and r["upstream_order_gate"] for r in rows),replication_gate=all(r["gate"] for r in rows),limits=p["limits"])
 print("RESULT",m.put(O/"result.json",out),json.dumps({k:out[k] for k in ("witness_gate","replication_gate","rows")}),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
