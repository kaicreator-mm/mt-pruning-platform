"""Prepare bounded I25 matched CE vs CE+first-decision pilot; no optimizer updates."""
import pathlib as P,hashlib,json,struct,sys
import numpy as np
from tokenizers import Tokenizer
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";C=D/"i25-context-v1";O=D/"i25-matched-first-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p,h):assert sha(p)==h,str(p);return json.loads(p.read_text())
def dump(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
def main():
 assert not O.exists()
 res=load(C/"result.json","c1ad9d4225760c6bbd11343f70b43b0d9616973f1060b5472431ecf2a54bdd49")
 plan=load(C/"plan.json","4b268dcddd1d4cb6b360cf3c6a21e5c2381cea9b00a6aadb70100ec486834a9e")
 panel=load(D/"i25-source-screen-v1/panel.json","c0636200e680cf618cd13024cfc9b641065b61ee226853e64ee7573213a555d0")
 routing=P.Path(sys.argv[1]);assert sha(routing)==sys.argv[2]
 routes=json.loads(routing.read_text());assert routes["source_result_sha256"]==sha(C/"result.json")
 by={r["id"]:r for r in panel["rows"]};rt={r["id"]:r for r in routes["rows"]}
 tp=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json"
 assert sha(tp)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(tp))
 hist={}
 for i in range(1,11):
  f=R/f"r31-wave01-k128-b{i:02d}/K128_Q4/runs.jsonl"
  for r in map(json.loads,f.read_text().splitlines()):
   if not r["repeat"]:hist[r["id"]]=(f.parent,r)
 assert len(hist)==4000
 rows=[];soft={};files={}
 for i,x in enumerate(res["rows"]):
  id=x["id"];a,b=plan["rows"][i*2:i*2+2];p=by[id];route=rt[id];f,r=hist[id];w=f/r["request_directory"]
  if route["route"]=="HOLD_GREEDY_WITNESS":
   assert not x["arms"]["fusion"]["original_wrong_is_argmax"];continue
  assert x["arms"]["fusion"]["original_wrong_is_argmax"] and route["fusion_witness"]
  assert a["id"]==b["id"]==id and a["prompt"]==b["prompt"] and a["forced"][0]!=b["forced"][0]
  assert hashlib.sha256(p["source"].encode()).hexdigest()==p["source_sha256"]
  for n,k in (("request.json","request_sha256"),("response.json","response_sha256"),("server.log","server_log_sha256")):assert sha(w/n)==r[k]
  req=json.loads((w/"request.json").read_text());resp=json.loads((w/"response.json").read_text())
  assert r["model_sha256"]=="5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619" and r["response_sha256"]==route["historical"]["historical_teacher_response_sha256"]
  assert req["prompt"]==p["prompt_ids"] and a["prompt"][:len(req["prompt"])]==req["prompt"]
  assert resp["content"]==r["text"]==route["historical"]["historical_teacher"] and resp["tokens"]==r["raw_tokens"] and resp["stop_type"]=="eos" and not resp["truncated"]
  ids=resp["tokens"];assert ids[-1]==120025 and tok.decode(ids[:-1],skip_special_tokens=False)==resp["content"]
  ce=req["prompt"]+ids;assert 0<len(ce)<=512 and len(ids)>1
  mode=route["route"];target=a["forced"][0];wrong=b["forced"][0]
  assert mode in ("TEACHER_SOFT_FIRST","SOURCE_HARD_FIRST_NO_TEACHER_ERROR_CLAIM")
  if mode=="TEACHER_SOFT_FIRST":
   rel=f"teacher/{2*i}-0.bin";f=C/rel;assert sha(f)==res["files"][rel]
   n=len(a["prompt"]);k=len(a["forced"]);z=None;digest=hashlib.sha256()
   with f.open("rb") as h:
    assert h.read(24)==struct.pack("<6i",0x52333231,120832,n,n+k,128,0)
    pos=0
    while pos<n+k:
     c=min(32,n-pos) if pos<n else 1
     assert h.read(12)==struct.pack("<3i",pos,c,0)
     pos+=c;raw=h.read(120832*4);assert len(raw)==120832*4
     if pos<=n:digest.update(raw)
     if pos==n:z=np.frombuffer(raw,dtype="<f4").copy()
    assert h.read(4)==struct.pack("<i",-1) and h.read(1)==b""
   assert z is not None and np.isfinite(z).all() and int(z.argmax())==target
   assert digest.hexdigest()==x["arms"]["teacher"]["reference"]["prefix_logits_sha256"] and x["arms"]["teacher"]["reference"]["first_rank"]==1
   zz=z.astype(np.float64);zz-=zz.max();lp=zz-np.log(np.exp(zz).sum())
   assert abs(float(lp[target])-x["arms"]["teacher"]["reference"]["first"])<1e-8
   soft[id]=z
  rows.append(dict(id=id,direction=p["direction"],source=p["source"],source_sha256=p["source_sha256"],canonical_target=resp["content"],canonical_target_sha256=hashlib.sha256(resp["content"].encode()).hexdigest(),canonical_teacher_response_sha256=r["response_sha256"],input_ids=ce,response_start=len(req["prompt"]),student_prompt_ids=a["prompt"],reference_span_ids=a["forced"],wrong_span_ids=b["forced"],first_target=target,first_wrong=wrong,mode=mode,teacher_first_rank=x["arms"]["teacher"]["reference"]["first_rank"],deployed_first_delta=x["arms"]["fusion"]["delta"]["first"]))
 assert len(rows)==7 and len(soft)==3 and len({r["id"] for r in rows})==7
 dirs={d:[r["id"] for r in rows if r["direction"]==d] for d in ("zh-my","my-zh")}
 assert list(map(len,dirs.values()))==[3,4]
 schedule=[]
 for epoch in range(2):
  for j in range(4):schedule.append([dirs["zh-my"][(j+epoch)%3],dirs["my-zh"][j]])
 # Prior I24 errors are held out from this pilot; not independent historical gold.
 # Existing nine I25 local-retain rows, I10 protection, native200/dev16 remain protected.
 ids={r["id"] for r in rows}
 assert not ids.intersection({"gemini-scale01-zh-my-000787","gemini-scale01-zh-my-001546","gemini-scale01-zh-my-001370","gemini-scale01-my-zh-001643"})
 O.mkdir(mode=0o700)
 for id,z in soft.items():
  p=O/(id+".f32");p.write_bytes(z.astype("<f4").tobytes());files[p.name]=sha(p)
 dump(O/"train.json",dict(status="SCOPED_MATCHED_FIRST_PILOT_INPUTS_NOT_OPTIMIZER_ADMITTED",rows=rows,schedule=schedule,steps=8,seed=127,lr=5e-5,auxiliary_weight=.25,soft_logit_sha256=files,source_result_sha256=sha(C/"result.json"),routing_sha256=sha(routing),control="CE on identical canonical teacher outputs; treatment adds first-decision KL for three qualified teacher rows or source-correct first-token CE for four rows. No erroneous suffix supervision. Both arms balanced direction per step, same initialization/order/lr/clip. Held-out I24 and nine I25 retention candidates are evaluation only; native200/dev16 unchanged."))
 print("I25_MATCHED_INPUTS",sha(O/"train.json"),len(rows),len(soft),len(schedule),max(len(r["input_ids"]) for r in rows),max(len(r["student_prompt_ids"]) for r in rows),flush=True)
if __name__=="__main__":main()
