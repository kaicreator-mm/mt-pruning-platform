"""I44 v2: cancel identical shared-prefix events before absolute-mass ranking.
I45 prepare: preserve I43 incremental decode schedule at first distinct token."""
import pathlib as P,json,hashlib,math
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";I=D/"i43-semantic-span-source-v1";J=D/"i44-semantic-decision-v1";O=D/"i45-semantic-propagation-v1"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p,h):
 assert sha(p)==h,str(p);return json.loads(p.read_bytes())
def put(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
 return sha(p)
def collapse(events,z):
 by={(e["label"],e["offset"]):e for e in events};assert len(by)==len(events)
 out=[];cancelled=0
 for j in sorted({e["offset"] for e in events if e["offset"]<=z}):
  a,b=by["correct",j],by["contrast",j]
  delta=math.fsum([a["signed_interaction"],b["signed_interaction"]])
  if j<z:
   assert a["token"]==b["token"] and abs(delta)<1e-9
   cancelled+=1
  else:
   assert a["token"]!=b["token"]
   out.append(dict(kind="paired_distinct_margin",offset=j,signed_interaction=delta,tokens=[a["token"],b["token"]]))
 for e in events:
  if e["offset"]>z:out.append(dict(**e,kind="post_divergence_same_path"))
 assert math.isclose(math.fsum(e["signed_interaction"] for e in out),math.fsum(e["signed_interaction"] for e in events),abs_tol=1e-8)
 ranked=sorted(out,key=lambda e:-abs(e["signed_interaction"]));norm=math.fsum(abs(e["signed_interaction"]) for e in ranked)
 return dict(cancelled_shared_positions=cancelled,absolute_mass=norm,top3_absolute_share=math.fsum(abs(e["signed_interaction"]) for e in ranked[:3])/max(norm,1e-30),top_events=ranked[:5],net=math.fsum(e["signed_interaction"] for e in ranked))
def main():
 p=rd(I/"plan.json","e944310526a7f902beb27520d622e4ff3ec28f7dece337f6b2fbadc834898142")
 r=rd(I/"result.json","a5091b0bc216dc007f2e1202f0b3a7572e5c7c53b50dd42e9e498a6432face91")
 j=rd(J/"result.json","cef9ea14fd5ecf3dabc4f6e2b55891456d83237c2dc92b8d1c84c50de8c10af3")
 assert len(j["rows"])==4 and j["source_result_sha256"]==sha(I/"result.json")
 rows=[];witnesses=[]
 for i,x in enumerate(j["rows"]):
  z=x["first_distinct_offset"];a={}
  for arm,v in x["arms"].items():
   a[arm]=collapse(v["events"],z)
   assert math.isclose(a[arm]["net"],v["local_interaction"],abs_tol=1e-8)
   assert math.isclose(a[arm]["top_events"][0]["signed_interaction"],v["first_distinct_interaction"],abs_tol=1e-8) or any(e["kind"]=="paired_distinct_margin" for e in a[arm]["top_events"]) or len(v["events"])>5
  rows.append(dict(id=x["id"],role=x["role"],first_distinct_offset=z,arms=a))
  for k,variant in enumerate(("context","paraphrase")):
   idx=4*i+2*k;u,v=p["rows"][idx:idx+2]
   assert u["id"]==v["id"]==x["id"] and u["variant"]==v["variant"]==variant
   assert u["label"]=="correct" and v["label"]=="contrast" and u["prompt"]==v["prompt"] and u["forced"][:z]==v["forced"][:z] and u["forced"][z]!=v["forced"][z]
   # Original prefill length, then exact single-token teacher-forced steps.
   # Do not merge shared forced prefix into a new prefill batch.
   witness=dict(id=x["id"],role=x["role"],variant=variant,prompt=u["prompt"],forced=u["forced"][:z+1],correct=u["forced"][z],contrast=v["forced"][z],old_row=idx,old_forced_count=len(u["forced"]),decision_pos=len(u["prompt"])+z,expected_margins={m:x["arms"][m]["first_distinct_margin"][k] for m in x["arms"]})
   witnesses.append(witness)
 O.mkdir(mode=0o700)
 with (O/"inputs.txt").open("x") as f:
  f.write("8\n")
  for q in witnesses:f.write(f'{len(q["prompt"])} {len(q["forced"])}\n'+" ".join(map(str,q["prompt"]+q["forced"]))+"\n")
 h=put(O/"plan.json",dict(status="I45_EXACT_INCREMENTAL_SEMANTIC_PREFIX_PLAN",i44_result_sha256=sha(J/"result.json"),source_result_sha256=sha(I/"result.json"),rows=rows,witnesses=witnesses,inputs_sha256=sha(O/"inputs.txt"),limits="Observe exact first distinct forced decision, not natural full generation. Cross-source target prefix fixed, positions may differ due to source tokenization. Shared prefix events cancelled before absolute mass, distinct alternatives combined. Layer state changes are observational, not causal or attention attribution."))
 print("PLAN",h,sha(O/"inputs.txt"),flush=True)
 for x in rows:print(json.dumps(dict(id=x["id"],arms={k:{n:v[n] for n in ("cancelled_shared_positions","absolute_mass","top3_absolute_share","net")} for k,v in x["arms"].items()}),ensure_ascii=False),flush=True)
if __name__=="__main__":main()
