"""I36 freeze matched prospective role recovery inputs and pre-training Fusion panel."""
import pathlib as P,json,hashlib,unicodedata as U,collections,sys
from tokenizers import Tokenizer
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen";O=D/"i36-prospective-recovery-v1";RUN=R/"r32-i36-prospective-baseline-v1"
FIT={"000536","001137","001128","000641","000847","000926","000678","000012","000531"}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_bytes())
def lines(p,h=None):
 if h:assert sha(p)==h,str(p)
 return list(map(json.loads,p.read_text().splitlines()))
def dump(p,x):
 with p.open("x") as f:json.dump(x,f,sort_keys=True,ensure_ascii=False,allow_nan=False)
def grams(s):
 s="".join(c for c in U.normalize("NFKC",s).casefold() if not U.category(c).startswith(("P","Z","C")))
 return {s[i:i+3] for i in range(max(0,len(s)-2))} or {s}
def prepare():
 tr=lines(F/"train-lineage.jsonl","81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018")
 dev=lines(F/"dev-lineage.jsonl","d06c120da16c862c18c0a702c9e29cc390f5aee918f109af01d2fd323f5731f0")
 native=read(R/"r31-k64-small-v1/flores-zhmy200.json","2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63")["rows"]
 by={x["id"]:x for x in tr};assert len(by)==2000 and len(dev)==400 and len(native)==200
 c=read(D/"i34-prospective-supervision-v1/result.json","574a7d72ed900946664a8769d18beeec2745323d7eb7afea615602f2696742ec")
 pair=read(D/"i35-prospective-pairs-v1/result.json","2a85bcc692f9e222db4e6847fdb1d385d0a46e922db1c31952440b0fb0673932")
 for q in (c,pair):assert all(sha(R/n)==h for n,h in q["files"].items())
 panel=read(D/"i35-prospective-pairs-v1/panel.json","8dea4e1dcddecafcff339c1b0d0afbc1d8e40ce171eab5508492373f865f3e1e")
 cp={x["id"]:x for x in panel["rows"]}
 tp=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json"
 assert sha(tp)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(tp))
 hist={};pins={}
 for j in sorted(R.glob("r31-wave01-k128-b*/K128_Q4/runs.jsonl")):
  pins[str(j.relative_to(R))]=sha(j)
  for x in lines(j):
   if not x["repeat"]:assert x["id"] not in hist;hist[x["id"]]=(j.parent,x)
 assert len(hist)==4000
 j=R/"r32-i35-prospective-pairs-v1/teacher/runs.jsonl";pins[str(j.relative_to(R))]=sha(j)
 variants={x["id"]:(j.parent,x) for x in lines(j) if not x["repeat"]}
 def extract(item,prompt,target):
  f,x=item;f=f/x["request_directory"]
  for n,k in (("request.json","request_sha256"),("response.json","response_sha256"),("server.log","server_log_sha256")):assert sha(f/n)==x[k]
  a=read(f/"request.json");b=read(f/"response.json");ids=b["tokens"]
  assert a["prompt"]==prompt and b["content"].strip()==target.strip() and b["content"].strip()==x["text"].strip() and ids==x["raw_tokens"] and x["finish"]=="eos" and ids[-1]==120025
  assert tok.decode(ids[:-1],skip_special_tokens=False).strip()==target.strip() and len(prompt)+len(ids)<=512
  return ids
 protected=dev+native;prior=set();priorpins={}
 for j in sorted(R.glob("r32-*/**/runs.jsonl")):
  priorpins[str(j.relative_to(R))]=sha(j)
  for x in lines(j):
   i=x["id"].split(":")[0]
   if i in by:prior.add(i)
 prior_names=["i01-source-target-v1/calibration.json","i01-source-target-v1/development.json","i10-retention-source-v1/panel.json","p0-risk-source-panel-v1/panel.json","ngram-fusion-structure-v1/plan.json","ngram-shadow-direction-decode-v1/plan.json","ngram-fact-numeric-holdout-v1/plan.json","ngram-student-rollout-v1/plan.json","student-prefix-v1/panel.json","boundary-fact-probe-v1/panel.json","boundary-recovery-v2/plan.json","i03-task-path-v1/plan.json","i14-cross-layer-new-source-v1/plan.json","ffn-loop-actual-v1/plan.json","i25-source-screen-v1/panel.json","i32-speech-act-v1/panel.json","i33-speech-act-transfer-v1/panel.json"]
 for n in prior_names:
  p=D/n;priorpins[n]=sha(p);protected+=read(p)["rows"]
 p=D/"i01-source-target-v1/train.jsonl";priorpins[str(p.relative_to(D))]=sha(p);protected+=lines(p,"255a56d11b1bee44b7fc015d682db530cd6e292f14f11a801cf706194b737472")
 blocked={x.get(k) for x in protected for k in ("id","article","source_id","group") if x.get(k)}|prior
 # I35 candidates deliberately already observed as teacher data; do not use their held/uncertain pairs as fit.
 pg=[grams(x["source"]) for x in protected if x.get("source")]
 def near(s,gs):
  g=grams(s);return max((len(g&q)/max(1,len(g|q)) for q in gs),default=0)
 pairs=[];held=[];fitbase=set();evalrows=[]
 for x in pair["rows"]:
  i=x["id"];r=by[i];key=i.rsplit("-",1)[1]
  if key not in FIT and x["split"]!="hold":continue
  op=r["input_ids"][:r["response_start"]];np=cp[i+":contrast"]["prompt_ids"]
  entry=dict(id=i,source_sha256=r["source_sha256"],split=x["split"],variants=[])
  for suffix,src,role,prompt,target,raw in (("original",x["source"],x["original_role"],op,x["original_teacher_text"],hist[i]),("contrast",x["contrast"],x["contrast_role"],np,x["contrast_teacher_text"],variants[i+":contrast"])):
   ids=extract(raw,prompt,target);n=near(src,pg)
   entry["variants"].append(dict(id=i+":"+suffix,source=src,role=role,prompt_ids=prompt,target_ids=ids,target=target,near_protected=n))
   evalrows.append(dict(id=i+":"+suffix,direction="my-zh",source=src,prompt_ids=prompt,reference=target,split=x["split"]))
  if x["split"]=="fit":
   assert key in FIT and i not in blocked-prior and all(v["near_protected"]<.8 for v in entry["variants"]),(i,entry["variants"])
   pairs.append(entry);fitbase.add(i)
  else:held.append(entry)
 assert len(pairs)==9 and len(held)==4
 # Preserve all I35 bases, including rejected ones, from replay. Exclude historical panels and exact/near duplicates.
 blocked|={x["id"] for x in pair["rows"]};pg += [grams(s) for x in pair["rows"] for s in (x["source"],x["contrast"])]
 pg += [grams(by[i]["source"]) for i in prior]
 replay=[]
 for direction in ("zh-my","my-zh"):
  pool=sorted((r for r in tr if r["direction"]==direction),key=lambda r:hashlib.sha256(("I36-replay-v1:"+r["source_sha256"]).encode()).hexdigest())
  domain=collections.Counter()
  for r in pool:
   i=r["id"];n=near(r["source"],pg)
   if i in blocked or r["article"] in blocked or n>=.8 or domain[r["domain"]]>=3:continue
   if r["teacher"]=="k128" or not 0<r["response_start"]<len(r["input_ids"])<=384 or r["input_ids"][-1]!=120025:continue
   assert hashlib.sha256(r["source"].encode()).hexdigest()==r["source_sha256"] and hashlib.sha256(r["target"].encode()).hexdigest()==r["target_sha256"]
   replay.append(dict(id=i,direction=direction,source=r["source"],source_sha256=r["source_sha256"],target=r["target"],input_ids=r["input_ids"],response_start=r["response_start"],domain=r["domain"],teacher=r["teacher"],near_protected=n))
   pg.append(grams(r["source"]));blocked.add(i);domain[r["domain"]]+=1
   if sum(domain.values())==9:break
  assert sum(domain.values())==9
 assert len(replay)==18
 for r in replay:evalrows.append(dict(id=r["id"],direction=r["direction"],source=r["source"],prompt_ids=r["input_ids"][:r["response_start"]],reference=r["target"],split="replay"))
 # Fit vs hold near check (counterparts within pair deliberately similar).
 for p in pairs:
  assert all(near(v["source"],[grams(w["source"]) for q in held for w in q["variants"]])<.8 for v in p["variants"])
 schedule=[dict(pair=p["id"],zh_my=replay[i]["id"],my_zh=replay[i+9]["id"]) for i,p in enumerate(pairs)]
 O.mkdir(mode=0o700)
 dump(O/"train.json",dict(status="I36_CANDIDATE_INPUTS_NOT_OPTIMIZER_ADMITTED",fit=pairs,hold=held,replay=replay,schedule=schedule,seed=127,lr=5e-5,steps=9,ce_weights=[.125,.125,.5,.25],auxiliary_weight=.25,prior_pins=priorpins,teacher_pins=pins,limits="Same targets and optimizer schedule; held pairs and native/dev not training. New replay from frozen externally screened TRAIN targets; baseline review required. Source-conditioned crossed likelihood; no first-token weighting. Treatment extra forward/backward compute explicitly separate. Near check scoped to listed panels, not independent formal release protection."))
 dump(O/"panel.json",dict(rows=evalrows,status="I36_PRETRAIN_FUSION_BASELINE"))
 old=read(D/"i32-speech-act-v1/eval-plan.json")
 old["models"]=[old["models"][0]];assert old["models"][0]["sha256"]=="a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
 old.update(run_root=str(RUN),panel=str(O/"panel.json"),panel_sha256=sha(O/"panel.json"),rows=len(evalrows),max_requests=len(evalrows)+2,note="I36 natural pretraining baseline; fit/hold/replay")
 dump(O/"eval-plan.json",old)
 print("I36_PREPARED",sha(O/"train.json"),sha(O/"panel.json"),sha(O/"eval-plan.json"),len(evalrows),flush=True)
if __name__=="__main__":prepare()
