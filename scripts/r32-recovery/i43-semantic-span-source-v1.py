"""I43 source-grounded local phrase paths, crossed source forms.
Fixed identical candidate tails per source pair isolate source-conditioned
preference; no claim of semantic truth from sequence likelihood."""
import pathlib as P,sys,json,hashlib,importlib.util,struct
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";I=D/"i38-lexical-paraphrase-v1";U=R/"r32-i38-lexical-paraphrase-v1";O=D/"i43-semantic-span-source-v1"
MODELS={"teacher":("5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619",128),"fusion":("a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170",64)}
# Native actual wording is retained outside exactly one local edit.
# First two are recovery targets, third collateral regression, fourth retention.
# Correct/contrast refer ONLY to the indicated local fact, not full translation.
CASES=[
 ("000128","recovery","context","ပြန်လည်ရောင်းချရန်","ကုန်ပစ္စည်းပြန်လည်ပေးပို့ရန်",False),
 ("000141","recovery","context","ပြန်လည်ပစ်ချမှုနှုန်း","ပစ္စည်းပြန်အပ်မှုနှုန်း",False),
 ("000035","regression","paraphrase","ငွေမချေးမီ","ငွေမချေမီ",False),
 ("000329","retained","context","ကုန်သွယ်ရေးငွေတောင်းခံလွှာ","ကုန်သွယ်ရေးငွေချေးလက်မှတ်",True)]
def mod(name,path,h):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);assert m.sha(path)==h;return m
m=mod("paired",D/"i36_paired_analysis.py","4542748abfbf7d91bfc7f631dbb43dada24b700a7896840bf87cd6650b6ea888")
def prepare():
 from tokenizers import Tokenizer
 t=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json";assert m.sha(t)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(t))
 old=m.read(I/"result.json","2b5dd75d521a57cba45937a0dca63d9b812881eba619a78ff328ef413a12a553")
 panel=m.read(I/"panel.json","e2b18dcadbdcefc36034abaf62dbcfd477c7ba6da033546a9b3f792cfaf0c78d")["rows"];by={r["id"]:r for r in panel};files={}
 z=m.load_arm(U,"fusion",panel,MODELS["fusion"][0],files);assert len(files)==39 and all(old["files"][k]==v for k,v in files.items())
 rows=[];cases=[]
 for suffix,role,base,frm,to,natural_correct in CASES:
  i="gemini-scale01-zh-my-"+suffix;rec=z[i+":"+base][0];text=rec["text"];assert rec["finish"]=="eos" and text.count(frm)==1
  raw=list(rec["raw_tokens"]);assert raw[-1]==120025;raw=raw[:-1];assert tok.decode(raw)==text
  alt=text.replace(frm,to);alt_ids=tok.encode(alt,add_special_tokens=False).ids;assert tok.decode(alt_ids)==alt
  n=next((j for j,(a,b) in enumerate(zip(raw,alt_ids)) if a!=b),min(len(raw),len(alt_ids)))
  # Select a verified Unicode text boundary no later than the semantic span.
  while n>0:
   prefix=tok.decode(raw[:n])
   if "\ufffd" not in prefix and text.startswith(prefix) and alt.startswith(prefix) and len(prefix)<=text.index(frm):break
   n-=1
  assert n>0 and n<min(len(raw),len(alt_ids)) and raw[:n]==alt_ids[:n]
  # Full tail includes unchanged suffix and EOS. No forced-span-as-gold claim.
  path={"correct":raw if natural_correct else alt_ids,"contrast":alt_ids if natural_correct else raw}
  cp=tok.decode(raw[:n]);assert len(cp)<=text.index(frm)
  cases.append(dict(id=i,role=role,base=base,local_edit=[frm,to],natural_correct=natural_correct,source_response_sha256=rec["response_sha256"],common_target_prefix_tokens=n,common_prefix=cp,semantic_start_chars=text.index(frm),gap_chars=text.index(frm)-len(cp),natural_text=text,edited_text=alt))
  for v in ("context","paraphrase"):
   prompt=by[i+":"+v]["prompt_ids"]+raw[:n]
   for label in ("correct","contrast"):
    forced=path[label][n:]+[120025];assert len(prompt)+len(forced)<=512 and len(forced)>1
    rows.append(dict(id=i,role=role,variant=v,label=label,prompt=prompt,forced=forced,natural_path=(label=="correct")==natural_correct,actual_base=(v==base)))
 assert len(rows)==16 and len(cases)==4
 O.mkdir(mode=0o700)
 with (O/"inputs.txt").open("x") as f:
  f.write(str(len(rows))+"\n")
  for q in rows:f.write(f'{len(q["prompt"])} {len(q["forced"])}\n'+" ".join(map(str,q["prompt"]+q["forced"]))+"\n")
 m.dump(O/"plan.json",dict(rows=rows,cases=cases,files=files,inputs_sha256=m.sha(O/"inputs.txt"),source_result_sha256=m.sha(I/"result.json"),limits="Four exposed TRAIN source forms, locally edited actual Fusion output; same target paths across source variants. Whole tail logprob includes unchanged suffix/EOS, not span-only or full semantic correctness. Cross-source difference of fixed path log-odds reduces constant wording/length bias, does not eliminate all confounding. No training or promotion."))
 print("PLAN",m.sha(O/"plan.json"),m.sha(O/"inputs.txt"),json.dumps(cases,ensure_ascii=False),flush=True)
def score(f,q,width):
 b=f.read_bytes();n=len(q["prompt"]);k=len(q["forced"]);assert struct.unpack_from("<6i",b)==(0x52333231,120832,n,n+k,width,0)
 off=24;pos=0;lp=[];ranks=[];pre=hashlib.sha256()
 while True:
  a,=struct.unpack_from("<i",b,off);off+=4
  if a==-1:break
  c,nt=struct.unpack_from("<2i",b,off);off+=8;assert a==pos and nt==0 and c==(min(32,n-pos) if pos<n else 1);pos+=c
  v=np.frombuffer(b,dtype="<f4",count=120832,offset=off).astype(np.float64)
  if pos<=n:pre.update(b[off:off+120832*4])
  off+=120832*4;assert np.isfinite(v).all()
  if n<=pos<n+k:
   t=q["forced"][pos-n];z=v-v.max();lp.append(float(z[t]-np.log(np.exp(z).sum())));ranks.append(int((v>v[t]).sum())+1)
 assert off==len(b) and pos==n+k and len(lp)==k
 return dict(first=lp[0],tail_no_eos=sum(lp[:-1]),eos=lp[-1],sequence=sum(lp),mean=sum(lp)/k,tokens=k,first_rank=ranks[0],ranks=ranks,logprobs=lp,prefix_logits_sha256=pre.hexdigest())
def analyze():
 p=m.read(O/"plan.json");assert m.sha(O/"inputs.txt")==p["inputs_sha256"];files={};rows=[]
 for i,c in enumerate(p["cases"]):
  r=dict(**c,arms={})
  for arm,(_,w) in MODELS.items():
   v={}
   for j,variant in enumerate(("context","paraphrase")):
    ss={}
    for k,label in enumerate(("correct","contrast")):
     idx=4*i+2*j+k;q=p["rows"][idx];assert (q["id"],q["variant"],q["label"])==(c["id"],variant,label)
     f=O/arm/f"{idx}-0.bin";files[str(f.relative_to(O))]=m.sha(f);ss[label]=score(f,q,w)
    assert ss["correct"]["prefix_logits_sha256"]==ss["contrast"]["prefix_logits_sha256"]
    v[variant]=dict(paths=ss,delta={key:ss["correct"][key]-ss["contrast"][key] for key in ("first","tail_no_eos","eos","sequence","mean")})
   v["source_interaction"]={key:v["paraphrase"]["delta"][key]-v["context"]["delta"][key] for key in v["context"]["delta"]}
   r["arms"][arm]=v
  rows.append(r)
 assert len(files)==32
 m.dump(O/"result.json",dict(status="ACTUAL_I43_CROSSED_SEMANTIC_PATH_DIAGNOSTIC",plan_sha256=m.sha(O/"plan.json"),files=files,rows=rows,limits=p["limits"]))
 print("RESULT",m.sha(O/"result.json"),json.dumps([dict(id=r["id"],role=r["role"],arms={a:{k:v[k] if k=="source_interaction" else v[k]["delta"] for k in ("context","paraphrase","source_interaction")} for a,v in r["arms"].items()}) for r in rows]),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
