"""I09 evaluate the one missing factorial cell against exact prior raw outputs.
No model inference, no training, no promotion. Corpus interactions descriptive.
"""
import hashlib,importlib.util,json,pathlib as P,sys
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"i09-difference-only-v1"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_text())
def mod(p,h,n):
 assert sha(p)==h
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def effects(v):
 return {"D_at_anchor":v["difference"]-v["fusion"],"D_with_C":v["contrast"]-v["ce"],"C_at_anchor":v["ce"]-v["fusion"],"C_with_D":v["contrast"]-v["difference"],"interaction":v["contrast"]-v["ce"]-v["difference"]+v["fusion"]}
def main():
 a=mod(D/"i06-paired-analysis.py","bb6d7f2085119f750fbb8178adb58ebfd2e9b678e6ef335f76931278a08f6cc8","i06")
 b=mod(D/"i08-path-effect.py","23ee90433c4fefcc9685e56c99dc182248477c3e507c5bc0d75e153aabcc587d","i08")
 old=rd(D/"i06-matched-evaluation-v1/paired-result.json","127c7655359309cf8e870359ee687ff1c2d42717e68ca995133f90e9461ca828")
 paths=rd(D/"i08-path-effect-v1/result.json","8595cf6b73df1bc6f9b2d205e8c66289639aafb2e49f8677050bb3bb1681a47b")
 e=rd(O/"export-result.json");assert e["status"]=="ACTUAL_I09_DIFFERENCE_ONLY_EXPORT" and e["reconstructed_parent_targets"]==672 and e["untouched"]==430
 model=e["output_sha256"];assert sha(O/"k64-q4mp.gguf")==model
 names=("fusion","ce","contrast","difference");summaries={};details={};raw={};resources={};comparisons={}
 for key,n,p,h,root in (("native",200,R/"r31-k64-small-v1/flores-zhmy200.json",a.NATIVE_SHA,R/"r32-i09-native200-v1"),("dev",16,D/"i01-source-target-v1/development.json",a.DEV_SHA,R/"r32-i09-dev16-v1")):
  rows=a.panel(p,h,n);arms={};metrics={}
  for name in names:
   if name=="difference":r=root;mh=model;pin=None
   elif key=="native" and name=="fusion":r=R/"r32-anchor-fusion-native200-v1";mh=a.ANCHOR;pin=a.FUSION_JOURNAL
   else:r=R/("r32-i06-native200-v1" if key=="native" else "r32-i06-dev16-v1");mh=old["resources"][key][name]["model_sha256"];pin=old["resources"][key][name]["journal_sha256"]
   v,f,m=a.load(r,name,rows,mh,pin);arms[name]=v;raw.update(f);metrics[name]=m
  summary,detail=a.report(rows,arms);resources[key]=metrics;summaries[key]=summary;details[key]=detail
  # Existing report has three historical pairings; include fixed new-arm comparisons.
  comparisons[key]={}
  for direction in a.DIRS:
   items=[r for r in detail if r["direction"]==direction]
   vals={name:summary[direction]["arms"][name]["corpus_chrf_pp"] for name in names}
   for name in names[:3]:
    assert abs(vals[name]-old["summary"][key][direction]["arms"][name]["corpus_chrf_pp"])<1e-9
   diffs={base:np.array([r["arms"]["difference"]["score"]-r["arms"][base]["score"] for r in items]) for base in names[:3]}
   ii=np.random.default_rng(127).integers(0,len(items),(10000,len(items)))
   newpairs={}
   for base,d in diffs.items():
    newpairs["difference-"+base]=dict(mean_sentence_delta=float(d.mean()),paired_sentence_bootstrap_ci95=np.quantile(d[ii].mean(1),[.025,.975]).tolist(),improved=int((d>1e-9).sum()),regressed=int((d<-1e-9).sum()),same=int((abs(d)<=1e-9).sum()),text_changed=sum(r["arms"]["difference"]["text"]!=r["arms"][base]["text"] for r in items),worst_ids=[items[i]["id"] for i in sorted(range(len(items)),key=lambda i:(d[i],items[i]["id"]))[:4]])
   interaction=diffs["ce"]*0+np.array([effects({k:r["arms"][k]["score"] for k in names})["interaction"] for r in items])
   comparisons[key][direction]=dict(corpus_effects=effects(vals),new_pairs=newpairs,mean_sentence_interaction=float(interaction.mean()),interaction_ci95=np.quantile(interaction[ii].mean(1),[.025,.975]).tolist(),new_length_ids=[r["id"] for r in items if r["arms"]["difference"]["finish"]=="length" and r["arms"]["fusion"]["finish"]!="length"])
 assert len(raw)==2640 and all(raw[k]==v for k,v in old["verified_raw_sha256"].items())
 oldplan=rd(D/"i03-task-path-v1/plan.json",b.PLAN);assert sha(D/"i03-task-path-v1/inputs.txt")==oldplan["input_sha256"]
 rows=[];pathraw={}
 for i,(r,s) in enumerate(zip(oldplan["rows"],paths["paths"])):
  assert (r["id"],r["label"],r["kind"])==(s["id"],s["label"],s["kind"])
  f=O/"difference"/f"{i}-0.bin";pathraw[str(f.relative_to(O))]=sha(f)
  v={**s["scores"],"difference":b.parse(f,r)};assert all(x["tokens"]==len(r["forced"]) for x in v.values())
  rows.append({**s,"scores":v})
 assert len(rows)==8 and len(pathraw)==8
 margins=[]
 for c,w in zip(rows[::2],rows[1::2]):
  assert c["id"]==w["id"] and c["label"]=="correct" and w["label"]=="contrast"
  v={k:b.margin(c["scores"][k],w["scores"][k]) for k in c["scores"]}
  margins.append(dict(id=c["id"],kind=c["kind"],margins=v,effects={k:effects({a:v[a][k] for a in names}) for k in ("sum","mean","first","suffix","eos")}))
 native=summaries["native"];gates={"zh-my":39.069,"my-zh":21.135}
 gate={d:native[d]["arms"]["difference"]["corpus_chrf_pp"]>=gates[d] for d in a.DIRS}
 result=dict(status="ACTUAL_I09_FACTORIAL_RESEARCH_NOT_FORMAL_QUALITY",model_sha256=model,export_result_sha256=sha(O/"export-result.json"),summary=summaries,comparisons=comparisons,rows=details,resources=resources,verified_raw_sha256=raw,path_raw_sha256=pathraw,path_margins=margins,automatic_thresholds=gate,limits="One fixed difference-only arm. All 4 cells actual, algebra pre-F16 rounding; interaction descriptive, not causal optimizer separation. Native200 exposed, dev16 non-gold, paths train-source. No automatic promotion; require source semantic review and existing #13 formal gates.")
 p=O/"paired-result.json"
 with p.open("x") as f:json.dump(result,f,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)
 print("RESULT",sha(p),json.dumps(dict(scores={k:{d:{n:v["corpus_chrf_pp"] for n,v in s[d]["arms"].items()} for d in a.DIRS} for k,s in summaries.items()},comparisons=comparisons,path_margins=margins,automatic_thresholds=gate),ensure_ascii=False),flush=True)
if __name__=="__main__":main()
