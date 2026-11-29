"""One bounded native-quality-directed 96-expert exploratory candidate.
Only existing calibration panel IDs; historical routing is a proposal signal, never admission.
"""
import collections,fcntl,hashlib,importlib.util,json,math,os,pathlib,shutil,sqlite3,sys,time
P=pathlib.Path;R=P.home()/".cache/mt-pruning";D=P(__file__).resolve().parent
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
m=load("panel",D/"r26-native-panel.py");need=m.need;sha=m.sha
H="7db3f8a5785e89c2c487fda774915aa2496191290e1ee0ab24ea8f64f59d091f"
RH="63a1757109175ff291d08619f3539200c33d2058fd9dc9335ce739ab414611a2"
DB="70f5dd54b92bf87ae737522b00cee7adbfb6e5199ac9b2075965b5f40140d7c3"
SRC=m.SRC;NAME="r26e1";RESERVE=20*(1<<30)
def masksha(mask):return sha(json.dumps(mask,sort_keys=True,separators=(",",":")).encode())
def structure(mask):
 need(set(mask)==set(map(str,range(1,48))) and all(len(v)==96 and v==sorted(set(v)) and all(type(i)==int and 0<=i<128 for i in v) for v in mask.values()),"mask contract")
def plan():
 import numpy as np
 p=m.panel(H);report=json.loads(m.pinned(D/"report.json",RH))
 need(report["status"]=="R26_CALIBRATION_NATIVE_COMPARISON_NOT_QUALITY_ACCEPTANCE","comparison")
 need(all((D/n/"complete.json").is_file() for n in m.NAMES),"all model complete")
 # Original96 has smallest worst-direction deficit on the complete, frozen panel.
 worst={n:min(v["models"][n]["delta"] for v in report["directions"].values()) for n in m.NAMES[1:]}
 need(max(worst,key=worst.get)=="96","parent decision")
 base=json.loads(m.pinned(R/"run-d01b-r19/selection.json","d8bcafe0fe1d8c6bacd0a425dfde57890b18f1ed",True))["candidates"]["96"]["kept"];structure(base)
 need(masksha(base)=="23d615b5f6e33af73c008729a34b3a0dbe9713508a5fd299b72ee9559180e8e7","original96 mask")
 old=json.loads(m.pinned(R/"r25-a3-round3-primary-v1/run-plan.json","4898280db57b2ba026ab4c8aa401d97e91a9c435bc25bef98efdf8542db3e5d5"))
 seen=set(old["seen_mask_sha256"])|{x["mask_sha256"] for x in old["candidates"]}|{masksha(base),"4589d613512ac0a07f02be500e8b2fabe3f4beb78ddd171e14fd26cd8078960c","59392563561e07c739327f4e8f1ec220b5a1da0c45719e3680601a55168446c0","9e0c724df4fbab1e8197732088db5bd44f0678cf530d15fca483f974e4ba3355"}
 db=R/"run-d01b-r19/baseline/records.jsonl.sqlite";need(sha(db.read_bytes())==DB,"routing database pin")
 con=sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1",uri=True)
 need(con.execute("select identity from meta where id=1").fetchone()[0]=="31f439cf07218a9cbf607a0e310c64527c46e587d25d7661d440279ab39daec2","routing identity")
 groups=collections.defaultdict(list);pins={}
 for r in p["rows"]:
  z=con.execute("select payload,sha from samples where id=?",(r["id"],)).fetchone();need(z is not None and sha(z[0].encode())==z[1],"sample bytes");x=json.loads(z[0])
  need(x["split"]=="calibration" and x["line"]==r["line"] and x["direction"]==r["direction"] and x["prompt_tokens"]==len(r["prompt_ids"]) and x["audit"] is None,"sample identity")
  pins[r["id"]]=z[1]
  for phase in ("prefill","decode"):
   a=x["routing"][phase];v=np.zeros((47,128));count=np.zeros((47,128),dtype=np.int64);pairs=list(zip(a["layer"],a["expert"]))
   need(len(pairs)==len(set(pairs)) and len(pairs)==len(a["mass"])==len(a["count"]) and all(1<=l<=47 and 0<=i<128 for l,i in pairs),"routing cells")
   need(a["tokens"]==(len(r["prompt_ids"]) if phase=="prefill" else x["new_tokens"]) and a["tokens"]>0,"routing token count")
   for (l,i),w,c in zip(pairs,a["mass"],a["count"]):
    need(math.isfinite(w) and w>0 and type(c)==int and 0<c<=a["tokens"],"routing mass/count");v[l-1,i]=w;count[l-1,i]=c
   need(np.all(count.sum(axis=1)==8*a["tokens"]) and np.all(v.sum(axis=1)>0),"full top8 coverage")
   groups[r["direction"],phase].append(v/v.sum(axis=1,keepdims=True))
 con.close()
 # Equal source-row weighting within each direction/phase; prefill 1, decode 2.
 keys=[(d,ph) for d in m.DIRS for ph in ("prefill","decode")]
 profiles=np.stack([np.mean(groups[k],axis=0) for k in keys])
 target=[j for j,(d,ph) in enumerate(keys) if d in ("zh-en","my-en")]
 protect=[j for j in range(12) if j not in target]
 targetw=np.array([2.0 if keys[j][1]=="decode" else 1.0 for j in target]);targetw/=targetw.sum()
 protectedw=np.array([2.0 if keys[j][0] in ("zh-my","my-zh") else 1.0 for j in protect]);protectedw/=protectedw.sum()
 # Bounded proposal: at most 8 swaps, one per layer. Require both target
 # direction weighted gains >=0; protect each non-target group from >.15pp
 # local retained-mass loss and constrain weighted protected loss.
 options=[]
 for l in range(47):
  kept=base[str(l+1)];excluded=sorted(set(range(128))-set(kept));v=profiles[:,l,:]
  best=None
  for i in kept:
   for j in excluded:
    delta=v[:,j]-v[:,i]
    t=float(delta[target]@targetw);q=float(delta[protect]@protectedw)
    if t<=0 or min(delta[protect])<-.0015 or q<-.0003:continue
    if any((delta[2*m.DIRS.index(d)]+2*delta[2*m.DIRS.index(d)+1])/3 < -1e-12 for d in ("zh-en","my-en")):continue
    score=t+0.5*q
    if score<=0:continue
    key=(score,t,q,-i,-j)
    if best is None or key>best[0]:best=(key,dict(layer=l+1,remove=i,add=j,target_gain=t,protected_mean_gap=q,group_gaps={d+"/"+ph:float(delta[k]) for k,(d,ph) in enumerate(keys)}))
  if best:options.append(best[1])
 options.sort(key=lambda x:(-(x["target_gain"]+.5*x["protected_mean_gap"]),x["layer"],x["remove"],x["add"]))
 changes=options[:8];need(len(changes)>=1,"no supported swap")
 mask={k:v[:] for k,v in base.items()}
 for c in changes:
  k=str(c["layer"]);mask[k]=sorted((set(mask[k])-{c["remove"]})|{c["add"]})
 structure(mask);ms=masksha(mask);need(ms not in seen,"already tested")
 res=dict(status="R26_N4_FROZEN_ONE_NEW_EXPLORATORY_MASK",candidate=NAME,panel_sha256=H,native_report_sha256=RH,source_sha256="c0f31f9243f2be7c67971b3195606bbb5ed4fa9ceb035add2520480b67f38e5b",parent_mask_sha256=masksha(base),mask_sha256=ms,kept=mask,changes=changes,seen_mask_count=len(seen),routing_db_sha256=DB,routing_receipt_hashes=pins,prior_model_worst_direction_deltas=worst,rule="Top eight distinct layers; equal-row normalized historical routing mass; targets zh-en and my-en, decode double weight, protect non-target group local loss <=0.0015 and weighted loss <=0.0003; score target gain + 0.5*protected gap. No quality or causal claim.",limits="Prior calibration CPU routing only, exact panel ID scope; no validation/test/Holdout/Fresh or extra R25 search. One candidate budget due to disk; existing models not deleted. Native comparison required.")
 h=m.publish(D/"n4-plan.json",res);print(json.dumps(dict(status=res["status"],plan_sha256=h,mask_sha256=ms,changes=changes,seen_mask_count=len(seen)),indent=2))
def run(h):
 p=m.panel(H);a=json.loads(m.pinned(D/"n4-plan.json",h));need(a["panel_sha256"]==H and a["native_report_sha256"]==RH and a["candidate"]==NAME,"plan scope")
 structure(a["kept"]);need(masksha(a["kept"])==a["mask_sha256"],"mask digest")
 slpath=SRC/"r20-p13-direct-gguf-slice.py";pubpath=SRC/"r22-atomic-model-publication.py"
 m.pinned(pubpath,"ba828fab4f84b7b1ef2f8aaab981eaef8e54c67cf31fe4fe7d886c29de7aa54d");pub=load("publisher",pubpath);sl=pub.load_slicer(slpath)
 drv=m.module("driver");proto=m.module("completion");sc=m.module("score")
 for k,v in drv.BINS.items():need(drv.file_sha(drv.R20/"build/bin"/k)==v,"binary "+k)
 source=P(p["models"]["128"]["path"]);bundle=D/(NAME+"-f16");dst=D/NAME
 need(not drv.resources()["blockers"],"model resources")
 sl.selftest();pub.selftest(sl);sc.selftest(proto,sc.evaluator());print("PINNED_SLICER_PUBLISHER_SCORER_SELFTESTS_PASS",flush=True)
 _,_,_,size,k=sl.plan(source,a["kept"]);need(k==96 and shutil.disk_usage(D).free>=size+RESERVE,"disk headroom")
 receipt=pub.publish(sl,source,bundle,a["kept"],a["source_sha256"],a["mask_sha256"],RESERVE,lambda path:pub.check_reader(sl,path,R/"r20-r1/llama.cpp/gguf-py","9501f9df1f81ba5697600e5ee668c82588945d558e0974e506011af64cd76e7c"))
 art=receipt["artifact"];need(art["keep"]==96 and art["mask_sha256"]==a["mask_sha256"] and art["tensors_verified"]==766,"materialization")
 print(json.dumps(dict(status="N4_PHYSICAL_BYTE_SLICE_VERIFIED",artifact_sha256=art["sha256"],bytes=art["bytes"])),flush=True)
 # Actual new-candidate masked vs physically compacted forward equivalence
 # not yet independently run: this is explicitly exploratory, not A4 admission.
 info=dict(path=str(bundle/"model.gguf"),bytes=art["bytes"],sha256=art["sha256"])
 p["models"][NAME]=info;want=p["rows"]+[next(x for x in p["rows"] if x["id"]==i) for i in p["repeat_ids"]]
 pl=dict(status="RESOURCE_PREFLIGHT_ONLY",name=NAME,phase="r26-calibration",model=info["path"],model_bytes=info["bytes"],expected_model_sha256=info["sha256"],manifest_sha256=H,sample_ids=[x["id"] for x in want],requests=len(want),destination=str(dst),runtime_file_hashes=drv.BINS,blockers=[])
 ah=m.publish(D/(NAME+"-admission.json"),dict(status="R26_N4_EXPLORATORY_NATIVE_ONLY",panel_sha256=H,plan_sha256=h,model=info,formal_masked_equivalence="NOT_RUN",holdout_fresh="FORBIDDEN"))
 drv.execute(pl,want,proto,ah)
 out={n:m.verify(n,p,proto,sc) for n in ("128","96",NAME)}
 e=sc.evaluator();g={}
 for d in m.DIRS:
  xs=[r for r in p["rows"] if r["direction"]==d];refs=[r["reference"] for r in xs];metric=e["chrf_pp"]();stats={};rows={}
  for n in out:
   zs=[out[n][r["id"]] for r in xs];stats[n]=e["segment_stats"](metric,[z["text"] for z in zs],refs)
   flags=[e["failure_flags"](r["source"],r["reference"],z["text"],r["tgt_lang"],z["finish"],z["tokens"]) for r,z in zip(xs,zs)]
   rows[n]=dict(score=e["score_from_stats"](metric,stats[n]),flags=dict(collections.Counter(f for fs in flags for f in fs)),flag_ids={r["id"]:fs for r,fs in zip(xs,flags) if fs})
  for n in ("96",NAME):
   rows[n]["delta_vs128"]=rows[n]["score"]-rows["128"]["score"];rows[n]["bootstrap"]=e["paired_bootstrap"](metric,stats["128"],stats[n])
  rows[NAME]["delta_vs96"]=rows[NAME]["score"]-rows["96"]["score"]
  g[d]=dict(n=len(xs),models=rows)
 out=dict(status="R26_N4_NATIVE_CALIBRATION_NOT_FORMAL_ACCEPTANCE",panel_sha256=H,plan_sha256=h,model=info,directions=g,masked_equivalence="NOT_RUN_NEW_CANDIDATE",limits="Byte-level physical slice and native reload only; no formal A4/A5 or independent test.")
 print(json.dumps(dict(report_sha256=m.publish(D/"n4-report.json",out),**out),ensure_ascii=False),flush=True)
if __name__=="__main__":
 if sys.argv[1]=="plan":plan()
 elif sys.argv[1]=="run":
  with (R/"r23-admissions/pipeline.lock").open("a+") as l,(R/"r23-admissions/batch.lock").open("a+") as b:
   fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(b,fcntl.LOCK_EX|fcntl.LOCK_NB);run(sys.argv[2])
 else:raise ValueError("mode")
