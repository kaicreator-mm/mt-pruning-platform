"""Bounded CPU exact diagnostic on existing R26 native outputs, not candidate search."""
import fcntl,hashlib,importlib.util,json,math,os,pathlib,sys,time
P=pathlib.Path;D=P(__file__).resolve().parent;R=P.home()/".cache/mt-pruning"
def load(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
m=load("r26panel",D/"r26-native-panel.py");need=m.need;sha=m.sha
H="7db3f8a5785e89c2c487fda774915aa2496191290e1ee0ab24ea8f64f59d091f"
RH="c74ab67d43c26254708050726e309f03ffbbd5318ca1694a554ba3905cb7e078"
PH="073afec6b90a72241c3dfcf927955a6bf15f8bfd0fb0082ebdcd11438a594c12"
NAME="r26e1";NAMES=("128","96",NAME)
WANTED=[("calibration:zh-en:781","128","96"),("calibration:zh-en:163","128","96"),("calibration:zh-en:348","128","96"),("calibration:my-en:394","128","96"),("calibration:my-en:65","128","96"),("calibration:zh-en:352","96",NAME),("calibration:zh-en:159","96",NAME),("calibration:zh-my:470","96",NAME),("calibration:zh-my:747","128","96"),("calibration:my-zh:642","128","96")]
def plan():
 p=m.panel(H);nr=json.loads(m.pinned(D/"n4-report.json",RH));p["models"][NAME]=nr["model"]
 proto=m.module("completion");sc=m.module("score");out={n:m.verify(n,p,proto,sc) for n in NAMES};ctx={r["id"]:r for r in p["rows"]};rows=[]
 for i,a,b in WANTED:
  x,y=out[a][i]["raw_tokens"],out[b][i]["raw_tokens"]
  j=next((j for j,(u,v) in enumerate(zip(x,y)) if u!=v),None)
  need(j is not None and j<=64,"bounded native divergence")
  rows.append(dict(id=i,direction=ctx[i]["direction"],prompt_ids=ctx[i]["prompt_ids"],prefix=x[:j],native_pair=[a,b],native_next={a:x[j],b:y[j]},position=j,prior_tokens_sha256=sha(m.canon(x[:j]))))
 result=dict(status="R26_EXISTING_MASK_NATIVE_DIVERGENCE_DIAGNOSTIC_ONLY",panel_sha256=H,n4_report_sha256=RH,n4_plan_sha256=PH,rows=rows,models=p["models"],scope="10 calibration rows, first native divergence of selected pair, same prefix all 3 existing masks; exact BF16 CPU oracle may differ from native F16; no mask search or held-out data")
 h=m.publish(D/"divergence-plan.json",result);print(json.dumps(dict(sha256=h,rows=[(r["id"],r["position"],r["native_next"]) for r in rows])),flush=True)
def run(h):
 import torch
 import mtpruning.engine as E
 from mtpruning.identity import checkpoint_identity
 d=load("r23driver",R/"r23h-pareto-screen-v1/driver.py")
 plan=json.loads(m.pinned(D/"divergence-plan.json",h));need(plan["panel_sha256"]==H and plan["n4_report_sha256"]==RH and plan["n4_plan_sha256"]==PH and [(r["id"],*r["native_pair"]) for r in plan["rows"]]==WANTED,"plan scope")
 p=m.panel(H);ctx={r["id"]:r for r in p["rows"]};need(all(r["prompt_ids"]==ctx[r["id"]]["prompt_ids"] and r["id"].startswith("calibration:") and len(r["prefix"])==r["position"]<=64 for r in plan["rows"]),"calibration binding")
 need(not d.preflight()["blockers"],"resources");need(m.pinned(P(E.__file__),"2af43ca1710b029fdde0d1135ea9879fe8defe56",True),"engine")
 torch.set_num_threads(8);torch.set_num_interop_threads(1)
 ident=checkpoint_identity(d.SOURCE,cache_dir=None,fresh=True,exact_inventory=True)
 need(ident["teacher"]==d.TEACHER and ident["num_experts"]==128,"checkpoint")
 need(not d.preflight()["blockers"],"resource after hash")
 e=E.Engine(E.Checkpoint(d.SOURCE),threads=8)
 base=json.loads(m.pinned(R/"run-d01b-r19/selection.json","d8bcafe0fe1d8c6bacd0a425dfde57890b18f1ed",True))["candidates"]["96"]["kept"]
 a=json.loads(m.pinned(D/"n4-plan.json",PH)); masks={"128":None,"96":{int(l):v for l,v in base.items()},NAME:{int(l):v for l,v in a["kept"].items()}}
 need(sha(json.dumps(a["kept"],sort_keys=True,separators=(",",":")).encode())==a["mask_sha256"],"candidate mask")
 def tensorhash(t):return sha(t.contiguous().view(torch.uint8).numpy().tobytes())
 def forward(r,mask):
  e.set_mask(mask);cache=e.new_cache(len(r["prompt_ids"])+len(r["prefix"])+1);orig=e._moe;routes={};layers={};capture=False
  def route(l,phase,top,w):
   if capture:
    need(l not in routes,"duplicate route")
    ids=top[-1].tolist();weights=w[-1].tolist()
    need(len(ids)==8 and len(set(ids))==8 and all(math.isfinite(x) for x in weights) and (mask is None or set(ids)<=set(mask[l])),"route")
    routes[l]=dict(ids=ids,weights=weights)
  def moe(layer,x,phase):
   z=orig(layer,x,phase)
   if capture:layers[layer.idx]=(x[-1].clone(),z[-1].clone())
   return z
  try:
   e.on_route=route;e._moe=moe
   seq=[r["prompt_ids"]]+[[i] for i in r["prefix"]]
   for j,ids in enumerate(seq):
    capture=j==len(seq)-1
    z=e.forward(ids,cache,"prefill" if j==0 else "decode")
   last=z[-1].float().clone()
   need(set(routes)==set(layers)==set(range(1,48)) and bool(torch.isfinite(last).all()),"full capture")
   return last,routes,layers
  finally:
   del e._moe;e.on_route=None;e.set_mask(None)
 def nmse(a,b):
  a=a.double();b=b.double();den=float(b.square().sum());need(den>0,"norm");return float((a-b).square().sum())/den
 out=[]
 for i,r in enumerate(plan["rows"]):
  t=time.monotonic();vals={n:forward(r,masks[n]) for n in NAMES};restore,_,_=forward(r,None);need(torch.equal(restore,vals["128"][0]),"teacher restoration")
  logits={};vs={}
  for n,(z,route,layer) in vals.items():
   v,ind=z.topk(16);targets={k:dict(token=t,logit=float(z[t]),rank=int((z>z[t]).sum())+1) for k,t in r["native_next"].items()}
   logits[n]=dict(argmax=int(ind[0]),top16_ids=ind.tolist(),top16_logits=v.tolist(),target_tokens=targets,logit_sha256=tensorhash(z),pair_margin=float(z[r["native_next"][r["native_pair"][0]]]-z[r["native_next"][r["native_pair"][1]]]))
   vs[n]=dict(route=route)
  for n in ("96",NAME):
   z,rt,lt=vals[n];b,rb,lb=vals["128"];p1=b.double().log_softmax(-1);q1=z.double().log_softmax(-1)
   vs[n]["vs128"]=dict(logit_nmse=nmse(z,b),kl=float((p1.exp()*(p1-q1)).sum()),layers=[dict(layer=l,input_nmse=nmse(lt[l][0],lb[l][0]),moe_nmse=nmse(lt[l][1],lb[l][1]),route_overlap=len(set(rt[l]["ids"])&set(rb[l]["ids"]))) for l in sorted(lt)])
  rec=dict(status="EXACT_CPU_COMMON_PREFIX_DIAGNOSTIC",id=r["id"],position=r["position"],native_pair=r["native_pair"],native_next=r["native_next"],teacher_restored=True,logits=logits,models=vs,elapsed_seconds=time.monotonic()-t)
  mh=m.publish(D/f"divergence-{i:02d}.json",rec);out.append(dict(id=r["id"],sha256=mh,native_next=r["native_next"],cpu_argmax={n:z["argmax"] for n,z in logits.items()},pair_margin={n:z["pair_margin"] for n,z in logits.items()},position=r["position"]));print(json.dumps(out[-1]),flush=True)
 report=dict(status="R26_DIVERGENCE_DIAGNOSTIC_COMPLETE_NOT_ADMISSION",plan_sha256=h,teacher_digest=ident["teacher"],rows=out,limitations="Exact CPU BF16 versus native GGUF F16; native token disagreements explicitly retained; no new mask, no causal or quality admission.")
 print(json.dumps(dict(report_sha256=m.publish(D/"divergence-report.json",report),**report)),flush=True)
if __name__=="__main__":
 if sys.argv[1]=="plan":plan()
 elif sys.argv[1]=="run":
  with (R/"r23-admissions/pipeline.lock").open("a+") as l,(R/"r23-admissions/batch.lock").open("a+") as b:
   fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(b,fcntl.LOCK_EX|fcntl.LOCK_NB);run(sys.argv[2])
 else:raise ValueError("mode")
