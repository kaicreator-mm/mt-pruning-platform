"""Offline queue compiler; never runs GPU jobs, opens models, or reads corpus."""
import hashlib,json,pathlib,math,sys
P=pathlib.Path
def need(v,m):
 if not v:raise ValueError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def compile_queue(freeze,bias):
 need(sha(freeze)=="58af612b7bc7ce28018de14b99fb18169efa6e0432fe4f8353e5c94353677d3c","freeze hash")
 need(sha(bias)=="61e532de6d5d223bac86a6066548b865afea2a1afc1ff58a04808dc46ec1aa5f","bias hash")
 f=json.loads(freeze.read_bytes());b=json.loads(bias.read_bytes())
 dirs=["zh-my","my-zh","zh-en","en-zh","en-my","my-en"]
 need([r["direction"] for r in f["rows"]]==dirs and f["forced_tokens"]==8 and f["prefill_chunk"]==64,"frozen scope")
 need(len(b["layers"])==47 and b["source_bytes"]==60159655456,"bias scope")
 rows=f["rows"];runs=[];total_bytes=0
 for path,width in (("full128",128),("masked128",128),("compact96",96)):
  for r in rows:
   n=r["prompt_tokens"];need(0<n<=512 and r["forced_tokens"]==8 and r["id"].startswith("calibration:"+r["direction"]+":"),"row identity")
   chunks=[min(64,n-i) for i in range(0,n,64)]+[1]*8
   for observed in (False,True):
    positions=[];pos=0;estimate=0
    for i,count in enumerate(chunks):
     positions.append(dict(step=i,position=pos,tokens=count));pos+=count
     # conservative serialized upper bound: vocabulary max allowed by runner,
     # plus all observed tensors in float64; 200 bytes per tensor header.
     estimate+=20+count*200000*4+(count*(47*(2*2048+3*width+2*8)+2048)*8+330*200 if observed else 0)
    runs.append(dict(run_id=f"{path}/{r['direction']}/"+("on" if observed else "off"),path=path,width=width,observer=observed,row=r,steps=positions,upper_bound_bytes=estimate))
    total_bytes+=estimate
 need(len(runs)==36 and len({r["run_id"] for r in runs})==36,"run scope")
 steps=sum(len(r["steps"]) for r in runs);positions=sum(sum(s["tokens"] for s in r["steps"]) for r in runs)
 need(steps==384 and positions==5310,"coverage")
 # Exact output size bound excludes logs/manifest; reserve 2GiB extra for evidence.
 reserve=20*2**30;logs=2*2**30
 return dict(status="FROZEN_QUEUE_PREPARATION_ONLY_NOT_ADMITTED",freeze_sha256=sha(freeze),bias_plan_sha256=sha(bias),runs=runs,trajectories=36,step_files=steps,token_positions=positions,serialized_upper_bound_bytes=total_bytes,required_free_before_mask_build=b["source_bytes"]+total_bytes+logs+reserve,required_free_before_trace=total_bytes+logs+reserve,minimum_mem_available=50*2**30,observer_pairs=18,masked_compact_route_rows=885*47,maximum_attempts=1,notes="CPU mmap, identical flags, no GPU dispatch; six exposed R26 rows; no actual runtime approval, no external background task. Each real job must have an independent admission receipt and exact hash verification. Failure preserves evidence and stops.")
if __name__=="__main__":
 q=compile_queue(P(sys.argv[1]),P(sys.argv[2]));print(json.dumps(q,sort_keys=True,indent=2))
