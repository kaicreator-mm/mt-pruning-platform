"""Offline proposal: add separate byte-identical no-op forward controls. No execution."""
import json,hashlib,copy,pathlib,sys
P=pathlib.Path
PIN="448e942ff453cc571ae8b1480bc0c6c49e3c86e351255bf8cbd737bb0b96dcdd"
def need(v,m):
 if not v:raise ValueError(m)
def make(b):
 need(hashlib.sha256(b).hexdigest()==PIN,"predecessor queue")
 q=json.loads(b);base=q["runs"];need(len(base)==36,"scope")
 extra=[]
 for r in base:
  if r["path"]=="full128":
   v=copy.deepcopy(r);v["path"]="noop128";v["run_id"]=v["run_id"].replace("full128/","noop128/",1);extra.append(v)
 need(len(extra)==12,"no-op count")
 # All full and no-op pairs must finish and compare before masked artifact build.
 runs=[r for r in base if r["path"]=="full128"]+extra+[r for r in base if r["path"]!="full128"]
 steps=sum(len(r["steps"]) for r in runs)
 positions=sum(s["tokens"] for r in runs for s in r["steps"])
 size=sum(r["upper_bound_bytes"] for r in runs)
 need(len(runs)==48 and steps==512 and positions==7080,"total coverage")
 return dict(status="PROPOSED_SUCCESSOR_NOT_ADMITTED",predecessor_sha256=PIN,runs=runs,trajectories=48,step_files=steps,token_positions=positions,observer_pairs=24,noop_comparison_rows=885,noop_route_rows=41595,masked_compact_route_rows=41595,serialized_upper_bound_bytes=size,full_copy_bytes=60159655456,required_free_before_all_builds=2*60159655456+size+22*2**30,minimum_mem_available=50*2**30,maximum_attempts=1,phase_order=["identity_check","build_byte_identical_noop","full128","noop128","exact_noop_forward_gate","build_masked128","masked128","compact96","masked_compact_gate"],limits="Proposal only. Requires independent exact scope admission and compatible runtime. No automatic dispatch, deletion, replacement, reduced reserve or retry. No-op compares exact on/off logits, original IDs/order/weights and all captured tensors for all 885 positions, not merely byte identity. No new prompt or protected access.")
if __name__=="__main__":
 raw=P(sys.argv[1]).read_bytes();q=make(raw)
 try:make(raw+b" ")
 except ValueError:pass
 else:raise AssertionError("tamper accepted")
 print(json.dumps(q,indent=2,sort_keys=True))
