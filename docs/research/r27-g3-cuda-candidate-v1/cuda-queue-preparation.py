"""Offline G3 candidate only. No model access, no process launcher, no authority."""
import copy,hashlib,json,pathlib,sys
Q="4b927480d538d2185082ce7205f08772bb949a1ffca20618cc36e52ff75e7fc9"
GIB=1<<30
PATHS=("full128","masked128","compact96")
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
MODES=("unfused_graphs_disabled","fusion_default_graphs_disabled")
def need(v,m):
 if not v:raise ValueError(m)
def build(raw):
 need(hashlib.sha256(raw).hexdigest()==Q,"exact accepted CPU queue")
 q=json.loads(raw);base=[r for r in q["runs"] if r["path"] in PATHS]
 need(len(base)==36 and len({r["run_id"] for r in base})==36,"unique trajectory coverage")
 expected={(p,d,o) for p in PATHS for d in DIRS for o in (False,True)}
 need({(r["path"],r["row"]["direction"],r["observer"]) for r in base}==expected,"exact paired matrix")
 per=sum(r["upper_bound_bytes"] for r in base);steps=sum(len(r["steps"]) for r in base);positions=sum(s["tokens"] for r in base for s in r["steps"])
 need((per,steps,positions)==(8760501120,384,5310),"pinned trace budget")
 runs=[dict(copy.deepcopy(r),phase=phase,run_id=phase+"/"+r["run_id"]) for phase in MODES for r in base]
 reserve=20*GIB;log_per_phase=2*GIB
 # Existing G2 artifacts only. Do not build fresh 60 GB copies in G3.
 g2_growth=2*q["full_copy_bytes"]+q["serialized_upper_bound_bytes"]+2*GIB
 g3_floor=2*per+2*log_per_phase+reserve
 # illustrative upper-bound planning from prior measured free bytes, not current free or a result.
 prior_free=160223752192;projected=prior_free-g2_growth
 estimates={}
 for name,width,size in (("full128",128,60159655456),("compact96",96,45953803808)):
  per_layer=3*2048*768*width*2
  estimates[name]={"expert_bytes_per_layer":per_layer,"non_expert_and_overhead_bytes":size-47*per_layer,
   "gpu_weight_bytes_upper_estimate":size-39*per_layer,
   "cpu_expert_bytes_estimate":39*per_layer}
 return dict(status="G3_CANDIDATE_NOT_ADMITTED",cpu_queue_sha256=Q,
   limitations=["G2 actual independent acceptance required","No production runner invocation or actual CUDA memory qualification",
    "Fusion-default here means fusion switch unset with graphs disabled, not unrestricted production defaults",
    "Actual fused kernel identity and placement require independent measured evidence; no inference from eligibility or module name",
    "Separate graph-enabled production-default qualification still required; not authorized by this candidate",
    "No replay, no deletion, no new model copies; actual deadlines and GPU budget must be frozen after G2"],
   profile=dict(n_gpu_layers=99,cpu_expert_layers_first=40,cpu_sparse_expert_layers=39,gpu_sparse_expert_layers=8,
    device="CUDA0",kv="f16",chunk=64,context=2048,moe_cache_bytes=0,threads=8),
   phases=[dict(name=m,env={"CUDA_VISIBLE_DEVICES":"0","GGML_CUDA_DISABLE_GRAPHS":"1","GGML_CUDA_DISABLE_FUSION":"1" if i==0 else None},
     trajectories=36,steps=steps,positions=positions,trace_upper_bound_bytes=per,log_allowance_bytes=log_per_phase) for i,m in enumerate(MODES)],
   runs=runs,trajectories=len(runs),step_files=2*steps,positions=2*positions,observer_pairs=36,
   routes_per_masked_compact_gate=41595,
   estimates=dict(g2_max_growth_bytes=g2_growth,prior_snapshot_free_bytes=prior_free,projected_post_g2_free_bytes=projected,
    minimum_g3_free_before_two_phase_bytes=g3_floor,projected_extra_bytes=max(0,g3_floor-projected),
    optional_graph_enabled_extra_trace_and_log_bytes=per+log_per_phase,
    minimum_free_with_third_phase_bytes=g3_floor+per+log_per_phase,
    gpu_weights_only_not_vram_admission=estimates))
def test(raw):
 q=build(raw);assert q["trajectories"]==72 and q["step_files"]==768 and q["positions"]==10620
 assert len({r["run_id"] for r in q["runs"]})==72
 assert q["estimates"]["minimum_g3_free_before_two_phase_bytes"]==2*8760501120+24*GIB
 assert q["estimates"]["projected_extra_bytes"]>0
 for phase in MODES:
  rs=[r for r in q["runs"] if r["phase"]==phase];assert len(rs)==36 and sum(r["observer"] for r in rs)==18
 try:build(raw+b" ")
 except ValueError:pass
 else:raise AssertionError("tampered CPU queue accepted")
 print("PASS exact CPU queue pin, 72 prospective trajectories, 768 files, 10620 positions, 36 pairs, finite storage projections; no execution")
if __name__=="__main__":
 raw=pathlib.Path(sys.argv[1]).read_bytes();test(raw)
 if len(sys.argv)>2:
  pathlib.Path(sys.argv[2]).write_text(json.dumps(build(raw),sort_keys=True,indent=2)+"\n")
