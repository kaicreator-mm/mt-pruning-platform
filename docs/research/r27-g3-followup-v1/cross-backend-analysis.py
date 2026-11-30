"""Read-only CPU vs CUDA diagnostic; run only on completed pinned waves.
No model execution and no additional pass threshold. Route IDs are aligned by
using the same physical representation in both backends.
"""
import array,hashlib,importlib.util,json,math,pathlib,sys
P=pathlib.Path
CPU_SHA="8c9b6bbcc68bbec40876e9756759935a8a90f40882b0a41f32c398bb3b5969ba"
GPU_PLAN="8dade6c3d1d746a204eb43363a5d1b62229f609f81658472dc1b1186d480d33c"
QUEUE_SHA="448e942ff453cc571ae8b1480bc0c6c49e3c86e351255bf8cbd737bb0b96dcdd"
MASK_SHA="23d615b5f6e33af73c008729a34b3a0dbe9713508a5fd299b72ee9559180e8e7"
PARSER_SHA="5cc35c685fbdbda46cf7c51cbc4c63301a36185f73ab37446a5184b85ae73472"
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
PATHS=("full128","compact96")
def need(v,m):
 if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def dig(x):return sha(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
def compare(a,b,n,nv,layers,mask,path):
 # compare the same model on CPU vs CUDA, not masked vs compact.
 w=128 if path=="full128" else 96
 route=dict(rows=0,set_mismatches=0,order_mismatches=0,weight_max_abs=0.)
 bylayer=[]
 for l in range(1,layers):
  ids=lambda tr:tr["ffn_moe_topk-"+str(l)]
  ws=lambda tr:tr["ffn_moe_weights_scaled-"+str(l)]
  original=list(range(128)) if w==128 else mask[str(l)]
  sets=orders=0;mx=0.
  for j in range(n):
   def aligned(tr):
    e=[original[int(x)] for x in ids(tr)[8*j:8*j+8]]
    return e,dict(zip(e,ws(tr)[8*j:8*j+8]))
   x,xw=aligned(a[2]);y,yw=aligned(b[2])
   sets+=set(x)!=set(y);orders+=x!=y
   mx=max(mx,max((abs(xw[e]-yw[e]) for e in xw.keys()&yw.keys()),default=0.))
  route["rows"]+=n;route["set_mismatches"]+=sets;route["order_mismatches"]+=orders;route["weight_max_abs"]=max(route["weight_max_abs"],mx)
  bylayer.append(dict(layer=l,rows=n,set_mismatches=sets,order_mismatches=orders,weight_max_abs=mx))
 # Reuse exact accepted metric; additional top-1 margin tells whether flips
 # occur near a tie, which is useful for ranking numerical vs large drift.
 flips=[]
 for j in range(n):
  x=a[1][j*nv:(j+1)*nv];y=b[1][j*nv:(j+1)*nv]
  ix=max(range(nv),key=x.__getitem__);iy=max(range(nv),key=y.__getitem__)
  if ix!=iy:flips.append(dict(token=j,cpu_token=ix,cuda_token=iy,cpu_pair_margin=x[ix]-x[iy],cuda_pair_margin=y[iy]-y[ix]))
 return route,bylayer,flips
def run(cpu,gpu,qpath,mpath,parser,expected_gpu_sha):
 cb=(cpu/"complete.json").read_bytes();gb=(gpu/"complete.json").read_bytes()
 need(sha(cb)==CPU_SHA and sha(gb)==expected_gpu_sha,"exact completed receipt bytes")
 c=json.loads(cb);g=json.loads(gb);need(len(c["records"])==48 and len(g["records"])==36 and g["plan_sha256"]==GPU_PLAN and g["status"]=="CUDA_UNFUSED_MECHANISM_COMPLETE_NOT_INDEPENDENT_ACCEPTANCE","actual wave coverage")
 gate=(gpu/"masked-gate.json").read_bytes();need(sha(gate)==g["gate_sha256"] and json.loads(gate)["pass_proposed_threshold"],"successful GPU gate required")
 qb=qpath.read_bytes();need(sha(qb)==QUEUE_SHA,"exact queue");q=json.loads(qb);runs={r["run_id"]:r for r in q["runs"]}
 mask=json.loads(mpath.read_bytes())["candidates"]["96"]["kept"];need(dig(mask)==MASK_SHA,"exact mask")
 need(sha(parser.read_bytes())==PARSER_SHA,"accepted parser source")
 s=importlib.util.spec_from_file_location("trajectory",parser);t=importlib.util.module_from_spec(s);s.loader.exec_module(t)
 report=[]
 for path in PATHS:
  for direction in DIRS:
   k=f"{path}/{direction}/on";r=runs[k];total=dict(positions=0,rows=0,set_mismatches=0,order_mismatches=0,weight_max_abs=0.,max_abs=0.,max_nmse=0.,argmax_mismatches=0)
   layer={l:dict(layer=l,rows=0,set_mismatches=0,order_mismatches=0,weight_max_abs=0.) for l in range(1,48)};flips=[];phases={}
   for st in r["steps"]:
    name=f"step-{st['step']}.bin";a,b=(root/"traces"/k/name for root in (cpu,gpu))
    need(t.sha(a)==c["records"][k]["files"][name] and t.sha(b)==g["records"][k]["files"][name],"retained trace identity")
    x,y=(t.read(z,st,True,r["width"],mask,path) for z in (a,b));nv=x[0];n=st["tokens"];need(nv==y[0]==120832,"vocab")
    rr,ll,ff=compare(x,y,n,nv,48,mask,path);m=t.metric(x[1],y[1],n,nv);need(len(ff)==m["argmax_mismatches"],"argmax reconciliation")
    phase="prefill" if st["position"]<r["row"]["prompt_tokens"] else "decode"
    p=phases.setdefault(phase,dict(positions=0,rows=0,set_mismatches=0,order_mismatches=0,weight_max_abs=0.,max_abs=0.,max_nmse=0.,argmax_mismatches=0))
    for v in (total,p):
     v["positions"]+=n
     for key in ("rows","set_mismatches","order_mismatches"):v[key]+=rr[key]
     for key in ("weight_max_abs",):v[key]=max(v[key],rr[key])
     for key in ("max_abs","max_nmse"):v[key]=max(v[key],m[key])
     v["argmax_mismatches"]+=m["argmax_mismatches"]
    for row in ll:
     v=layer[row["layer"]]
     for key in ("rows","set_mismatches","order_mismatches"):v[key]+=row[key]
     v["weight_max_abs"]=max(v["weight_max_abs"],row["weight_max_abs"])
    flips.extend(dict(**f,position=st["position"]+f["token"]) for f in ff)
   need(phases["decode"]["positions"]==8,"normal multi-chunk decode coverage")
   report.append(dict(path=path,direction=direction,**total,phases=phases,top_layers=sorted(layer.values(),key=lambda v:(-v["set_mismatches"],-v["weight_max_abs"],v["layer"]))[:10],largest_cpu_margin_flips=sorted(flips,key=lambda f:-f["cpu_pair_margin"])[:10]))
 need(sum(r["positions"] for r in report)==1770 and sum(r["rows"] for r in report)==83190,"exact cross-backend coverage")
 return dict(status="CROSS_BACKEND_DESCRIPTIVE_NOT_EQUIVALENCE_GATE",cpu_complete_sha256=CPU_SHA,cuda_complete_sha256=expected_gpu_sha,queue_sha256=QUEUE_SHA,results=report,limitations="Same teacher-forced exposed inputs, same physical model. CPU/GPU numerical differences are descriptive, not evidence of pruning error or translation quality. No additional model evaluation or threshold.")
def selftest():
 mask={"1":list(range(1,97))}
 a=(3,array.array("f",[1,3,2]),{"ffn_moe_topk-1":list(range(8)),"ffn_moe_weights_scaled-1":[.2]*8})
 b=(3,array.array("f",[1,2,3]),{"ffn_moe_topk-1":list(range(1,9)),"ffn_moe_weights_scaled-1":[.2]*8})
 r,ll,ff=compare(a,b,1,3,2,mask,"compact96")
 assert r["rows"]==r["set_mismatches"]==r["order_mismatches"]==1 and r["weight_max_abs"]==0
 assert ff==[dict(token=0,cpu_token=1,cuda_token=2,cpu_pair_margin=1.,cuda_pair_margin=1.)]
 print("PASS same-model original-ID route and top-token margin attribution")
if __name__=="__main__":
 if sys.argv[1:]==["--selftest"]:selftest()
 elif len(sys.argv)==7:print(json.dumps(run(*map(P,sys.argv[1:6]),sys.argv[6]),sort_keys=True,indent=2,allow_nan=False))
 else:raise SystemExit("read-only completed-wave analysis only")
