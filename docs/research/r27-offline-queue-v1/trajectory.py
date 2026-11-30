"""Standard-library coverage and original-ID aligned trace verification.
Offline synthetic tests only; actual evaluation requires pinned reviewed task.
"""
import array,hashlib,json,math,pathlib,struct,sys,tempfile
P=pathlib.Path
TAGS=("ffn_norm","ffn_moe_logits","ffn_moe_probs","ffn_moe_probs_biased","ffn_moe_topk","ffn_moe_weights_scaled","ffn_moe_out")
def need(x,m):
 if not x:raise ValueError(m)
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(4<<20),b""):h.update(b)
 return h.hexdigest()
def read(p,step,observed,width,mask,path,*,layers=48,hidden=2048):
 with p.open("rb") as f:
  def take(n):
   b=f.read(n);need(len(b)==n,"truncated");return b
  def unpack(fmt):return struct.unpack("<"+fmt,take(struct.calcsize("<"+fmt)))
  def values(t,n):
   a=array.array(t);a.frombytes(take(n*a.itemsize))
   if sys.byteorder!="little":a.byteswap()
   return a
  magic,pos,n,nv,c=unpack("Iiiii")
  need(magic==0x52323731 and (pos,n)==(step["position"],step["tokens"]) and 1<=n<=64 and 1<=nv<=200000,"step header")
  expected={f"{tag}-{l}":(l,j) for l in range(layers) for j,tag in enumerate(TAGS[:1] if l==0 else TAGS)} if observed else {}
  need(c==len(expected),"capture inventory")
  logits=values("f",n*nv);need(all(map(math.isfinite,logits)),"logits finite")
  trace={}
  for _ in range(c):
   size,=unpack("I");need(1<=size<=128,"name length");name=take(size).decode("ascii");need(name in expected and name not in trace,"name/duplicate")
   l,j=expected[name];typ,*shape=unpack("iqqqq");count,=unpack("Q")
   w=hidden if j in (0,6) else 8 if j in (4,5) else width
   target=[1,8,n,1] if j==5 else [w,n,1,1]
   need(shape==target and count==math.prod(target) and count<=2*1024*1024,"shape")
   need((typ==26 if j==4 else typ in (0,1,30)),"tensor type") # ggml I32/F32/F16/BF16, verify ABI before use
   a=values("d",count)
   for i,v in enumerate(a):
    intentional=path=="masked128" and j==3 and i%width not in mask[str(l)]
    need(v==-math.inf if intentional else math.isfinite(v),"finite/intentional mask")
   trace[name]=a
  need(f.read(1)==b"","trailing data")
 return nv,logits,trace
def metric(a,b,n,nv):
 need(len(a)==len(b)==n*nv,"logit shape");mx=nmse=0.;mismatch=0
 for j in range(n):
  x=a[j*nv:(j+1)*nv];y=b[j*nv:(j+1)*nv];ds=[(u-v)**2 for u,v in zip(x,y)]
  den=math.fsum(u*u for u in x);num=math.fsum(ds);need(den>0 or num==0,"zero norm")
  mx=max(mx,math.sqrt(max(ds)));nmse=max(nmse,num/den if den else 0.)
  mismatch+=max(range(nv),key=x.__getitem__)!=max(range(nv),key=y.__getitem__)
 return dict(max_abs=mx,max_nmse=nmse,argmax_mismatches=mismatch)
def compare_routes(full,a,b,n,mask,*,layers=48):
 stats=dict(rows=0,changed=0,set_mismatches=0,order_mismatches=0,weight_max_abs=0.,boundary_ties=0);first=None
 for l in range(1,layers):
  keep=mask[str(l)];need(len(keep)==96 and keep==sorted(set(keep)),"mask")
  key=lambda t:f"{t}-{l}"
  for t in range(n):
   def route(tr,width,orig,allowed):
    ids=tr[key("ffn_moe_topk")][t*8:t*8+8];ws=tr[key("ffn_moe_weights_scaled")][t*8:t*8+8]
    need(all(i==int(i) and 0<=i<width for i in ids),"local IDs")
    x=[orig[int(i)] for i in ids];need(len(set(x))==8 and set(x)<=allowed,"removed/duplicate IDs")
    need(all(w>=0 for w in ws) and abs(math.fsum(ws)-2.826)<=1e-5,"weights")
    return x,dict(zip(x,ws))
   f,_=route(full,128,list(range(128)),set(range(128)));x,xw=route(a,128,list(range(128)),set(keep));y,yw=route(b,96,keep,set(keep))
   stats["rows"]+=1;stats["changed"]+=set(f)!=set(x);stats["set_mismatches"]+=set(x)!=set(y);stats["order_mismatches"]+=x!=y
   stats["weight_max_abs"]=max(stats["weight_max_abs"],max((abs(xw[i]-yw[i]) for i in xw.keys()&yw.keys()),default=0.))
   s=a[key("ffn_moe_probs_biased")];rank=sorted((s[t*128+i] for i in keep),reverse=True);stats["boundary_ties"]+=rank[7]==rank[8]
   if first is None and (x!=y or any(abs(xw[i]-yw[i])>1e-6 for i in xw.keys()&yw.keys())):first=dict(token=t,layer=l,masked=x,compact=y)
 stats["first_route_difference"]=first;return stats
def compare_layers(a,b,n,mask,*,layers=48,hidden=2048):
 # Report aligned intermediate tensor differences, not causal attribution.
 out=[];first=None
 for l in range(layers):
  for j,tag in enumerate(TAGS[:1] if l==0 else TAGS):
   if j in (4,5):continue
   key=f"{tag}-{l}";x=a[key];y=b[key]
   if j in (1,2,3):
    x=[x[t*128+i] for t in range(n) for i in mask[str(l)]]
   need(len(x)==len(y) and len(x)>0,"aligned layer length")
   need(all(map(math.isfinite,x)) and all(map(math.isfinite,y)),"aligned finite")
   mx=max(abs(u-v) for u,v in zip(x,y))
   if first is None and mx>0:first=dict(layer=l,tensor=tag,max_abs=mx)
   out.append(dict(layer=l,tensor=tag,max_abs=mx))
 return dict(first_nonzero=first,metrics=out)
def inventory(directory,run):
 need(directory.is_dir() and not directory.is_symlink(),"run dir")
 expected={f"step-{s['step']}.bin" for s in run["steps"]}
 actual={p.name for p in directory.iterdir()}
 need(actual==expected,"step files missing/extra")
 out={}
 total=0
 for name in sorted(expected):
  p=directory/name;need(p.is_file() and not p.is_symlink(),"step path");total+=p.stat().st_size;out[name]=sha(p)
 need(total<=run["upper_bound_bytes"],"byte budget")
 return out
def compare_queue(root,queue,mask):
 need(queue["trajectories"]==36 and queue["step_files"]==384 and queue["token_positions"]==5310,"queue scope")
 runs={r["run_id"]:r for r in queue["runs"]};need(len(runs)==36,"run inventory")
 manifests={k:inventory(root/k,v) for k,v in runs.items()}
 report=[];total=changed=0;passed=True
 for direction in ("zh-my","my-zh","zh-en","en-zh","en-my","my-en"):
  seq=runs[f"full128/{direction}/on"]["steps"]
  for step in seq:
   obs={}
   for path in ("full128","masked128","compact96"):
    width=96 if path=="compact96" else 128
    vals=[]
    for mode in ("off","on"):
     k=f"{path}/{direction}/{mode}";p=root/k/f"step-{step['step']}.bin"
     need(sha(p)==manifests[k][p.name],"file changed")
     vals.append(read(p,step,mode=="on",width,mask,path))
    a,b=vals;need(a[0]==b[0] and a[1].tobytes()==b[1].tobytes(),"observer drift")
    obs[path]=b
   f,a,b=(obs[p] for p in ("full128","masked128","compact96"));need(f[0]==a[0]==b[0],"vocab")
   n=step["tokens"];r=compare_routes(f[2],a[2],b[2],n,mask);m=metric(a[1],b[1],n,a[0]);total+=r["rows"];changed+=r["changed"]
   ok=r["set_mismatches"]==r["order_mismatches"]==0 and r["weight_max_abs"]<=1e-6 and m["max_abs"]<=1e-3 and m["max_nmse"]<=1e-6 and m["argmax_mismatches"]==0
   passed &=ok;report.append(dict(direction=direction,step=step,route=r,logits=m,layers=compare_layers(a[2],b[2],n,mask),threshold_pass=ok))
 need(total==41595,"route coverage")
 return dict(status="DIAGNOSTIC_COMPARISON_NOT_INDEPENDENT_ACCEPTANCE",route_rows=total,changed=changed,pass_proposed_threshold=bool(passed and changed>0),steps=report,manifest=manifests,limitations="Aligned layer numerical differences are descriptive, not causal attribution. No actual A4 admission.")
def selftest():
 x=array.array("f",[1,2,3]);assert metric(x,x,1,3)==dict(max_abs=0.,max_nmse=0.,argmax_mismatches=0)
 assert metric(x,array.array("f",[1,4,3]),1,3)["argmax_mismatches"]==1
 with tempfile.TemporaryDirectory() as d:
  p=P(d)/"step-0.bin";p.write_bytes(struct.pack("<Iiiii",0x52323731,0,1,3,0)+struct.pack("<3f",1,2,3));s=dict(position=0,tokens=1)
  assert read(p,s,False,128,{},"full128")[0]==3
  for bad in (p.read_bytes()+b"x",p.read_bytes()[:-1],struct.pack("<Iiiii",0x52323731,1,1,3,0)+struct.pack("<3f",1,2,3)):
   p.write_bytes(bad)
   try:read(p,s,False,128,{},"full128")
   except ValueError:pass
   else:raise AssertionError("negative accepted")
  try:inventory(P(d),dict(steps=[dict(step=1)],upper_bound_bytes=100))
  except ValueError:pass
  else:raise AssertionError("missing step")
 # Non-vacuous route and aligned tensor check: two sparse test layers,
 # one row, original ID 0 removed. Full route differs, masked/compact agree.
 mask={"1":list(range(1,97))};w=array.array("d",[2.826/8]*8)
 def trace(width,ids,masked=False):
  tr={}
  for j,tag in enumerate(TAGS):
   if j==4:v=ids
   elif j==5:v=w
   elif j in (0,6):v=[0.,1.]
   else:v=[float(i) for i in (mask["1"] if width==96 else range(128))]
   if j==3 and masked:v=[v[i] if i in mask["1"] else -math.inf for i in range(128)]
   tr[tag+"-1"]=array.array("d",v)
  tr["ffn_norm-0"]=array.array("d",[0.,1.]);return tr
 f=trace(128,list(range(8)));a=trace(128,list(range(1,9)),True);b=trace(96,list(range(8)))
 r=compare_routes(f,a,b,1,mask,layers=2);assert r["changed"]==1 and r["set_mismatches"]==0 and r["weight_max_abs"]==0
 assert compare_layers(a,b,1,mask,layers=2,hidden=2)["first_nonzero"] is None
 b["ffn_moe_logits-1"][0]+=1;assert compare_layers(a,b,1,mask,layers=2,hidden=2)["first_nonzero"]["tensor"]=="ffn_moe_logits"
 b["ffn_moe_topk-1"][0]=1
 try:compare_routes(f,a,b,1,mask,layers=2)
 except ValueError:pass
 else:raise AssertionError("duplicate expert accepted")
 print("PASS synthetic trajectory parser/metric/inventory, aligned layer and nonvacuous route controls, five negatives; full real comparison NOT_RUN")
if __name__=="__main__":
 need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
