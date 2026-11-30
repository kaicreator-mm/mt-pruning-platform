"""Descriptive CPU route attribution on the six exposed rows, not mask selection.
Uses original expert IDs, length-normalized direction aggregates; no model loading.
The accepted trajectory parser/terminal gate already validates complete captures.
This reader hashes the exact retained files before selecting routing fields.
"""
import array,collections,hashlib,json,math,pathlib,struct,sys
P=pathlib.Path
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
QUEUE_SHA="4b927480d538d2185082ce7205f08772bb949a1ffca20618cc36e52ff75e7fc9"
TERMINAL_SHA="8c9b6bbcc68bbec40876e9756759935a8a90f40882b0a41f32c398bb3b5969ba"
MASK_SHA="23d615b5f6e33af73c008729a34b3a0dbe9713508a5fd299b72ee9559180e8e7"
def sha(b):return hashlib.sha256(b).hexdigest()
def dig(x):return sha(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
def need(v,msg):
 if not v:raise ValueError(msg)
def read_routes(raw,step,digest,layers=48,vocab=120832):
 need(sha(raw)==digest,"retained trace digest")
 magic,pos,n,nv,c=struct.unpack_from("<Iiiii",raw,0)
 need((magic,pos,n,nv,c)==(0x52323731,step["position"],step["tokens"],vocab,1+7*(layers-1)),"observed header")
 # Read only routing IDs and scaled weights. The full bytes are still hash-bound.
 offset=20+n*nv*4;out={}
 for _ in range(c):
  k=struct.unpack_from("<I",raw,offset)[0];offset+=4
  name=raw[offset:offset+k].decode("ascii");offset+=k
  ty,*dims,count=struct.unpack_from("<iqqqqQ",raw,offset);offset+=44
  end=offset+8*count;need(end<=len(raw),"trace bounds")
  if name.startswith(("ffn_moe_topk-","ffn_moe_weights_scaled-")):
   need(count==8*n and name not in out,"route shape")
   a=array.array("d");a.frombytes(raw[offset:end])
   if sys.byteorder!="little":a.byteswap()
   out[name]=a
  offset=end
 need(offset==len(raw) and len(out)==2*(layers-1),"capture coverage")
 return out
class Attribution:
 def __init__(self,mask):
  self.mask={int(l):set(v) for l,v in mask.items()}
  self.layers=sorted(self.mask)
  self.positions=collections.Counter();self.phase_positions=collections.Counter()
  self.routes=collections.Counter();self.changed=collections.Counter();self.direct_loss=collections.Counter()
  self.lost=collections.defaultdict(float);self.retained=collections.defaultdict(float)
  self.masked=collections.defaultdict(float);self.replacement=collections.defaultdict(float)
  self.loss_count=collections.Counter();self.loss_rows=collections.Counter()
 def step(self,d,phase,n,full,masked):
  self.positions[d]+=n;self.phase_positions[d,phase]+=n
  for l in self.layers:
   k=self.mask[l]
   f=full[f"ffn_moe_topk-{l}"];fw=full[f"ffn_moe_weights_scaled-{l}"]
   m=masked[f"ffn_moe_topk-{l}"];mw=masked[f"ffn_moe_weights_scaled-{l}"]
   for i in range(n):
    a={int(e):w for e,w in zip(f[8*i:8*i+8],fw[8*i:8*i+8])}
    b={int(e):w for e,w in zip(m[8*i:8*i+8],mw[8*i:8*i+8])}
    need(len(a)==len(b)==8 and set(b)<=k,"route inventory")
    self.routes[d,phase,l]+=1;self.changed[d,phase,l]+=set(a)!=set(b)
    missing=set(a)-k
    self.direct_loss[d,phase,l]+=bool(missing)
    for e,w in a.items():
     if e in k:self.retained[d,l,e]+=w
     else:
      self.lost[d,l,e]+=w;self.loss_count[d,l,e]+=1;self.loss_rows[d,l,e,phase]+=1
    for e,w in b.items():
     self.masked[d,l,e]+=w
     if e not in a:self.replacement[d,l,e]+=w
 def report(self):
  dirs=[d for d in DIRS if self.positions[d]]
  def norm(dic,d,l,e):return dic[d,l,e]/self.positions[d]/2.826
  def mean(dic,ds,l,e):return math.fsum(norm(dic,d,l,e) for d in ds)/len(ds)
  rows=[]
  for l in self.layers:
   for e in range(128):
    if e in self.mask[l]:continue
    loss={d:norm(self.lost,d,l,e) for d in dirs}
    if not any(loss.values()):continue
    mm=[d for d in ("zh-my","my-zh") if d in dirs]
    # Rank restoration by normalized lost teacher mass in priority languages.
    # Retained-expert risk uses max across ALL directions, not one favored row.
    pool=sorted(self.mask[l],key=lambda i:(max(max(norm(self.retained,d,l,i),norm(self.masked,d,l,i)) for d in dirs),i))[:3]
    rows.append(dict(layer=l,restore=e,mean_lost_mass=mean(self.lost,dirs,l,e),priority_lost_mass=mean(self.lost,mm or dirs,l,e),
     direction_lost_mass=loss,selected_count={d:self.loss_count[d,l,e] for d in dirs},
     decode_selected_count={d:self.loss_rows[d,l,e,"decode"] for d in dirs},
     low_observed_demand_pool=[dict(expert=i,max_observed_mass=max(max(norm(self.retained,d,l,i),norm(self.masked,d,l,i)) for d in dirs),
       mean_replacement_mass=mean(self.replacement,dirs,l,i)) for i in pool]))
  rows.sort(key=lambda r:(-r["priority_lost_mass"],-r["mean_lost_mass"],r["layer"],r["restore"]))
  total=sum(self.routes.values());changed=sum(self.changed.values())
  layers=[]
  for l in self.layers:
   cnt=sum(v for (d,p,ll),v in self.routes.items() if ll==l)
   dc=sum(v for (d,p,ll),v in self.direct_loss.items() if ll==l)
   ch=sum(v for (d,p,ll),v in self.changed.items() if ll==l)
   mass=math.fsum(norm(self.lost,d,l,e) for d in dirs for e in range(128) if e not in self.mask[l])/len(dirs)
   layers.append(dict(layer=l,route_rows=cnt,teacher_routes_with_removed_expert=dc,changed_routes=ch,mean_removed_teacher_mass=mass))
  return dict(status="EXPOSED_CPU_ROUTE_ATTRIBUTION_NOT_MASK_PROPOSAL",positions=dict(self.positions),route_rows=total,changed_routes=changed,
   direct_teacher_removed_rows=sum(self.direct_loss.values()),phase_counts={d:{p:dict(positions=self.phase_positions[d,p],changed=sum(self.changed[d,p,l] for l in self.layers),direct_loss=sum(self.direct_loss[d,p,l] for l in self.layers)) for p in ("prefill","decode")} for d in dirs},
   layers=sorted(layers,key=lambda r:(-r["mean_removed_teacher_mass"],r["layer"])),top_restore_priority=rows[:16],
   top_restore_by_direction={d:sorted(rows,key=lambda r:(-r["direction_lost_mass"][d],r["layer"],r["restore"]))[:8] for d in dirs},
   limitations="One exposed row/direction, teacher-forced, observational not causal. Removal pool is low observed demand only, not safe-to-remove. No new mask, no quality claim; actual independent G2 acceptance and prospective recurrent loss/protection groups required before bounded interventions.")
def run(root,queue_bytes,mask,complete_bytes):
 need(sha(queue_bytes)==QUEUE_SHA and dig(mask)==MASK_SHA and sha(complete_bytes)==TERMINAL_SHA,"exact completed experiment")
 q=json.loads(queue_bytes);c=json.loads(complete_bytes);runs={x["run_id"]:x for x in q["runs"]}
 need(c["runs"]==48 and c["status"]=="ORCHESTRATION_COMPLETE_NOT_INDEPENDENT_ACCEPTANCE","controller terminal")
 a=Attribution(mask)
 for d in DIRS:
  ks=[f"{p}/{d}/on" for p in ("full128","masked128")]
  for step in runs[ks[0]]["steps"]:
   name=f"step-{step['step']}.bin";out=[]
   for k in ks:
    f=root/"traces"/k/name;need(f.stat().st_size<=runs[k]["upper_bound_bytes"],"run bound")
    out.append(read_routes(f.read_bytes(),step,c["records"][k]["files"][name]))
   a.step(d,"prefill" if step["position"]<runs[ks[0]]["row"]["prompt_tokens"] else "decode",step["tokens"],*out)
 r=a.report();need(r["route_rows"]==41595 and r["changed_routes"]==30740,"actual terminal totals")
 return dict(terminal_sha256=TERMINAL_SHA,queue_sha256=QUEUE_SHA,mask_sha256=MASK_SHA,**r)
def selftest():
 mask={"1":list(range(1,97))};a=Attribution(mask)
 f={"ffn_moe_topk-1":list(range(8)),"ffn_moe_weights_scaled-1":[2.826/8]*8}
 m={"ffn_moe_topk-1":list(range(1,9)),"ffn_moe_weights_scaled-1":[2.826/8]*8}
 a.step("zh-my","decode",1,f,m);r=a.report()
 assert r["route_rows"]==r["changed_routes"]==r["direct_teacher_removed_rows"]==1
 assert r["top_restore_priority"][0]["restore"]==0 and abs(r["top_restore_priority"][0]["priority_lost_mass"]-.125)<1e-12
 assert all(x["expert"] not in range(1,9) for x in r["top_restore_priority"][0]["low_observed_demand_pool"])
 print("PASS original-ID lost mass, normalized direction, low-demand pool; no candidate model")
if __name__=="__main__":
 if sys.argv[1:]==["--selftest"]:selftest()
 else:
  root,qp,mp=map(P,sys.argv[1:]);mask=json.loads(mp.read_bytes())["candidates"]["96"]["kept"]
  print(json.dumps(run(root,qp.read_bytes(),mask,(root/"complete.json").read_bytes()),sort_keys=True,indent=2,allow_nan=False))
