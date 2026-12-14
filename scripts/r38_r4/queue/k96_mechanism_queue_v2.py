"""Finite sequential K96 semantic mechanism diagnostics; frozen inference only.
Each child owns original shared lease; never retry failed batch; no fit/production claims."""
import pathlib,json,hashlib,subprocess,datetime,time,sys,os
R=pathlib.Path('/home/cc/.cache/mt-pruning')
Q=pathlib.Path(__file__).resolve().parent
P=R/'r38r4-k96-semantic-route-20261214-v1'
BASE=R/'r32-capability-recovery-v2'
MODEL=R/'r28-candidates/swap8-96-q4_k_m.gguf'
PY=R/'r29-k64-qlora-feas-v1/venv/bin/python'
LEASE=pathlib.Path('/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh')
LD=pathlib.Path('/home/cc/.cache/v100-shared-lease')
PINS={MODEL:'adfbede85ca07d13646a5abd835c8974e73a12e23ad07287bec3d3bcc053290d',P/'k96_model.py':'bb31aeeeac4426392059226aad21861682ac62d42cb1ccec022e82dba42a48a9',P/'panel.json':'942b1f1bf08021a90e1d6826fc6a3069dd289a4dd130f6ec6655a98a1be70fdd',P/'result.json':'a88fedd47e71d7f15877ece8826d4892b70ccf8fef43eedb333bf8a71edc1868',BASE/'i60_gguf_linear.py':'f36d237e38492f80fa64632998bc81aa0582f37cfb9e589c0f55fabfb28ba7c6',LEASE:'94d860a07defdbc509018b231def86be58ec115deacfda0503ec7d4bf59442e3'}
SPECS=[('loop15',15,8,16),('loop20',20,8,16),('route21',21,4,12)]
def need(x,m):
 if not x:raise RuntimeError(m)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,x):
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=2);f.write('\n')
def batch(k):return 'r38r4-k96-mechanism-'+k+'-20261214-v2'
def holder(k):return 'mt-r38r4-k96-mechanism-'+k
def out(k):return Q/k
def log(**v):
 v=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**v)
 with (Q/'events.ndjson').open('a') as f:f.write(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n')
 print(json.dumps(v),flush=True)
def check(full=False):
 for p,h in PINS.items():
  if p==MODEL and not full:need(p.stat().st_size==13933995680,'model size')
  else:need(sha(p)==h,'pin '+str(p))
 t=read(P/'terminal.json');need(t['rc']==0 and t['release']['tree_terminated'] is True,'prior terminal')
 a=read(P/'result.json');need(len(a['rows'])==8 and all(x['observer_max_logit_diff']==0 and len(x['routes'])==47 for x in a['rows']),'prior route coverage')
 return a
def stage():
 a=check(True);rows=read(P/'panel.json');need(len(rows)==8,'panel')
 for i,(r,b) in enumerate(zip(rows,a['rows'])):
  n=r['first_divergence'];g,w=r['alts']
  need(b['case']==i and g[:n]==w[:n] and g[n]==b['good_token'] and w[n]==b['bad_token'] and n<min(len(g),len(w))-1,'target alignment')
  need(all(len(x['experts'])==8 and len(x['ranked9'])==9 and len(set(x['ranked9']))==9 for x in b['routes'].values()),'route inventory')
 # CPU numerical contract for renormalized top8 substitution, no model training.
 import torch
 torch.set_num_threads(2);need(not torch.cuda.is_available(),'CPU stage')
 # Real packed embedding slice regression on all eight prior prompt lengths.
 import numpy as np
 sys.path[:0]=[str(BASE),str(R/'r28-flex/llama.cpp/gguf-py')]
 from gguf import GGUFReader
 from i60_gguf_linear import decode
 g=GGUFReader(str(MODEL));emb=next(x for x in g.tensors if x.name=='token_embd.weight')
 shapes=[]
 for row in rows:
  n=row['first_divergence'];t=torch.tensor(row['ids']+row['alts'][0][:n],dtype=torch.long)[None,:]
  packed=torch.from_numpy(np.array(emb.data[t.reshape(-1).numpy()],copy=True)).contiguous()
  need(packed.ndim==2,'packed shape')
  h=decode(packed,emb.tensor_type.name).reshape(1,t.shape[-1],2048)
  need(h.shape==(1,t.shape[-1],2048) and bool(torch.isfinite(h).all()),'embedding regression')
  shapes.append(dict(tokens=t.shape[-1],packed_shape=list(packed.shape),hidden_shape=list(h.shape)))
 fixtures=[]
 for i in range(4):
  x=a['rows'][i]['routes']['21'];s=x['ranked9'];need(set(s[:8])==set(x['experts']),'top8 identity')
  p=torch.tensor([.1,.2,.3,.4,.5,.6,.7,.8,.9],dtype=torch.float64)
  for ids in (list(range(8)),list(range(7))+[8]):
   w=p[ids];w=w/w.sum()*2.826
   need(len(set(ids))==8 and abs(float(w.sum())-2.826)<1e-12,'weights')
  fixtures.append(dict(case=i,layer=21,removed=s[7],added=s[8]))
 for k,_,_,_ in SPECS:out(k).mkdir(mode=0o700)
 dump(Q/'preflight.json',dict(status='CPU_PREFLIGHT_PASS',source_sha=sha(pathlib.Path(__file__)),specs=SPECS,prior_result_sha=PINS[P/'result.json'],model_sha=PINS[MODEL],route_fixtures=fixtures,embedding_regression=shapes,forwards=sum(s[3] for s in SPECS),optimizer_updates=0))
 print((Q/'preflight.json').read_text(),flush=True)
def guard(k):
 v=read(LD/'lease.json');need(v['holder']==holder(k) and v['batch']==batch(k) and v['unit']==batch(k),'lease identity')
 need(datetime.datetime.fromisoformat(v['deadline_utc'].replace('Z','+00:00')).timestamp()>time.time(),'deadline')
def worker(k):
 guard(k);prior=check(True);pre=read(Q/'preflight.json');need(pre['source_sha']==sha(pathlib.Path(__file__)),'driver drift')
 sys.path[:0]=[str(P),str(BASE),str(R/'r28-flex/llama.cpp/gguf-py')]
 import torch
 import torch.nn.functional as F
 from gguf import GGUFReader
 from k96_model import Model,Store
 from i60_gguf_linear import decode
 torch.set_num_threads(2);need(torch.cuda.get_device_capability()==(7,0) and torch.cuda.mem_get_info()[0]>=15000<<20,'V100 capacity')
 model=Model(Store(GGUFReader(str(MODEL)).tensors,device='cuda'),adapt=False).eval();need(not list(model.parameters()),'frozen')
 _,layer,ncases,nforwards=next(s for s in SPECS if s[0]==k)
 rows=read(P/'panel.json');results=[]
 def margin(h,r):
  logits=model.logits(model.norm(h)[:,-1:],chunk=4096).reshape(-1)
  need(bool(torch.isfinite(logits).all()),'finite')
  n=r['first_divergence'];g,b=r['alts'];return float(logits[g[n]]-logits[b[n]])
 with torch.inference_mode():
  for i,r in enumerate(rows[:ncases]):
   guard(k);n=r['first_divergence'];t=torch.tensor(r['ids']+r['alts'][0][:n],device='cuda',dtype=torch.long)[None,:]
   base=prior['rows'][i]['margin']
   if k.startswith('loop'):
    for alpha in (.5,1.):
     h=decode(model.emb[t.reshape(-1)].contiguous(),model.emb_kind).reshape(1,t.shape[-1],2048)
     for l in range(layer+4):h=model.blocks[l](h)
     u=h;z=h
     for l in range(layer,layer+4):z=model.blocks[l](z)
     h=z if alpha==1 else (u.float()+alpha*(z.float()-u.float())).to(u.dtype)
     for l in range(layer+4,48):h=model.blocks[l](h)
     m=margin(h,r);rec=dict(case=i,family=r['family'],arm='HALF' if alpha==.5 else 'FULL',window=[layer,layer+3],baseline=base,margin=m,delta=m-base)
     dump(out(k)/f'{i:02d}-{rec["arm"]}.json',rec);results.append(rec)
     need(torch.cuda.max_memory_reserved()<=15300<<20,'memory guard');guard(k)
   else:
    # Matched clean forward and last-token recomputation control precede swap.
    # Only one layer and one token affected; shared branch retained.
    for mode in ('CLEAN','RECOMPUTE','SWAP'):
     route={}
     def replace(module,args,result):
      v=args[0].reshape(-1,2048)[-1:];p=F.linear(v.float(),module.router).sigmoid();scores=p+module.bias
      orig=scores.topk(8,dim=-1,sorted=False).indices[0];rank=scores.topk(9,dim=-1,sorted=True).indices[0]
      need(set(orig.tolist())==set(rank[:8].tolist()),'top8 tie')
      ids=orig.clone()
      if mode=='SWAP':ids[ids==rank[7]]=rank[8]
      w=p[0,ids];w=w/(w.sum()+1e-20)*2.826
      z=torch.zeros_like(v)
      for ex in sorted(ids.tolist()):
       slot=int((ids==ex).nonzero()[0,0]);y=module.down(F.silu(module.gate(v,ex))*module.up(v,ex),ex)
       z+=(y*w[slot]).to(v.dtype)
      y=z+module.shared(v)
      q=result.clone();q.reshape(-1,2048)[-1:]=y
      route.update(original=orig.tolist(),selected=ids.tolist(),removed=int(rank[7]),added=int(rank[8]))
      return q
     hook=None if mode=='CLEAN' else model.blocks[layer].mlp.register_forward_hook(replace)
     try:
      logits=model(t, last_only=True).reshape(-1);need(bool(torch.isfinite(logits).all()),'finite');g,b=r['alts'];m=float(logits[g[n]]-logits[b[n]])
     finally:
      if hook:hook.remove()
     rec=dict(case=i,family=r['family'],arm=mode,layer=layer,baseline=base,margin=m,delta=m-base,route=route)
     dump(out(k)/f'{i:02d}-{mode}.json',rec);results.append(rec)
     need(torch.cuda.max_memory_reserved()<=15300<<20,'memory guard');guard(k)
    clean,control,swap=results[-3:];valid=abs(clean['margin']-base)<=.05 and abs(control['margin']-clean['margin'])<=.05
    dump(out(k)/f'{i:02d}-interpretation.json',dict(case=i,valid=valid,control_delta=control['margin']-clean['margin'],swap_delta=swap['margin']-control['margin'],scope='LOCAL_COUNTERFACTUAL_NOT_GENERATION'))
 dump(out(k)/'result.json',dict(status='DEVELOPMENT_DIAGNOSTIC_COMPLETE',rows=results,forwards=nforwards,training_steps=0,promotion_eligible=False,peak_reserved_mib=torch.cuda.max_memory_reserved()>>20))
def ready():
 s=json.loads(subprocess.check_output([str(LEASE),'status'],text=True,timeout=15))
 return s['lease'] is None and s['locks_all_free']==1 and s['gpu_used_mib']==0 and s['gpu_compute_apps']==0 and s['mt_procs']==0 and s['mt_active_units']=='' and s['free_bytes']>=12<<30 and s['load1']<6
def run():
 check();need(read(Q/'preflight.json')['source_sha']==sha(pathlib.Path(__file__)),'preflight drift')
 for k,_,_,n in SPECS:
  need(batch(k) not in (LD/'history.ndjson').read_text() and not (out(k)/'controller.json').exists(),'prior attempt')
  log(event='NEXT',key=k,batch=batch(k),forwards=n)
  dump(out(k)/'controller.json',dict(status='WAITING_RESOURCE',batch=batch(k)))
  end=time.monotonic()+21600
  while time.monotonic()<end:
   try:
    if ready():break
   except (ValueError,KeyError,TypeError,subprocess.SubprocessError):pass
   time.sleep(20)
  else:
   dump(out(k)/'terminal.json',dict(status='RESOURCE_DEFERRED_NO_WORKER'));log(event='DEFERRED',key=k);break
  need(batch(k) not in (LD/'history.ndjson').read_text(),'prior batch')
  rc=subprocess.call([str(LEASE),'run','--holder',holder(k),'--project','mt-pruning-platform','--batch',batch(k),'--kind','gpu','--unit',batch(k),'--max-minutes','60','--hold-akg-lock','--',str(PY),'-B',str(pathlib.Path(__file__)),'worker',k])
  ev=[json.loads(x) for x in (LD/'history.ndjson').read_text().splitlines() if batch(k) in x]
  a=[x for x in ev if x.get('event')=='acquire' and x.get('batch')==batch(k)];r=[x for x in ev if x.get('event')=='release' and x.get('batch')==batch(k)]
  ok=rc==0 and len(a)==len(r)==1 and r[0]['rc']==0 and r[0]['tree_terminated'] is True and (out(k)/'result.json').exists()
  receipt=dict(status='DEVELOPMENT_DIAGNOSTIC_TERMINAL' if ok else 'HOLD_NO_REPLAY',rc=rc,release=r[-1] if r else None)
  dump(out(k)/'terminal.json',receipt);log(event='TERMINAL',key=k,receipt=receipt)
  need(not (LD/'lease.json').exists(),'lease remains')
  if not ok:break
 log(event='QUEUE_TERMINAL')
if __name__=='__main__':
 os.umask(0o077)
 if sys.argv[1]=='stage':stage()
 elif sys.argv[1]=='run':run()
 elif sys.argv[1]=='worker':worker(sys.argv[2])
 else:raise SystemExit(64)
