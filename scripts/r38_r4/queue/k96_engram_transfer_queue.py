"""Bounded K96 frozen cross-base Engram transfer and generation queue.
Existing adapter checkpoints only, exposed development probes, no fit or optimizer."""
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
MEM=R/'r38-r4-w1-memory-v1'
PRIOR=R/'r38-r4-m02-memory-v1-01/worker'
TOK=R/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06'
PINS.update({MEM/'memory.py':'e718c14593558dfb145689f4846043111401ffd270263642e572f09f949f3b0a',MEM/'hierarchical_memory.py':'f094fd3a0e4dd7039cc835f98f28dce080e815bef55d36c89f0f98560a7b97d4',MEM/'hierarchical_coverage.py':'7e8fb705ccca55b346e6453b4ab9f22e6b2ddc6618f18b7ede37e37da510cea6',PRIOR/'NGRAM/12.pt':'baddfb046226941e19281a12c470803797920c187e7bb61abef251578d784313',PRIOR/'HIERARCHICAL/12.pt':'d48bd17bb8ecad657922f5c2838aa693c63126ba27e4bab174e4e0ad0f5491b2',PRIOR/'hierarchical-index.json':'cc1eb078926021fcc2c54b0cd42776af9b982a3d3501a5920813e61fe9414509',TOK/'tokenizer.json':'ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7'})
SPECS=[('ngram',3,8,40),('hier',3,8,40),('generation',3,2,0)]
ARMS=('BASE','FULL','PROMPT_ONLY','CONTINUATION_ONLY','MASKED_OFF')
SEED=20261211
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
def batch(k):return 'r38r4-k96-engram-transfer-'+k+'-20261214-v1'
def holder(k):return 'mt-r38r4-k96-engram-transfer-'+k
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
def memory(k):
 import torch
 from memory import Memory,addresses
 from hierarchical_memory import HierarchicalMemory,indexed
 cls=HierarchicalMemory if k=='hier' else Memory
 m=cls(seed=SEED)
 ck=torch.load(PRIOR/('HIERARCHICAL' if k=='hier' else 'NGRAM')/'12.pt',map_location='cpu',weights_only=True)
 need(ck['step']==12,'checkpoint step')
 m.load_state_dict(ck['model'],strict=True);del ck
 m.eval().requires_grad_(False)
 need(all(bool(torch.isfinite(t).all()) for t in m.parameters()),'finite memory')
 slots=None
 if k=='hier':
  raw=read(PRIOR/'hierarchical-index.json')
  slots=[{int(a):{int(b):int(c) for b,c in v.items()} for a,v in z.items()} for z in raw['slots']]
 def ix(ids,device):
  if k=='hier':
   i,v=indexed(ids,slots,SEED)
  else:
   i=addresses(ids,[0]*len(ids),seed=SEED)[0];v=[[True]*4 for _ in ids]
  return torch.tensor(i,device=device,dtype=torch.long)[None,:],torch.tensor(v,device=device,dtype=torch.bool)[None,:]
 def apply(h,i,v):
  return m(h.float(),i,v).to(h.dtype) if k=='hier' else m(h.float(),i).to(h.dtype)
 return m,ix,apply
def stage():
 a=check(True);rows=read(P/'panel.json');need(len(rows)==8,'panel')
 sys.path[:0]=[str(P),str(BASE),str(MEM),str(R/'r28-flex/llama.cpp/gguf-py')]
 import torch,numpy as np
 from gguf import GGUFReader
 from i60_gguf_linear import decode
 torch.set_num_threads(2);need(not torch.cuda.is_available(),'CPU')
 g=GGUFReader(str(MODEL));emb=next(x for x in g.tensors if x.name=='token_embd.weight')
 probes=[]
 for k in ('ngram','hier'):
  m,ix,apply=memory(k)
  for j,r in enumerate(rows):
   n=r['first_divergence'];good,bad=r['alts'];need(good[:n]==bad[:n] and a['rows'][j]['good_token']==good[n] and a['rows'][j]['bad_token']==bad[n],'alignment')
   ids=r['ids']+good[:n]
   h=decode(torch.from_numpy(np.array(emb.data[ids],copy=True)).contiguous(),emb.tensor_type.name).reshape(1,len(ids),2048).float()
   i,v=ix(ids,'cpu');need(i.shape==v.shape==(1,len(ids),4),'index shape')
   with torch.inference_mode():z=apply(h,i,v)
   need(z.shape==h.shape and bool(torch.isfinite(z).all()),'finite residual')
   need(torch.equal(ix(ids[:-1],'cpu')[0],i[:,:-1]) and torch.equal(ix(ids[:-1],'cpu')[1],v[:,:-1]),'causal index')
   need(torch.equal(torch.where(torch.zeros((1,len(ids),1),dtype=torch.bool),z,h),h),'off exact')
   probes.append(dict(memory=k,case=j,tokens=len(ids),active=int(v.sum()),relative=float((z-h).norm()/h.norm().clamp_min(1e-12))))
 for k,_,_,_ in SPECS:out(k).mkdir(mode=0o700)
 dump(Q/'preflight.json',dict(status='CPU_PREFLIGHT_PASS',source_sha=sha(pathlib.Path(__file__)),specs=SPECS,prior_result_sha=PINS[P/'result.json'],model_sha=PINS[MODEL],cpu_probes=probes,forwards=80,generation_cap=4,optimizer_updates=0))
 print((Q/'preflight.json').read_text(),flush=True)
def guard(k):
 v=read(LD/'lease.json');need(v['holder']==holder(k) and v['batch']==batch(k) and v['unit']==batch(k),'lease identity')
 need(datetime.datetime.fromisoformat(v['deadline_utc'].replace('Z','+00:00')).timestamp()>time.time(),'deadline')
def worker(k):
 guard(k);prior=check(True);pre=read(Q/'preflight.json');need(pre['source_sha']==sha(pathlib.Path(__file__)),'driver drift')
 sys.path[:0]=[str(P),str(BASE),str(MEM),str(R/'r28-flex/llama.cpp/gguf-py')]
 import torch
 from gguf import GGUFReader
 from k96_model import Model,Store
 from i60_gguf_linear import decode
 torch.set_num_threads(2);need(torch.cuda.get_device_capability()==(7,0) and torch.cuda.mem_get_info()[0]>=15000<<20,'V100 capacity')
 model=Model(Store(GGUFReader(str(MODEL)).tensors,device='cuda'),adapt=False).eval();need(not list(model.parameters()),'frozen')
 rows=read(P/'panel.json')
 def forward(ids,boundary,arm,mem=None):
  t=torch.tensor(ids,device='cuda',dtype=torch.long)
  h=decode(model.emb[t].contiguous(),model.emb_kind).reshape(1,len(ids),2048)
  rel=0.
  for l,layer in enumerate(model.blocks):
   h=layer(h)
   if l==3 and arm!='BASE':
    _,ix,apply=mem;i,v=ix(ids,'cuda');z=apply(h,i,v)
    pos=torch.arange(len(ids),device='cuda')[None,:,None]
    active=torch.ones_like(pos,dtype=torch.bool) if arm=='FULL' else pos<boundary if arm=='PROMPT_ONLY' else pos>=boundary if arm=='CONTINUATION_ONLY' else torch.zeros_like(pos,dtype=torch.bool)
    q=torch.where(active,z,h);rel=float((q.float()-h.float()).norm()/h.float().norm().clamp_min(1e-12));h=q
  logits=model.logits(model.norm(h)[:,-1:]).reshape(-1)
  need(bool(torch.isfinite(logits).all()),'finite')
  need(torch.cuda.max_memory_reserved()<=15300<<20,'memory guard');guard(k)
  return logits,rel
 results=[]
 with torch.inference_mode():
  if k!='generation':
   mem=memory(k);mem[0].cuda()
   for j,r in enumerate(rows):
    n=r['first_divergence'];g,b=r['alts'];ids=r['ids']+g[:n];base=None
    for arm in ARMS:
     guard(k);z,rel=forward(ids,len(r['ids']),arm,mem)
     m=float(z[g[n]]-z[b[n]])
     if arm=='BASE':
      base=z.clone();base_margin=m
      need(abs(m-prior['rows'][j]['margin'])<=.05,'baseline drift')
     if arm=='MASKED_OFF':need(torch.equal(z,base),'off parity')
     rec=dict(case=j,family=r['family'],memory=k,arm=arm,margin=m,delta=m-base_margin,relative_residual=rel,max_logit_diff=float((z-base).abs().max()))
     dump(out(k)/f'{j:02d}-{arm}.json',rec);results.append(rec)
   dump(out(k)/'result.json',dict(status='DEVELOPMENT_DIAGNOSTIC_COMPLETE',rows=results,forwards=40,training_steps=0,promotion_eligible=False,peak_reserved_mib=torch.cuda.max_memory_reserved()>>20))
  else:
   # Candidate must improve both failed unit forms materially and retain six positive controls.
   choices=[]
   for mk in ('ngram','hier'):
    t=read(out(mk)/'terminal.json');need(t['rc']==0 and t['release']['tree_terminated'],'predecessor')
    rr=read(out(mk)/'result.json')['rows']
    for arm in ARMS[1:4]:
     a=[x for x in rr if x['arm']==arm];need(len(a)==8,'case set')
     if all(x['delta']>=.5 for x in a[:2]) and all(x['margin']>0 and x['delta']>=-1 for x in a[2:]):
      choices.append((min(x['delta'] for x in a[:2]),mk,arm))
   winner=max(choices) if choices else None
   dump(out(k)/'selection.json',dict(winner=winner,eligible=choices,criterion='both unit margins +0.5, six controls positive and delta>=-1',scope='DEVELOPMENT_ONLY'))
   # Base generation provides direct research-runtime/native check even when transfer negative.
   from transformers import AutoTokenizer
   tok=AutoTokenizer.from_pretrained(str(TOK),local_files_only=True,trust_remote_code=False)
   need(tok.eos_token_id==120025,'eos')
   variants=[('BASE',None)]
   if winner:
    mem=memory(winner[1]);mem[0].cuda();variants.append((winner[2],mem))
   for j in (0,1):
    r=rows[j]
    for arm,mem in variants:
     ids=list(r['ids']);generated=[];started=time.monotonic()
     for step in range(112):
      guard(k);z,_=forward(ids,len(r['ids']),arm,mem)
      z[120818:]=float('-inf');v=int(z.argmax())
      generated.append(v);ids.append(v)
      if v==120025:break
      if step%8==7:
       p=out(k)/f'{j:02d}-{arm}.progress.ndjson'
       with p.open('a') as f:f.write(json.dumps(dict(tokens=len(generated),seconds=time.monotonic()-started))+'\n')
     rec=dict(case=j,family=r['family'],arm=arm,source=r['source'],reference=r['reference'],hypothesis=tok.decode(generated,skip_special_tokens=True),generated_ids=generated,eos=generated[-1]==120025,capped=generated[-1]!=120025,seconds=time.monotonic()-started)
     dump(out(k)/f'{j:02d}-{arm}.json',rec);results.append(rec)
   dump(out(k)/'result.json',dict(status='DEVELOPMENT_DIAGNOSTIC_COMPLETE',rows=results,selection=winner,generation_requests=len(results),training_steps=0,promotion_eligible=False,peak_reserved_mib=torch.cuda.max_memory_reserved()>>20))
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
  rc=subprocess.call([str(LEASE),'run','--holder',holder(k),'--project','mt-pruning-platform','--batch',batch(k),'--kind','gpu','--unit',batch(k),'--max-minutes',('150' if k=='generation' else '60'),'--hold-akg-lock','--',str(PY),'-B',str(pathlib.Path(__file__)),'worker',k])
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
