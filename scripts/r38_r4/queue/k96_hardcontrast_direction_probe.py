"""R38-R4 fresh authored development contrast: BASE vs NGRAM only; no training, generation or candidate promotion. Prior negative gate remains unchanged. Direction and first-divergence sensitivity; no holdout."""
import datetime,hashlib,json,os,pathlib,subprocess,sys,time
R=pathlib.Path('/home/cc/.cache/mt-pruning')
Q=pathlib.Path(__file__).resolve().parent
P=R/'r38r4-k96-semantic-route-20261214-v1'
BASE=R/'r32-capability-recovery-v2'
MEM=R/'r38-r4-w1-memory-v1'
PRIOR=R/'r38-r4-m02-memory-v1-01/worker'
MODEL=R/'r28-candidates/swap8-96-q4_k_m.gguf'
TOK=R/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06'
PY=R/'r29-k64-qlora-feas-v1/venv/bin/python'
LEASE=pathlib.Path('/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh')
LD=pathlib.Path('/home/cc/.cache/v100-shared-lease')
PINS={MODEL:'adfbede85ca07d13646a5abd835c8974e73a12e23ad07287bec3d3bcc053290d',P/'k96_model.py':'bb31aeeeac4426392059226aad21861682ac62d42cb1ccec022e82dba42a48a9',BASE/'i60_gguf_linear.py':'f36d237e38492f80fa64632998bc81aa0582f37cfb9e589c0f55fabfb28ba7c6',TOK/'tokenizer.json':'ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7',MEM/'memory.py':'e718c14593558dfb145689f4846043111401ffd270263642e572f09f949f3b0a',MEM/'hierarchical_memory.py':'f094fd3a0e4dd7039cc835f98f28dce080e815bef55d36c89f0f98560a7b97d4',MEM/'hierarchical_coverage.py':'7e8fb705ccca55b346e6453b4ab9f22e6b2ddc6618f18b7ede37e37da510cea6',PRIOR/'NGRAM/12.pt':'baddfb046226941e19281a12c470803797920c187e7bb61abef251578d784313',PRIOR/'HIERARCHICAL/12.pt':'d48bd17bb8ecad657922f5c2838aa693c63126ba27e4bab174e4e0ad0f5491b2',PRIOR/'hierarchical-index.json':'cc1eb078926021fcc2c54b0cd42776af9b982a3d3501a5920813e61fe9414509',LEASE:'94d860a07defdbc509018b231def86be58ec115deacfda0503ec7d4bf59442e3'}
CASES=[["zh-my","unit","只买三袋米，不要买三箱。","ဆန် သုံးအိတ်ပဲ ဝယ်ပါ။ သုံးသေတ္တာ မဝယ်ပါနဲ့။","ဆန် သုံးသေတ္တာပဲ ဝယ်ပါ။ သုံးအိတ် မဝယ်ပါနဲ့။"],["my-zh","unit","ရေ နှစ်လီတာ လိုပါတယ်။","需要两升水。","需要两公斤水。"],["zh-my","negation","不要把灯打开。","မီး မဖွင့်ပါနဲ့။","မီး ဖွင့်ပါ။"],["my-zh","negation","ပြတင်းပေါက်ကို မပိတ်ပါနဲ့။","不要关窗。","请关窗。"],["zh-my","negation","这份文件还没有签字。","ဒီစာရွက်စာတမ်းကို လက်မှတ် မထိုးရသေးပါ။","ဒီစာရွက်စာတမ်းကို လက်မှတ် ထိုးပြီးပါပြီ။"],["my-zh","negation","ဒီနေ့ မလာပါနဲ့။","今天不要来。","今天请来。"],["zh-my","unit","请给我两升牛奶。","နို့ နှစ်လီတာ ပေးပါ။","နို့ နှစ်ကီလိုဂရမ် ပေးပါ။"],["my-zh","unit","ဆီ သုံးပုလင်း ဝယ်ပါ။","请买三瓶油。","请买三箱油。"],["zh-my","scope","只通知两位老师。","ဆရာ နှစ်ယောက်ကိုပဲ အကြောင်းကြားပါ။","ဆရာ အားလုံးကို အကြောင်းကြားပါ။"],["my-zh","scope","သူ့ကိုပဲ ပြောပါ။","只告诉他。","告诉所有人。"],["zh-my","time","八点以后才能进来。","ရှစ်နာရီနောက်မှ ဝင်လို့ရမယ်။","ရှစ်နာရီမတိုင်မီ ဝင်လို့ရမယ်။"],["my-zh","time","ညနေ ငါးနာရီမတိုင်မီ ပြန်လာပါ။","请在下午五点前回来。","请在下午五点后回来。"]]
FRESH=[]
# Six cases per contrast shard. 192 Engram forwards + 48 Loop forwards.
# Two fresh baseline-generation shards, conditional candidate generation shards.
SPECS=[('engram0',0,6),('engram1',6,12)]
ARMS=('BASE','NGRAM')
SEED=20261211
def need(x,m):
 if not x:raise RuntimeError(m)
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=2);f.write('\n')
def batch(k):return 'r38r4-k96-hardcontrast-'+k+'-20261214-v1'
def holder(k):return 'mt-r38r4-k96-hardcontrast-'+k
def out(k):return Q/k
def log(**v):
 v=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**v)
 with (Q/'events.ndjson').open('a') as f:f.write(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n')
 print(json.dumps(v),flush=True)
def paths():sys.path[:0]=[str(P),str(BASE),str(MEM),str(R/'r28-flex/llama.cpp/gguf-py')]
def check(full=False):
 for p,h in PINS.items():
  if p==MODEL and not full:need(p.stat().st_size==13933995680,'model size')
  else:need(sha(p)==h,'pin '+str(p))
def tokload():
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained(str(TOK),local_files_only=True,trust_remote_code=False)
 need(tok.eos_token_id==120025,'EOS');return tok
def prompt(tok,d,s):
 q=('将以下文本翻译为 \x60缅甸语\x60，注意**只需要输出翻译后的结果，不要额外解释**：\n\n\x60'+s+'\x60') if d=='zh-my' else ('Translate the following text into \x60Chinese\x60. Note that you should **only output the translated result without any additional explanation**:\n\n\x60'+s+'\x60')
 ids=tok.apply_chat_template([{'role':'user','content':q}],add_generation_prompt=True,tokenize=True,return_dict=True)['input_ids']
 if ids and isinstance(ids[0],list):ids=ids[0]
 need(ids and all(type(i)==int and 0<=i<120818 for i in ids),'prompt IDs');return ids
def memories(device):
 import torch
 from memory import Memory
 from hierarchical_memory import HierarchicalMemory
 ms={}
 for k,cls in [('NGRAM',Memory),('HIER',HierarchicalMemory)]:
  c=torch.load(PRIOR/('NGRAM' if k=='NGRAM' else 'HIERARCHICAL')/'12.pt',map_location='cpu',weights_only=True)
  need(c['step']==12,'checkpoint step');m=cls(seed=SEED);m.load_state_dict(c['model'],strict=True);del c
  ms[k]=m.to(device).eval().requires_grad_(False)
 raw=read(PRIOR/'hierarchical-index.json')
 slots=[{int(k):{int(t):int(n) for t,n in v.items()} for k,v in z.items()} for z in raw['slots']]
 return ms,slots
def address(ids,slots,arm):
 from memory import addresses
 from hierarchical_memory import indexed
 if arm=='NGRAM':return addresses(ids,[0]*len(ids),seed=SEED)[0],None
 return indexed(ids,slots,SEED)
def inject(h,ids,plen,arm,ms,slots):
 import torch
 ix,mask=address(ids,slots,arm)
 t=torch.tensor(ix,device=h.device,dtype=torch.long)[None,:]
 if arm=='NGRAM':z=ms['NGRAM'](h.float(),t).to(h.dtype)
 else:
  v=torch.tensor(mask,device=h.device,dtype=torch.bool)[None,:]
  z=ms['HIER'](h.float(),t,v).to(h.dtype)
 if arm=='HIER_PROMPT':
  z=torch.cat((z[:,:plen],h[:,plen:]),dim=1)
 return z
def stage():
 check(True);paths()
 import torch,numpy as np
 from gguf import GGUFReader
 from i60_gguf_linear import decode
 torch.set_num_threads(2);need(not torch.cuda.is_available(),'CPU only')
 tok=tokload();rows=[];gen=[]
 need(len(CASES)==12 and len(FRESH)==0 and len(set(x[2] for x in CASES+FRESH))==12,'unique authored sources')
 for i,(d,f,s,g,b) in enumerate(CASES):
  ids=prompt(tok,d,s);alts=[tok.encode(z,add_special_tokens=False)+[120025] for z in (g,b)]
  n=0
  while n<min(map(len,alts)) and alts[0][n]==alts[1][n]:n+=1
  need(n<min(map(len,alts))-1 and all(len(a)>1 and all(type(x)==int and 0<=x<120818 for x in a) for a in alts),'target divergence')
  rows.append(dict(case=i,direction=d,family=f,source=s,reference=g,wrong=b,ids=ids,alts=alts,first=n))
 for i,(d,f,s,g) in enumerate(FRESH):
  gen.append(dict(case=i,direction=d,family=f,source=s,reference=g,ids=prompt(tok,d,s),cap=96 if d=='zh-my' else 48))
 old=read(P/'panel.json')+read(R/'r38r4-k96-expanded-mechanism-20261214-v1'/'contrast_panel.json')+read(R/'r38r4-k96-expanded-mechanism-20261214-v1'/'generation_panel.json');need(not ({r['source'] for r in rows+gen}&{r['source'] for r in old}),'old source overlap')
 ms,slots=memories('cpu')
 g=GGUFReader(str(MODEL));emb=next(x for x in g.tensors if x.name=='token_embd.weight')
 checks=[]
 with torch.inference_mode():
  for row in rows+gen:
   ids=row['ids']+(row['alts'][0] if 'alts' in row else [])
   packed=torch.from_numpy(np.array(emb.data[np.array(ids,dtype=np.int64)],copy=True)).contiguous()
   h=decode(packed,emb.tensor_type.name).reshape(1,len(ids),2048)
   need(h.shape==(1,len(ids),2048) and bool(torch.isfinite(h).all()),'embedding')
   for arm in ARMS[1:]:
    ix,mask=address(ids,slots,arm);cut=max(1,len(ids)//2);a,b=address(ids[:cut],slots,arm)
    need(ix[:cut]==a and (mask is None or mask[:cut]==b),'causal address')
    z=inject(h,ids,len(row['ids']),arm,ms,slots)
    need(z.shape==h.shape and bool(torch.isfinite(z).all()),'memory ABI')
    if arm=='HIER_PROMPT':need(torch.equal(z[:,len(row['ids']):],h[:,len(row['ids']):]),'prompt mask')
   checks.append(dict(case=row['case'],tokens=len(ids),kind='contrast' if 'alts' in row else 'generation'))
  h=torch.zeros((1,2,2048));idx=torch.zeros((1,2,4),dtype=torch.long)
  from memory import OFFSETS
  for j,o in enumerate(OFFSETS):idx[...,j]=o
  need(torch.equal(ms['HIER'](h,idx,torch.zeros_like(idx,dtype=torch.bool)),h),'off identity')
 dump(Q/'contrast_panel.json',rows);dump(Q/'generation_panel.json',gen)
 for k,_,_ in SPECS:out(k).mkdir(mode=0o700)
 dump(Q/'preflight.json',dict(status='CPU_PREFLIGHT_PASS',source_sha=sha(pathlib.Path(__file__)),contrast_sha=sha(Q/'contrast_panel.json'),generation_sha=sha(Q/'generation_panel.json'),contrast_cases=12,generation_cases=0,embedding_memory_checks=checks,planned_contrast_forwards=48,base_generation_requests=0,conditional_candidate_generation_requests=0,optimizer_updates=0,specs=SPECS))
 print((Q/'preflight.json').read_text(),flush=True)
def verify(full=False):
 check(full);p=read(Q/'preflight.json')
 need(p['source_sha']==sha(pathlib.Path(__file__)) and p['contrast_sha']==sha(Q/'contrast_panel.json') and p['generation_sha']==sha(Q/'generation_panel.json'),'preflight drift')
def guard(k):
 v=read(LD/'lease.json');need(v['holder']==holder(k) and v['batch']==batch(k) and v['unit']==batch(k),'lease')
 need(datetime.datetime.fromisoformat(v['deadline_utc'].replace('Z','+00:00')).timestamp()>time.time(),'deadline')
def checkmem(k):
 import torch
 need(torch.cuda.max_memory_reserved()<=15300<<20,'memory guard');guard(k)
def hidden(model,ids,plen,arm,ms,slots,loop=False):
 import torch
 from i60_gguf_linear import decode
 t=torch.tensor(ids,device='cuda',dtype=torch.long)
 h=decode(model.emb[t].contiguous(),model.emb_kind).reshape(1,len(ids),2048)
 for l,layer in enumerate(model.blocks):
  h=layer(h)
  if l==3 and arm!='BASE':h=inject(h,ids,plen,arm,ms,slots)
  if l==23 and loop:
   u=h;z=h
   for j in range(20,24):z=model.blocks[j](z)
   h=(u.float()+.5*(z.float()-u.float())).to(u.dtype)
 return model.norm(h)
def score(model,row,arm,ms,slots,k,loop=False):
 import torch
 vals=[]
 for label,targets in zip(('correct','wrong'),row['alts']):
  ids=row['ids']+targets;plen=len(row['ids'])
  h=hidden(model,ids,plen,arm,ms,slots,loop)[:,plen-1:-1]
  need(h.shape[1]==len(targets),'target alignment')
  lp=[];gap=[];top=[];ranks=[]
  for j in range(0,len(targets),4):
   z=model.logits(h[:,j:j+4],chunk=2048).reshape(-1,120832)
   need(bool(torch.isfinite(z).all()),'finite')
   tt=torch.tensor(targets[j:j+4],device='cuda')
   l=torch.log_softmax(z.float(),-1);chosen=l.gather(1,tt[:,None]);v,ix=z.topk(2,dim=-1)
   lp+=chosen[:,0].cpu().tolist();gap+=(v[:,0]-v[:,1]).cpu().tolist();top+=ix[:,0].cpu().tolist();ranks+=((l>chosen).sum(-1)+1).cpu().tolist()
   checkmem(k)
  vals.append(dict(label=label,logp=lp,gap=gap,top=top,rank=ranks))
 return vals
def record(row,arm,v):
 c,b=v;f=row['first'];cp=c['logp'];bp=b['logp']
 return dict(case=row['case'],direction=row['direction'],family=row['family'],arm=arm,alternatives=v,content_margin=sum(cp[:-1])/(len(cp)-1)-sum(bp[:-1])/(len(bp)-1),sum_margin=sum(cp)-sum(bp),first_margin=cp[f]-bp[f],correct_content_mean=sum(cp[:-1])/(len(cp)-1))
def gate(b,c):return b<1.0 and c>=b+.25
def gated(base,loop):
 v=[]
 for b,c in zip(base,loop):
  use=[gate(x,y) for x,y in zip(b['gap'],c['gap'])]
  v.append(dict(label=b['label'],use=use,**{k:[y if u else x for x,y,u in zip(b[k],c[k],use)] for k in ('logp','gap','top','rank')}))
 return v
def aggregate():
 rows=[]
 for k,_,_ in SPECS:
  if k.startswith('engram') or k.startswith('loop'):
   t=read(out(k)/'terminal.json');need(t['status']=='DEVELOPMENT_DIAGNOSTIC_TERMINAL','contrast terminal')
   rows+=read(out(k)/'result.json')['rows']
 base={r['case']:r for r in rows if r['arm']=='BASE'};need(len(base)==24,'base coverage')
 summary=[]
 for arm in ('NGRAM','HIER_PROMPT','HIER_FULL','LOOP_HALF','LOOP_GATE'):
  a=[r for r in rows if r['arm']==arm];need(len(a)==24,'arm coverage '+arm)
  d=[r['content_margin']-base[r['case']]['content_margin'] for r in a]
  correct=[r['correct_content_mean']-base[r['case']]['correct_content_mean'] for r in a]
  flips=sum(base[r['case']]['first_margin']>0 and r['first_margin']<=0 for r in a)
  recover=sum(base[r['case']]['first_margin']<=0 and r['first_margin']>0 for r in a)
  direction={x:sum(d[i] for i,r in enumerate(a) if r['direction']==x)/12 for x in ('zh-my','my-zh')}
  # Development triage only, not production or independent acceptance.
  ok=arm!='LOOP_HALF' and sum(d)/24>=.01 and sum(x>0 for x in d)>=14 and min(direction.values())>=-.01 and flips==0 and sum(x<-.15 for x in correct)<=2
  summary.append(dict(arm=arm,mean_delta=sum(d)/24,positive=sum(x>0 for x in d),direction=direction,first_harm=flips,first_recovery=recover,correct_content_large_drop=sum(x<-.15 for x in correct),eligible_for_fresh_generation=ok))
 eligible=[r for r in summary if r['eligible_for_fresh_generation']]
 chosen=max(eligible,key=lambda x:x['mean_delta'])['arm'] if eligible else None
 dump(Q/'selection.json',dict(scope='EXPOSED_DEVELOPMENT_TRIAGE_NOT_FORMAL_ACCEPTANCE',summary=summary,selected=chosen))
 return chosen
def generate(model,row,arm,ms,slots,k,tok):
 import torch
 ids=list(row['ids']);plen=len(ids);generated=[];t0=time.monotonic();used=0
 for _ in range(row['cap']):
  guard(k)
  if arm=='LOOP_GATE':
   z=model.logits(hidden(model,ids,plen,'BASE',ms,slots)[:,-1:],chunk=2048).reshape(-1);v=z.topk(2).values;gap=float(v[0]-v[1])
   if gap<1.0:
    l=model.logits(hidden(model,ids,plen,'BASE',ms,slots,True)[:,-1:],chunk=2048).reshape(-1);lv=l.topk(2).values
    if gate(gap,float(lv[0]-lv[1])):z=l;used+=1
  else:z=model.logits(hidden(model,ids,plen,arm,ms,slots)[:,-1:],chunk=2048).reshape(-1)
  need(bool(torch.isfinite(z).all()),'finite');n=int(z.argmax());need(n<120818,'non-token ID')
  generated.append(n);ids.append(n);checkmem(k)
  if n==120025:break
  # Preserve partial progress without falsely counting a completed request.
  if len(generated)%16==0:log(event='GEN_PROGRESS',key=k,case=row['case'],tokens=len(generated))
 eos=generated[-1]==120025
 return dict(case=row['case'],direction=row['direction'],family=row['family'],arm=arm,source=row['source'],reference=row['reference'],hypothesis=tok.decode(generated,skip_special_tokens=True),tokens=generated,eos=eos,capped=not eos,seconds=time.monotonic()-t0,loop_accepted_tokens=used)
def worker(k):
 guard(k);verify(True);paths()
 import torch
 from gguf import GGUFReader
 from k96_model import Model,Store
 torch.set_num_threads(2);need(torch.cuda.get_device_capability()==(7,0) and torch.cuda.mem_get_info()[0]>=15000<<20,'V100 capacity')
 model=Model(Store(GGUFReader(str(MODEL)).tensors,device='cuda'),adapt=False).eval();need(not list(model.parameters()),'frozen')
 ms,slots=memories('cuda') if k.startswith('engram') or k.startswith('gencand') else ({},[])
 _,lo,hi=next(s for s in SPECS if s[0]==k);results=[]
 if k.startswith('engram') or k.startswith('loop'):
  panel=read(Q/'contrast_panel.json')
  for row in panel[lo:hi]:
   if k.startswith('engram'):
    for arm in ARMS:
     v=score(model,row,arm,ms,slots,k);r=record(row,arm,v);dump(out(k)/f'{row["case"]:02d}-{arm}.json',r);results.append(r)
   else:
    e='engram'+k[-1];t=read(out(e)/'terminal.json');need(t['status']=='DEVELOPMENT_DIAGNOSTIC_TERMINAL','baseline terminal')
    b=read(out(e)/f'{row["case"]:02d}-BASE.json');v=score(model,row,'BASE',ms,slots,k,True)
    for arm,vals in [('LOOP_HALF',v),('LOOP_GATE',gated(b['alternatives'],v))]:
     r=record(row,arm,vals);dump(out(k)/f'{row["case"]:02d}-{arm}.json',r);results.append(r)
 else:
  arm='BASE' if k.startswith('genbase') else read(Q/'selection.json')['selected'];need(arm in ('BASE','NGRAM','HIER_PROMPT','HIER_FULL','LOOP_GATE'),'selected arm')
  tok=tokload()
  for row in read(Q/'generation_panel.json')[lo:hi]:
   r=generate(model,row,arm,ms,slots,k,tok);dump(out(k)/f'{row["case"]:02d}-{arm}.json',r);results.append(r)
 dump(out(k)/'result.json',dict(status='DEVELOPMENT_DIAGNOSTIC_COMPLETE',rows=results,training_steps=0,promotion_eligible=False,peak_reserved_mib=torch.cuda.max_memory_reserved()>>20))
def ready():
 s=json.loads(subprocess.check_output([str(LEASE),'status'],text=True,timeout=15))
 return s['lease'] is None and s['locks_all_free']==1 and s['gpu_used_mib']==0 and s['gpu_compute_apps']==0 and s['mt_procs']==0 and s['mt_active_units']=='' and s['free_bytes']>=12<<30 and s['load1']<6
def run():
 verify();need(not (Q/'events.ndjson').exists(),'prior queue')
 for k,_,_ in SPECS:
  if k=='genbase0':
   chosen=aggregate();log(event='DEVELOPMENT_SELECTION',chosen=chosen)
  if k.startswith('gencand') and read(Q/'selection.json')['selected'] is None:
   dump(out(k)/'terminal.json',dict(status='NO_POSITIVE_CANDIDATE_NO_WORKER'));log(event='SKIP',key=k,reason='NO_POSITIVE_CANDIDATE');continue
  need(batch(k) not in (LD/'history.ndjson').read_text() and not (out(k)/'controller.json').exists(),'prior attempt')
  dump(out(k)/'controller.json',dict(status='WAITING_RESOURCE',batch=batch(k)));log(event='NEXT',key=k,batch=batch(k))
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
