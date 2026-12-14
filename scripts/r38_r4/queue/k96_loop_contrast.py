"""K96 packed inference-only Loop diagnostic. Exact K96 Q4, authored development contrast.
No fit data, adapters, parameter updates, or native-runtime equivalence claim."""
import ast,datetime,hashlib,json,os,pathlib,subprocess,sys,time
R=pathlib.Path('/home/cc/.cache/mt-pruning')
OUT=pathlib.Path(__file__).resolve().parent
BASE=R/'r32-capability-recovery-v2'
MODEL=R/'r28-candidates/swap8-96-q4_k_m.gguf'
MODEL_SHA='adfbede85ca07d13646a5abd835c8974e73a12e23ad07287bec3d3bcc053290d'
TOK=R/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06'
PY=R/'r29-k64-qlora-feas-v1/venv/bin/python'
LEASE=pathlib.Path('/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh')
LD=pathlib.Path('/home/cc/.cache/v100-shared-lease')
BATCH='r38r4-k96-loop-contrast-20261214-v1'
HOLDER='mt-r38r4-k96-loop-contrast'
PINS={BASE/'i61_gguf_model.py':'a432080fcd56e76435f8d69edf62044aa75e618c39b15a5e42bfd1f83359dd35',BASE/'i60_gguf_linear.py':'f36d237e38492f80fa64632998bc81aa0582f37cfb9e589c0f55fabfb28ba7c6',TOK/'tokenizer.json':'ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7',LEASE:'94d860a07defdbc509018b231def86be58ec115deacfda0503ec7d4bf59442e3'}
CASES=[
('zh-my','如果没有收到付款，就不要发货。','ငွေပေးချေမှု မရသေးရင် ကုန်ပစ္စည်း မပို့ပါနဲ့။','ငွေပေးချေမှု မရသေးရင် ကုန်ပစ္စည်း ပို့ပါ။','conditional_negation'),
('zh-my','先检查电源，然后关闭设备。','ပါဝါကို အရင်စစ်ပြီးမှ စက်ကို ပိတ်ပါ။','စက်ကို အရင်ပိတ်ပြီးမှ ပါဝါကို စစ်ပါ။','sequence'),
('my-zh','ပစ္စည်းကို မြောက်ဘက်တံခါးကနေ ယူလာပါ။','请从北门把物品拿来。','请从南门把物品拿来。','entity_relation'),
('my-zh','ငွေမပေးရသေးတဲ့သူတွေကိုပဲ စာပို့ပါ။','只给尚未付款的人发消息。','只给已经付款的人发消息。','conditional_scope')]
ARMS={'BASE':0.0,'BLEND_HALF':0.5,'SHARED':1.0}
def need(x,msg):
 if not x:raise RuntimeError(msg)
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def dump(name,x):
 with (OUT/name).open('x') as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=2);f.write('\n')
def read(name):return json.loads((OUT/name).read_text())
def check():
 for p,h in PINS.items():need(digest(p)==h,'pin '+str(p))
 need(MODEL.stat().st_size==13933995680,'model size')
def loader():
 s=(BASE/'i61_gguf_model.py').read_text()
 replacements=[
 ("super().__init__();w,_=store.get(name,('F16',),shape);self.register_buffer('weight',w);self.adapt=adapt","super().__init__();assert not adapt;w,k=store.get(name,('F16','Q4_K','Q6_K'),shape);self.register_buffer('weight',w);self.kind=k;self.adapt=False"),
 ("z=F.linear(x,self.weight)","from i60_gguf_linear import FrozenLinearFn\n  z=F.linear(x,self.weight) if self.kind=='F16' else FrozenLinearFn.apply(x,self.weight,self.kind)"),
 ("(64,*shape)","(96,*shape)"),("(64,2048)","(96,2048)"),("(64,)","(96,)")]
 for a,b in replacements:
  need(s.count(a)==1,'unexpected source geometry '+a);s=s.replace(a,b)
 ast.parse(s)
 return s
def paths():
 sys.path[:0]=[str(OUT),str(BASE),str(R/'r28-flex/llama.cpp/gguf-py')]
def prompts():
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained(str(TOK),local_files_only=True,trust_remote_code=False)
 need(tok.eos_token_id==120025,'eos')
 rows=[]
 for d,s,c,w,f in CASES:
  prompt=('将以下文本翻译为 \x60缅甸语\x60，注意**只需要输出翻译后的结果，不要额外解释**：\n\n\x60'+s+'\x60') if d=='zh-my' else ('Translate the following text into \x60Chinese\x60. Note that you should **only output the translated result without any additional explanation**:\n\n\x60'+s+'\x60')
  ids=tok.apply_chat_template([{'role':'user','content':prompt}],add_generation_prompt=True,tokenize=True,return_dict=True)['input_ids']
  if ids and isinstance(ids[0],list):ids=ids[0]
  alts=[tok.encode(z,add_special_tokens=False)+[120025] for z in (c,w)]
  need(all(type(i)==int and 0<=i<120818 for z in [ids,*alts] for i in z),'ids')
  k=0
  while k<min(map(len,alts)) and alts[0][k]==alts[1][k]:k+=1
  need(k<min(map(len,alts)),'distinct alternatives')
  rows.append(dict(direction=d,source=s,reference=c,wrong=w,family=f,ids=ids,alts=alts,first_divergence=k))
 return rows
def stage():
 check();paths()
 import torch,numpy as np
 from gguf import GGUFReader
 from gguf.quants import dequantize
 from i60_gguf_linear import decode,FrozenLinear
 torch.set_num_threads(2);need(not torch.cuda.is_available(),'CPU preflight only')
 need(digest(MODEL)==MODEL_SHA,'model hash')
 s=loader();p=OUT/'k96_model.py'
 with p.open('x') as f:f.write(s)
 from k96_model import Model
 g=GGUFReader(str(MODEL));t={x.name:x for x in g.tensors}
 # Meta-store validates every real tensor's shape and type without allocating model payload.
 class MetaStore:
  def __init__(self):self.tensors=t;self.used=set();self.bytes=0
  def get(self,name,kind,shape):
   x=t[name];need(name not in self.used and x.tensor_type.name in kind and tuple(map(int,x.shape))[::-1]==shape,'contract '+name)
   self.used.add(name);self.bytes+=int(x.n_bytes)
   dtype=torch.uint8 if x.tensor_type.name in ('Q4_K','Q6_K') else {'F16':torch.float16,'F32':torch.float32}[x.tensor_type.name]
   return torch.empty(tuple(x.data.shape),dtype=dtype,device='meta'),x.tensor_type.name
 mstore=MetaStore();m=Model(mstore,adapt=False);need(len(mstore.used)==766 and not list(m.parameters()),'frozen 766')
 probes=[]
 for n in ['blk.1.attn_q.weight','blk.1.attn_v.weight','blk.0.ffn_down.weight','blk.1.ffn_gate_exps.weight']:
  x=t[n];a=np.array(x.data[0,:8] if x.data.ndim==3 else x.data[:8],copy=True);q=torch.from_numpy(a).contiguous()
  b=decode(q,x.tensor_type.name,torch.float32);ref=torch.from_numpy(np.array(dequantize(a,x.tensor_type),copy=True)).float()
  v=torch.randn((2,b.shape[1]),generator=torch.Generator().manual_seed(20261214))
  we=float((b-ref).abs().max());fe=float((FrozenLinear(q,x.tensor_type.name)(v)-v@ref.T).abs().max())
  need(we<=1e-6 and fe<=1e-5,'operator parity')
  probes.append(dict(name=n,kind=x.tensor_type.name,weight_error=we,forward_error=fe))
 r=torch.from_numpy(np.array(t['blk.1.ffn_gate_inp.weight'].data,copy=True));bias=torch.from_numpy(np.array(t['blk.1.exp_probs_b'].data,copy=True))
 v=torch.randn((3,2048),generator=torch.Generator().manual_seed(20261214));prob=(v@r.T).sigmoid();ids=(prob+bias).topk(8,dim=-1,sorted=False).indices;w=prob.gather(1,ids);w=w/w.sum(-1,keepdim=True)*2.826
 need(r.shape==(96,2048) and ids.shape==(3,8) and int(ids.max())<96 and float((w.sum(-1)-2.826).abs().max())<1e-6,'router')
 rows=prompts();dump('panel.json',rows)
 dump('preflight.json',dict(status='CPU_PREFLIGHT_PASS',model_sha=MODEL_SHA,loader_sha=digest(p),panel_sha=digest(OUT/'panel.json'),tensors=len(mstore.used),payload_bytes=mstore.bytes,operators=probes,router_ids=ids.tolist(),cases=4,arms=list(ARMS),forwards=24,optimizer_updates=0))
 print((OUT/'preflight.json').read_text(),flush=True)
def guard():
 v=json.loads((LD/'lease.json').read_text())
 need(v['holder']==HOLDER and v['batch']==BATCH and v['unit']==BATCH,'lease identity')
 need(datetime.datetime.fromisoformat(v['deadline_utc'].replace('Z','+00:00')).timestamp()>time.time(),'lease deadline')
def verify():
 check();p=read('preflight.json')
 need(p['status']=='CPU_PREFLIGHT_PASS' and p['model_sha']==MODEL_SHA and digest(OUT/'k96_model.py')==p['loader_sha'] and digest(OUT/'panel.json')==p['panel_sha'],'preflight identity')
 need((OUT/'k96_model.py').read_text()==loader(),'loader transformation')
def worker():
 guard();verify();paths()
 import torch
 from gguf import GGUFReader
 from k96_model import Model,Store
 from i60_gguf_linear import decode
 torch.set_num_threads(2);need(torch.cuda.get_device_capability()==(7,0),'V100')
 need(torch.cuda.mem_get_info()[0]>=15000<<20,'initial capacity')
 need(digest(MODEL)==MODEL_SHA,'target hash')
 model=Model(Store(GGUFReader(str(MODEL)).tensors,device='cuda'),adapt=False).eval();need(not list(model.parameters()),'frozen')
 rows=read('panel.json');results=[]
 with torch.inference_mode():
  for k,row in enumerate(rows):
   for arm,alpha in ARMS.items():
    vals=[]
    for label,targets in zip(('correct','wrong'),row['alts']):
     guard()
     t=torch.tensor(row['ids']+targets,device='cuda',dtype=torch.long)
     h=decode(model.emb[t].contiguous(),model.emb_kind).reshape(1,t.shape[-1],2048)
     for l in range(19):h=model.blocks[l](h)
     u=h
     if alpha:
      z=u
      for l in range(15,19):z=model.blocks[l](z)
      h=z if alpha==1.0 else (u.float()+alpha*(z.float()-u.float())).to(u.dtype)
     delta=float((h.float()-u.float()).norm()/u.float().norm().clamp_min(1e-12))
     for l in range(19,48):h=model.blocks[l](h)
     y=model.norm(h)[:,len(row['ids'])-1:-1]
     need(y.shape[1]==len(targets),'alignment')
     lps=[];ranks=[]
     for j in range(0,len(targets),2):
      logits=model.logits(y[:,j:j+2],chunk=2048).reshape(-1,120832)
      need(bool(torch.isfinite(logits).all()),'finite')
      lp=torch.log_softmax(logits,-1);tt=torch.tensor(targets[j:j+2],device='cuda')
      chosen=lp.gather(1,tt[:,None]);lps.extend(chosen[:,0].cpu().tolist());ranks.extend(((lp>chosen).sum(-1)+1).cpu().tolist())
      need(torch.cuda.max_memory_reserved()<=15300<<20,'memory guard');guard()
     vals.append(dict(label=label,tokens=len(targets),content_mean_logp=sum(lps[:-1])/(len(lps)-1),sum_logp=sum(lps),eos_logp=lps[-1],eos_rank=ranks[-1],first_divergence_logp=lps[row['first_divergence']],relative_window_delta=delta))
    c,w=vals
    rec=dict(case=k,direction=row['direction'],family=row['family'],arm=arm,alpha=alpha,alternatives=vals,content_margin=c['content_mean_logp']-w['content_mean_logp'],sum_margin=c['sum_logp']-w['sum_logp'],first_margin=c['first_divergence_logp']-w['first_divergence_logp'])
    dump(f'{k:02d}-{arm}.result.json',rec);results.append(rec)
 dump('result.json',dict(status='DEVELOPMENT_DIAGNOSTIC_COMPLETE',rows=results,forwards=24,training_steps=0,free_generation_requests=0,promotion_eligible=False,reserved_peak_mib=torch.cuda.max_memory_reserved()>>20))
def controller():
 verify();need(BATCH not in (LD/'history.ndjson').read_text(),'prior attempt')
 dump('controller.json',dict(status='WAITING_RESOURCE',batch=BATCH))
 end=time.monotonic()+21600
 while time.monotonic()<end:
  try:
   s=json.loads(subprocess.check_output([str(LEASE),'status'],text=True,timeout=15))
   ready=s['lease'] is None and s['locks_all_free']==1 and s['gpu_used_mib']==0 and s['gpu_compute_apps']==0 and s['mt_procs']==0 and s['mt_active_units']=='' and s['free_bytes']>=12<<30 and s['load1']<6
  except (ValueError,KeyError,TypeError,subprocess.SubprocessError):ready=False
  if ready:break
  time.sleep(20)
 else:dump('terminal.json',dict(status='RESOURCE_DEFERRED_NO_WORKER'));return 0
 need(BATCH not in (LD/'history.ndjson').read_text(),'prior batch')
 rc=subprocess.call([str(LEASE),'run','--holder',HOLDER,'--project','mt-pruning-platform','--batch',BATCH,'--kind','gpu','--unit',BATCH,'--max-minutes','60','--hold-akg-lock','--',str(PY),'-B',str(pathlib.Path(__file__).resolve()),'worker'])
 ev=[json.loads(x) for x in (LD/'history.ndjson').read_text().splitlines() if BATCH in x]
 a=[x for x in ev if x.get('event')=='acquire' and x.get('batch')==BATCH and x.get('holder')==HOLDER];r=[x for x in ev if x.get('event')=='release' and x.get('batch')==BATCH and x.get('holder')==HOLDER]
 ok=rc==0 and len(a)==len(r)==1 and r[0]['rc']==0 and r[0]['tree_terminated'] is True and (OUT/'result.json').exists()
 dump('terminal.json',dict(status='DEVELOPMENT_DIAGNOSTIC_TERMINAL' if ok else 'HOLD_NO_REPLAY',rc=rc,release=r[-1] if r else None))
 return 0 if ok else 4
if __name__=='__main__':
 os.umask(0o077)
 if sys.argv[1]=='stage':stage()
 elif sys.argv[1]=='worker':worker()
 elif sys.argv[1]=='controller':sys.exit(controller())
 else:raise SystemExit(64)
