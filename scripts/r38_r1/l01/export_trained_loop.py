"""Actual fixed shared full-block packed-model gradient witness, fit-only.
No free generation. Native GGML/KV proof not supplied by this script.
"""
import collections,hashlib,json,math,pathlib as P,subprocess,sys,time
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from trained_state import TrainedLoopState
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def digest(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def canonical(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def mem():return {'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'reserved_mib':torch.cuda.memory_reserved()/2**20}
def run(stage):
 t0=time.monotonic();R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2'
 c=json.loads((stage/'final-research-contract.json').read_text())
 M=P.Path(c['baseline']['models']['student']['host_path'])
 assert sha(M)==c['baseline']['models']['student']['sha256']=='a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'
 assert sha(D/'i61_gguf_model.py')=='a432080fcd56e76435f8d69edf62044aa75e618c39b15a5e42bfd1f83359dd35'
 assert sha(D/'i60_gguf_linear.py')=='f36d237e38492f80fa64632998bc81aa0582f37cfb9e589c0f55fabfb28ba7c6'
 # Compatibility only for known empty mt_units double-quoting defect.
 raw=(R.parent/'v100-shared-lease/lease.json').read_text()
 try:lease=json.loads(raw);lease_parse='STRICT_JSON'
 except json.JSONDecodeError:
  bad='"mt_units":'+chr(34)*4
  assert raw.count(bad)==1
  lease=json.loads(raw.replace(bad,'"mt_units":'+chr(34)*2));lease_parse='KNOWN_EMPTY_MT_UNITS_QUOTING_REPAIRED_IN_MEMORY'
 assert lease['project']=='mt-pruning-platform' and lease['kind']=='gpu' and lease['batch']=='r38-r1-l01-trained-v2' and lease['unit']=='lease-r38-r1-l01-trained-v2'
 assert '/'+lease['unit']+'.service' in P.Path('/proc/self/cgroup').read_text()
 assert set(lease['locks_held'])=={'shared','mt-pipeline','mt-batch','akg-manual-full'}
 for lock in [R.parent/'v100-shared-lease/lease.lock',R/'r23-admissions/pipeline.lock',R/'r23-admissions/batch.lock',P.Path.home()/'audio-kg-full-two-r10/manual-full.lock']:
  assert lock.is_file() and subprocess.run(['flock','-n',str(lock),'true']).returncode==1

 assert torch.cuda.get_device_capability()==(7,0)
 torch.set_num_threads(4);torch.manual_seed(127);torch.cuda.manual_seed_all(127)
 sys.path.insert(0,str(D));sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'))
 import gguf
 from i61_gguf_model import Store,Model
 from i60_gguf_linear import decode
 fit=[r for r in c['rows'] if r['role']=='fit'];assert len(fit)==110
 selected=[max((r for r in fit if r['direction']==d),key=lambda r:(r['tokens'],r['source_id'])) for d in ('my-zh','zh-my')]
 assert [r['tokens'] for r in selected]==[253,249]
 wanted={r['source_id'].removeprefix('ALT:'):r for r in selected}
 data={}
 for path in ('r29-alt-scale-v1/train.tokens.jsonl','r30-distill-v3/data/train.jsonl'):
  for line in (R/path).open():
   row=json.loads(line)
   if row['id'] in wanted:data[row['id']]=row
 assert set(data)==set(wanted)
 for id,r in data.items():
  a=wanted[id];assert hashlib.sha256(canonical(r['input_ids'])).hexdigest()==a['token_record_sha256'] and r['article']==a['group'].removeprefix('ALT_ARTICLE:') and r['direction']==a['direction']
 store=Store(gguf.GGUFReader(M).tensors);model=Model(store,adapt=False).eval()
 assert len(store.used)==766 and store.bytes==11288874752 and not list(model.parameters())
 frozen={n:(x,x._version) for n,x in model.named_buffers()};assert len(frozen)==766
 bridge=TrainedLoopState().cuda();assert sum(x.numel() for x in bridge.parameters())==18433
 opt=torch.optim.AdamW(bridge.parameters(),lr=.001,weight_decay=0)
 receipts=[];identity=[];prepared=[]
 def suffix(h,start,grad):
  for i in range(19,48):h=checkpoint(model.blocks[i],h,use_reentrant=False) if grad else model.blocks[i](h)
  return model.logits(model.norm(h)[:,start-1:-1]).reshape(-1,120832)
 def visit(h,i,grad=False):
  for j in range(15,19):h=checkpoint(model.blocks[j],h,use_reentrant=False) if grad else model.blocks[j](h)
  return h
 with torch.no_grad():
  for a in selected:
   row=data[a['source_id'].removeprefix('ALT:')];ids=row['input_ids'];st=row['response_start']
   x=torch.tensor([ids],device='cuda');h=decode(model.emb[x.reshape(-1)].contiguous(),model.emb_kind).reshape(1,len(ids),2048)
   for i in range(15):h=model.blocks[i](h)
   u=visit(h,0);base=suffix(u,st,False);ref=model.logits(model.hidden(x,grad=False)[:,st-1:-1]).reshape(-1,120832)
   assert torch.equal(base,ref) and torch.isfinite(base).all()
   calls=[]
   def w(y,i):calls.append(i);return visit(y,i)
   off=bridge.forward_from_first(h,u,w,enabled=False);assert calls==[] and off is u
   v=visit(bridge.transition(h,u),1);candidate_delta=float((v.float()-u.float()).norm());assert candidate_delta>0 and math.isfinite(candidate_delta)
   on=bridge.forward_from_first(h,u,w,enabled=True);assert calls==[1] and torch.equal(on,u) and digest(on)==digest(u)
   z=suffix(on,st,False);assert digest(z)==digest(base) and torch.equal(z.argmax(-1),base.argmax(-1))
   identity.append({'group':a['group'],'direction':a['direction'],'tokens':len(ids),'response_tokens':len(ids)-st,'packed_hidden_identity':True,'packed_logits_bit_identity':True,'greedy_argmax_equal':True,'disabled_extra_visits':0,'train_enabled_extra_visits':1,'candidate_delta_norm':candidate_delta,'memory':mem()})
   prepared.append((a,h,u,x[0,st:].clone(),st))
   print('IDENTITY',json.dumps(identity[-1]),file=sys.stderr,flush=True)
   del base,ref,z,v,x,on,off
 for step,(a,h,u,target,st) in enumerate(prepared):
  opt.zero_grad(set_to_none=True);before={n:p.detach().clone() for n,p in bridge.named_parameters()}
  y=bridge.forward_from_first(h,u,lambda x,i:visit(x,i,True),enabled=True);z=suffix(y,st,True)
  loss=F.cross_entropy(z,target);assert torch.isfinite(loss)
  loss.backward()
  grads={n:float(p.grad.float().norm()) for n,p in bridge.named_parameters()}
  assert all(math.isfinite(v) for v in grads.values()) and grads['g']+grads['b']>0
  if step==0:assert grads['A']==grads['B']==0
  else:assert grads['A']>0 and grads['B']>0
  torch.nn.utils.clip_grad_norm_(bridge.parameters(),1.0);opt.step();torch.cuda.synchronize()
  changed={n:bool(not torch.equal(p,before[n])) for n,p in bridge.named_parameters()}
  assert changed['g'] or changed['b']
  if step:assert changed['A'] and changed['B']
  assert all(x._version==ver and x.grad is None for x,ver in frozen.values())
  m=mem();assert m['peak_reserved_mib']<=15000
  receipts.append({'step':step+1,'group':a['group'],'direction':a['direction'],'loss':float(loss.detach()),'grads':grads,'changed':changed,'memory':m})
  print('GRADIENT',json.dumps(receipts[-1]),file=sys.stderr,flush=True)
  del y,z,loss
 import numpy as np
 O=stage/'trained-v2';O.mkdir(mode=0o700)
 params=np.concatenate([p.detach().cpu().numpy().reshape(-1) for p in (bridge.A,bridge.B,bridge.g,bridge.b)]).astype('<f4')
 assert params.shape==(18433,) and np.isfinite(params).all()
 (O/'loop.f32').write_bytes(params.tobytes())
 assert np.array_equal(params,np.fromfile(O/'loop.f32',dtype='<f4'))
 assets={'loop.f32':{'bytes':(O/'loop.f32').stat().st_size,'sha256':sha(O/'loop.f32')}}
 manifest={'schema':'R38-R1-L01-trained-sidecar-v1','base_sha256':sha(M),'assets':assets,'fit_groups':[r['group'] for r in selected],'updates':2,'seed':127,'native_load':'NOT_RUN','training_recipe':'Original two-step packed gradient witness, export only, no new optimization'}
 (O/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
 assert sha(M)==c['baseline']['models']['student']['sha256']
 return {'status':'ACTUAL_PACKED_LOOP_TRAINED_EXPORT','lease_parse':lease_parse,'lease_unit':lease['unit'],'fit_groups':2,'max_fit_sequence':253,'physical_blocks':48,'logical_blocks_enabled':52,'window':[15,19],'topk':8,'params':18433,'identity':identity,'steps':receipts,'frozen_buffer_versions_unchanged':True,'model_sha256':c['baseline']['models']['student']['sha256'],'packed_bytes':store.bytes,'memory':mem(),'wall_seconds':round(time.monotonic()-t0,3),'new_free_generation_requests':0,'native_kv_and_native_logits':'NOT_RUN','model_quality':'NOT_RUN','export_manifest_sha256':sha(O/'manifest.json'),'export_assets':assets,'limits':'Actual two-step trained asset serialized and read back; native model load and quality pending.'}
if __name__=='__main__':print(json.dumps(run(P.Path(sys.argv[1])),ensure_ascii=False,indent=2,sort_keys=True))
