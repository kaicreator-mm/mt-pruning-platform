"""Actual Engram L15 packed-model gradient witness, fit-only.
No free generation. Native GGML/KV proof not supplied by this script.
"""
import collections,hashlib,json,math,pathlib as P,subprocess,sys,time
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from memory import EngramLite
from support_lookup import Support,decimal_alias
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
 assert lease['project']=='mt-pruning-platform' and lease['kind']=='gpu' and lease['batch']=='r38-r1-n02-trained-v2-final' and lease['unit']=='lease-r38-r1-n02-trained-v2-final'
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
 wanted={r['source_id'].removeprefix('ALT:'):r for r in fit}
 data={}
 for path in ('r29-alt-scale-v1/train.tokens.jsonl','r30-distill-v3/data/train.jsonl'):
  for line in (R/path).open():
   row=json.loads(line)
   if row['id'] in wanted:data[row['id']]=row
 assert len(data)==110 and set(data)==set(wanted)
 for id,r in data.items():
  a=wanted[id];assert hashlib.sha256(canonical(r['input_ids'])).hexdigest()==a['token_record_sha256'] and r['article']==a['group'].removeprefix('ALT_ARTICLE:') and r['direction']==a['direction']
 import transformers
 pin=c['baseline']['models']['tokenizer'];td=P.Path(pin['host_path'])
 assert sha(td/'tokenizer.json')==pin['tokenizer_json_sha256'] and sha(td/'tokenizer_config.json')==pin['tokenizer_config_sha256']
 tok=transformers.AutoTokenizer.from_pretrained(str(td),local_files_only=True,trust_remote_code=False)
 aliases={}
 for i in {i for r in data.values() for i in r['input_ids']}:
  x=decimal_alias(tok.decode([i],skip_special_tokens=False,clean_up_tokenization_spaces=False))
  if x is not None:aliases[i]=x
 support=Support([(wanted[id]['group'],r['input_ids']) for id,r in data.items()],aliases)
 assert support.stats()['2']['keys']==2636 and support.stats()['3']['keys']==5197
 store=Store(gguf.GGUFReader(M).tensors);model=Model(store,adapt=False).eval()
 assert len(store.used)==766 and store.bytes==11288874752 and not list(model.parameters())
 frozen={n:(x,x._version) for n,x in model.named_buffers()};assert len(frozen)==766
 bridge=EngramLite().cuda();opt=torch.optim.AdamW(bridge.parameters(),lr=.001,weight_decay=0)
 receipts=[];identity=[];prepared=[]
 def suffix(h,start,grad):
  for i in range(15,48):h=checkpoint(model.blocks[i],h,use_reentrant=False) if grad else model.blocks[i](h)
  return model.logits(model.norm(h)[:,start-1:-1]).reshape(-1,120832)
 with torch.no_grad():
  for a in selected:
   row=data[a['source_id'].removeprefix('ALT:')];ids=row['input_ids'];st=row['response_start']
   x=torch.tensor([ids],device='cuda');h=decode(model.emb[x.reshape(-1)].contiguous(),model.emb_kind).reshape(1,len(ids),2048)
   for i in range(15):h=model.blocks[i](h)
   plan=support.sequence(ids,a['group'])
   ix=torch.tensor([[r[0] for r in plan]],device='cuda');mask=torch.tensor([[r[1] for r in plan]],device='cuda',dtype=torch.bool)
   calls=[]
   def lookup():calls.append(1);return ix,mask
   def forbidden():raise AssertionError("disabled lookup")
   off=bridge(h,forbidden,enabled=False);assert off is h
   residual=bridge.candidate(h,lookup);assert residual.norm()>0
   calls.clear();on=bridge(h,lookup,enabled=True);assert calls==[1] and torch.equal(on,h)
   base=suffix(h,st,False);z=suffix(on,st,False);assert torch.equal(base,z)
   identity.append({'group':a['group'],'direction':a['direction'],'tokens':len(ids),'response_tokens':len(ids)-st,'supported_positions':int(mask.any(-1).sum()),'supported_response_prediction_positions':int(mask[:,st-1:-1].any(-1).sum()),'candidate_residual_norm':float(residual.norm()),'off_no_lookup':True,'enabled_lookup':True,'initial_logits_bit_identity':True})
   prepared.append((a,h,ix,mask,x[0,st:].clone(),st))
   print('IDENTITY',json.dumps(identity[-1]),file=sys.stderr,flush=True)
   del x,base,z,on,residual
 for step,(a,h,ix,mask,target,st) in enumerate(prepared):
  opt.zero_grad(set_to_none=True);before={n:p.detach().clone() for n,p in bridge.named_parameters()}
  y=bridge(h,lambda:(ix,mask),enabled=True);z=suffix(y,st,True)
  loss=F.cross_entropy(z,target);assert torch.isfinite(loss);loss.backward()
  grads={n:float(p.grad.float().norm()) for n,p in bridge.named_parameters()}
  assert all(math.isfinite(v) for v in grads.values()) and grads['g']+grads['b']>0
  if step==0:assert grads['table.weight']==0
  else:assert grads['table.weight']>0 and grads['value.weight']>0
  torch.nn.utils.clip_grad_norm_(bridge.parameters(),1.0);opt.step();torch.cuda.synchronize()
  changed={n:bool(not torch.equal(p,before[n])) for n,p in bridge.named_parameters()}
  assert changed['g'] or changed['b']
  if step:assert changed['table.weight'] and changed['value.weight']
  assert all(x._version==ver and x.grad is None for x,ver in frozen.values())
  m=mem();assert m['peak_reserved_mib']<=15000
  receipts.append({'step':step+1,'group':a['group'],'direction':a['direction'],'loss':float(loss.detach()),'grads':grads,'changed':changed,'memory':m})
  print('GRADIENT',json.dumps(receipts[-1]),file=sys.stderr,flush=True)
  del y,z,loss
 with torch.no_grad():
  assert torch.equal(bridge(h,lambda:(ix,torch.zeros_like(mask)),enabled=True),h)
 import numpy as np
 from support_lookup import signature
 O=stage/'trained-v2-final';O.mkdir(mode=0o700)
 supported=[]
 for n in (2,3):
  for k,groups in sorted(support.groups[n].items()):
   if len(groups)>=2 and support.buckets[n][signature(n,k)]=={k}:supported.append((n,k))
 assert len(supported)==2763
 table=bridge.table.weight.detach().cpu().numpy().astype('<f2')
 params=np.concatenate([p.detach().cpu().numpy().reshape(-1) for p in (bridge.key.weight,bridge.value.weight,bridge.query.weight,bridge.g,bridge.b)]).astype('<f4')
 assert table.shape==(81920,32) and params.shape==(542721,) and np.isfinite(table).all() and np.isfinite(params).all()
 lines=[str(len(aliases))]+[f'{i} {a.encode().hex()}' for i,a in sorted(aliases.items())]+[str(len(supported))]+[' '.join(map(str,[n,*[v.encode().hex() for v in k]])) for n,k in supported]
 (O/'table.f16').write_bytes(table.tobytes());(O/'projection.f32').write_bytes(params.tobytes());(O/'support.txt').write_text('\n'.join(lines)+'\n')
 # Exact serialization readback, not native model load.
 assert np.array_equal(table,np.fromfile(O/'table.f16',dtype='<f2').reshape(table.shape))
 assert np.array_equal(params,np.fromfile(O/'projection.f32',dtype='<f4'))
 assets={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(O.iterdir())}
 manifest={'schema':'R38-R1-N02-trained-sidecar-v1','base_sha256':sha(M),'assets':assets,'fit_groups':[r['group'] for r in selected],'updates':2,'seed':127,'native_load':'NOT_RUN','training_recipe':'Original two-step packed gradient witness, export only, no new optimization'}
 (O/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
 assert sha(M)==c['baseline']['models']['student']['sha256']
 return {'status':'ACTUAL_PACKED_ENGRAM_TRAINED_EXPORT','lease_parse':lease_parse,'fit_groups':110,'technical_training_groups':2,'max_fit_sequence':253,'layer':15,'params':sum(p.numel() for p in bridge.parameters()),'asset_bytes':bridge.asset_bytes(),'support':support.stats(),'identity':identity,'steps':receipts,'no_memory_control_after_update':True,'frozen_buffer_versions_unchanged':True,'model_sha256':c['baseline']['models']['student']['sha256'],'memory':mem(),'wall_seconds':round(time.monotonic()-t0,3),'new_free_generation_requests':0,'evaluation_rows_consumed':0,'native_runtime':'NOT_RUN','model_quality':'NOT_RUN','export_manifest_sha256':sha(O/'manifest.json'),'export_assets':assets,'limits':'Actual two-step trained asset serialized and read back; no native loading or quality proof.'}
if __name__=='__main__':print(json.dumps(run(P.Path(sys.argv[1])),ensure_ascii=False,indent=2,sort_keys=True))
