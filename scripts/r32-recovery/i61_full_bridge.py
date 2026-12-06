"""I61 exact GGUF weight model, zero-update full forward on fixed I58 prompts."""
import pathlib as P,json,hashlib,sys,struct,collections
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';W=D/'i58-primary-cohort-v1';O=D/'i61-full-gguf-bridge-v1'
MODEL='14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e'
F=D/'i56-primary-transfer-v1/primary_fusion.gguf'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,p
 return json.loads(p.read_text())
def save(p,x):
 with p.open('x') as f:json.dump(x,f,sort_keys=True,allow_nan=False)
def prepare():
 a=rd(W/'baseline-result.json','78cfaf53367ea09a5fb27a1e4b93a211df33b7c28fa923d53712e0ee3efc4f9e')
 b=rd(W/'panel.json','93404afad0ea9cf1949691fa1b32b9e1b8077d5a2309c24875d929bb165e1c2b')
 by={r['id']:r for r in b['rows']};j=R/'r32-i58-primary-baseline-v1/primary_fusion/runs.jsonl';assert sha(j)==a['metrics']['primary_fusion']['journal_sha256']
 old={r['id']:r for r in map(json.loads,j.read_text().splitlines()) if not r['repeat']};assert set(old)==set(by)
 rows=[];files={}
 # Deterministic first source in each preexisting role/direction, before any logits.
 for d in ('zh-my','my-zh'):
  for role in ('held','retention'):
   x=next(r for r in a['rows'] if r['direction']==d and r['role']==role);i=x['id'];v=old[i];assert v['model_sha256']==MODEL
   prompt=by[i]['prompt_ids'];token=v['raw_tokens'][0]
   f=j.parent/v['request_directory']
   for n,k in [('request.json','request_sha256'),('response.json','response_sha256'),('server.log','server_log_sha256')]:
    p=f/n;h=sha(p);assert h==v[k]==a['files'][str(p.relative_to(R))];files[str(p.relative_to(R))]=h
   assert rd(f/'request.json')['prompt']==prompt and rd(f/'response.json')['tokens']==v['raw_tokens']
   rows.append(dict(id=i,direction=d,role=role,prompt=prompt,first_token=token))
 O.mkdir(mode=0o700);p=O/'inputs.txt'
 with p.open('x') as f:
  f.write(str(len(rows))+'\n')
  for r in rows:f.write(f"{len(r['prompt'])} 1\n"+' '.join(map(str,r['prompt']+[r['first_token']]))+'\n')
 save(O/'plan.json',dict(rows=rows,files=files,inputs_sha256=sha(p),model_sha256=MODEL,limits='Four already exposed I58 diagnostic prompts, fixed roles, no held labels/optimizer. Existing 24-layer offload capture reference requires witness to full GPU output. Zero update; not quality qualification.'))
 print('PLAN',sha(O/'plan.json'),[(r['id'],len(r['prompt'])) for r in rows],flush=True)
def reference(p,n):
 import numpy as np
 b=p.read_bytes();assert struct.unpack_from('<6i',b)==(0x52333231,120832,n,n+1,64,0)
 off=24;pos=0;v=None
 while True:
  a,=struct.unpack_from('<i',b,off);off+=4
  if a==-1:break
  k,nt=struct.unpack_from('<2i',b,off);off+=8;assert a==pos and nt==0;pos+=k
  z=np.frombuffer(b,dtype='<f4',count=120832,offset=off).copy();off+=120832*4
  if pos==n:v=z
 assert pos==n+1 and off==len(b) and v is not None and np.isfinite(v).all()
 return v
def run():
 import numpy as np,torch,time
 from i61_gguf_model import Store,Model
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 plan=rd(O/'plan.json');assert plan['model_sha256']==MODEL and sha(O/'inputs.txt')==plan['inputs_sha256'] and sha(F)==MODEL
 assert all(sha(R/n)==h for n,h in plan['files'].items())
 lease=rd(P.Path.home()/'.cache/v100-shared-lease/lease.json');assert lease['project']=='mt-pruning-platform' and lease['batch']==lease['unit']=='r32-i61-gguf-forward-v1' and lease['kind']=='gpu'
 assert torch.cuda.get_device_capability()==(7,0);torch.set_num_threads(2)
 refs=[];pins={}
 for i,r in enumerate(plan['rows']):
  p=O/'native'/f'{i}-0.bin';v=reference(p,len(r['prompt']));pins[str(p.relative_to(O))]=sha(p)
  refs.append(v)
 st=Store(gguf.GGUFReader(F).tensors);model=Model(st).eval()
 assert st.bytes==11288874752 and sum(b.numel()*b.element_size() for b in model.buffers())==st.bytes
 assert not list(model.parameters())
 torch.cuda.reset_peak_memory_stats();rows=[]
 def kl(a,b):
  a=a.double().log_softmax(-1);b=b.double().log_softmax(-1);return float((a.exp()*(a-b)).sum())
 with torch.no_grad():
  for i,r in enumerate(plan['rows']):
   t=torch.tensor([r['prompt']],device='cuda');start=time.monotonic()
   z=model(t)[0,0].cpu();assert z.shape==(120832,) and torch.isfinite(z).all()
   ref=torch.from_numpy(refs[i]);p=O/f'{i}-logits.npy'
   with p.open('xb') as f:np.save(f,z.numpy(),allow_pickle=False)
   pins[str(p.relative_to(O))]=sha(p)
   row=dict(id=r['id'],direction=r['direction'],role=r['role'],tokens=len(r['prompt']),deployed_first=r['first_token'],native_top1=int(ref.argmax()),bridge_top1=int(z.argmax()),native_witness=int(ref.argmax())==r['first_token'],bridge_witness=int(z.argmax())==r['first_token'],native_bridge_kl=kl(ref,z),logit_centered_rel=float(((ref-ref.mean())-(z-z.mean())).norm()/(ref-ref.mean()).norm()),top32_overlap=len(set(ref.topk(32).indices.tolist())&set(z.topk(32).indices.tolist())),seconds=time.monotonic()-start)
   rows.append(row);print('ROW',json.dumps(row),flush=True)
 assert sha(F)==MODEL
 result=dict(status='ACTUAL_I61_WEIGHT_CONSISTENT_ZERO_UPDATE_FORWARD',plan_sha256=sha(O/'plan.json'),model_sha256=MODEL,stored_tensor_count=len(st.used),stored_bytes=st.bytes,rows=rows,files=pins,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,limits='All stored GGUF payloads loaded; explicit FP16 research arithmetic differs from ggml (activation quantization, residual precision, attention, reduction order). Native capture uses 24 GPU layers; compare exact full-GPU first-token witness. Four exposed prompts, no training or full translation equivalence claim. NF4 matched full model comparison remains separate.')
 save(O/'result.json',result);print('RESULT',sha(O/'result.json'),json.dumps({k:v for k,v in result.items() if k!='files'}),flush=True)
if __name__=='__main__':{'prepare':prepare,'run':run}[sys.argv[1]]()
