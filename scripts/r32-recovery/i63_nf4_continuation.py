"""I63 matched later-continuation NF4 comparison; derived from exact I62, no optimization."""
import pathlib as P,hashlib,json,sys,importlib.util,time
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';W=D/'i63-continuation-backward-v1';O=D/'i63-nf4-continuation-v1'
FUS=D/'i56-primary-transfer-v1/primary_fusion.gguf'
MODEL='14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,p
 return json.loads(p.read_text())
def load(p,n,h=None):
 if h:assert sha(p)==h,p
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def main():
 import torch,numpy as np
 import torch.nn.functional as F
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 from i61_full_bridge import reference
 plan=rd(W/'plan.json','504cdb1eebc6e25b01e830e6478fea14c3f06e4fd050fbd39a56c2c4c581c9b3')
 prior=rd(W/'continuation-result.json',sys.argv[1])
 assert prior['plan_sha256']==sha(W/'plan.json') and plan['model_sha256']==prior['model_sha256']==MODEL and sha(FUS)==MODEL
 assert all(sha(W/n)==h for n,h in prior['files'].items()) and all(sha(R/n)==h for n,h in plan['files'].items())
 lease=rd(P.Path.home()/'.cache/v100-shared-lease/lease.json');assert lease['project']=='mt-pruning-platform' and lease['batch']==lease['unit']=='r32-i63-nf4-continuation-v1' and lease['kind']=='gpu'
 assert '/r32-i63-nf4-continuation-v1.service' in P.Path('/proc/self/cgroup').read_text()
 assert torch.cuda.get_device_capability()==(7,0);torch.set_num_threads(4);torch.manual_seed(127);torch.cuda.manual_seed_all(127)
 m=load(R/'r29-k64-qlora-feas-v1/nf4-feasibility-v3.py','bridge_base','277a225bbbef723537da9d7be8184b3dc6efefde696f768cc9d447d1f023c7e4')
 merge=load(R/'r30-k64-distill-v2/merge-v3.py','bridge_mapping','61356d44abb87f5507ae960b08563debc9b9aa0442f8c4b35a98673538010c77')
 mask=rd(R/'r31-k64-small-v1/mask-primary-K64-v2.json','0a819154c0306d3208220f05d8334d706cf99797964e014706a37c179207aefc')
 bridge=rd(D/'i58-primary-cohort-v1/bridge-preflight.json','c3105ba4f68b9bcd0fdde88f05a7cfa29b005f34ce8bb41cd5f0b76b9e8dc6ce')
 actual=rd(D/'i59-primary-direct-v1/runtime-preflight.json','aabfcbc7882273bae77c8f7adb96834685457d21b393e293186b5eb3dbe5cd4b')
 pairs=merge.pairs();mapping={q['hf']:q for q in pairs};ts={t.name:t for t in gguf.GGUFReader(FUS).tensors};stat=bridge['targets'];expected={q['hf'] for q in bridge['expert_source_keys']}
 class PrimaryReader(m.Reader):
  def __init__(self):super().__init__();self.mask=mask;self.loaded={}
  def get(self,key):
   if '.experts.' in key:assert key in expected
   if key not in mapping:return super().get(key)
   q=mapping[key];t=ts[q['gg']];a=np.array(t.data,copy=True)
   assert t.tensor_type==gguf.GGMLQuantizationType.F16 and a.dtype==np.float16
   h=hashlib.sha256(a.tobytes()).hexdigest();assert h==stat[q['gg']] and np.isfinite(a).all()
   self.used.add(key);self.loaded[key]=h;return torch.from_numpy(a)
 old=m.QLinear
 class HybridLinear(old):
  def __init__(self,w,adapt=False,quant=True):super().__init__(w,adapt,False if adapt else quant)
 m.QLinear=HybridLinear
 O.mkdir(mode=0o700);r=PrimaryReader()
 try:
  model=m.Model(r).eval();iv=m.inventory(model)
  assert len(r.used)==9649 and len(r.loaded)==336 and {k for k in r.used if '.experts.' in k}==expected and iv==actual['inventory']
  mods=dict(model.named_modules())
  for q in pairs:
   w=mods[q['key']];assert not w.quant and w.weight.dtype==torch.float16 and torch.count_nonzero(w.B).item()==0
   assert hashlib.sha256(w.weight.detach().cpu().contiguous().numpy().tobytes()).hexdigest()==actual['target_hashes'][q['gg']]
  for q in bridge['route']:
   l=int(q['hf'].split('.')[2]);moe=model.blocks[l].mlp;p=moe.router if q['hf'].endswith('router.gate.weight') else moe.bias
   assert hashlib.sha256(p.detach().cpu().contiguous().numpy().tobytes()).hexdigest()==actual['route_hashes'][q['gg']]
  params={k:v for k,v in model.named_parameters() if v.requires_grad}
  assert set(params)==set(actual['initial_hashes']) and all(hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()==actual['initial_hashes'][k] for k,v in params.items())
  def kl(a,b):
   a=a.double().log_softmax(-1);b=b.double().log_softmax(-1);return float((a.exp()*(a-b)).sum())
  rows=[];files={};torch.cuda.reset_peak_memory_stats()
  with torch.no_grad():
   for i,q in enumerate(plan['rows']):
    t=torch.tensor([q['prompt']],device='cuda');start=time.monotonic()
    # Exact original I59 explicit block arithmetic; no checkpoint wrapper needed for inference.
    x=F.embedding(t,model.emb)
    for layer in model.blocks:x=layer(x)
    z=F.linear(model.norm(x[:,-1:]),model.head).float()[0,0].cpu()
    assert z.shape==(120832,) and torch.isfinite(z).all()
    ref=torch.from_numpy(reference(W/'native'/f'{i}-0.bin',len(q['prompt'])))
    gg=torch.from_numpy(np.load(W/f'{i}-logits.npy',allow_pickle=False))
    p=O/f'{i}-logits.npy'
    with p.open('xb') as f:np.save(f,z.numpy(),allow_pickle=False)
    files[p.name]=sha(p)
    row=dict(id=q['id'],direction=q['direction'],role=q['role'],tokens=len(q['prompt']),native_top1=int(ref.argmax()),deployed_first=q['first_token'],nf4_top1=int(z.argmax()),gguf_top1=int(gg.argmax()),native_witness=int(ref.argmax())==q['first_token'],nf4_witness=int(z.argmax())==q['first_token'],gguf_witness=int(gg.argmax())==q['first_token'],native_nf4_kl=kl(ref,z),native_gguf_kl=kl(ref,gg),nf4_top32_overlap=len(set(ref.topk(32).indices.tolist())&set(z.topk(32).indices.tolist())),gguf_top32_overlap=len(set(ref.topk(32).indices.tolist())&set(gg.topk(32).indices.tolist())),seconds=time.monotonic()-start)
    rows.append(row);print('ROW',json.dumps(row),flush=True)
  result=dict(status='ACTUAL_I63_MATCHED_LATER_PREFIX_NF4_GGUF_COMPARISON',source_result_sha256=sha(W/'continuation-result.json'),model_sha256=MODEL,rows=rows,files=files,inventory=iv,peak=m.mem(),limits='Four exposed midpoint prefixes only; identical source IDs, native reference and seed with exact I59 NF4 runtime identity, no optimizer. Stored and NF4 arithmetic also differs in F32 norm and embedding/head representation. Native partial offload witness can disagree with original full-GPU next token; keep disagreements visible, do not treat as fidelity evidence to deployed model. No semantic quality or isolated NF4 causality claim.')
  p=O/'result.json'
  with p.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
  print('RESULT',sha(p),flush=True)
 finally:r.close()
if __name__=='__main__':main()
