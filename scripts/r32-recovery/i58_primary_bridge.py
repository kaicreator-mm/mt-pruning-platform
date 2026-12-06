"""I58 CPU preflight for direct Primary-mask training bridge (no optimizer/GPU)."""
import pathlib as P,json,hashlib,contextlib,importlib.util,sys
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';O=D/'i58-primary-cohort-v1'
S=R/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06'
F=D/'i56-primary-transfer-v1/primary_fusion.gguf'
MASK=R/'r31-k64-small-v1/mask-primary-K64-v2.json'
MSHA='0a819154c0306d3208220f05d8334d706cf99797964e014706a37c179207aefc'
MODEL='14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,p
 return json.loads(p.read_text())
def digest(a):return hashlib.sha256(memoryview(a).cast('B')).hexdigest()
def expert_keys(mask):
 assert set(mask)=={str(i) for i in range(1,48)}
 for l,ids in sorted(mask.items(),key=lambda x:int(x[0])):
  assert len(ids)==64 and ids==sorted(set(ids)) and all(isinstance(i,int) and 0<=i<128 for i in ids)
  for i in ids:
   for op,shape in [('gate',(768,2048)),('up',(768,2048)),('down',(2048,768))]:
    yield f'model.layers.{l}.mlp.experts.{i}.{op}_proj.weight',shape
def main():
 import numpy as np,torch
 from safetensors import safe_open
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 torch.set_num_threads(2)
 assert not torch.cuda.is_available()
 assert sha(F)==MODEL
 mask=rd(MASK,MSHA)
 config=rd(S/'config.json','1212e1c3d7e015085d58b14060130e966e94f143218ffcaedf660d8769b51aae')
 idx=rd(S/'model.safetensors.index.json','b3313713c3788dc4d52f515ea8de5e63e5b05d3001883c152e4e3a18fe3b70c4')['weight_map']
 assert (config['num_hidden_layers'],config['num_experts_per_tok'],config['hidden_size'],config['moe_intermediate_size'])==(48,8,2048,768)
 pre=rd(D/'i56-primary-transfer-v1/preflight.json','6e1436fcf5c52f26a041e30a11ecff06a2a80cf05c4984c828fbf5ed04415792')
 assert pre['masks']['primary'][1]==MSHA and pre['common_slot_payloads_verified']==12280
 base=rd(D/'anchor-fusion-v1/receipt.json','9d5338193b9a24472dba17225dfba162d90a0a1d35f6f1560f45e2a87f462e97')
 targets={x['name']:x['sha256'] for x in base['stats']};assert len(targets)==336
 t={x.name:x for x in gguf.GGUFReader(F).tensors};assert len(t)==766
 for k,h in targets.items():assert t[k].tensor_type==gguf.GGMLQuantizationType.F16 and digest(t[k].data)==h
 route=[];expert=[]
 with contextlib.ExitStack() as stack:
  handles={}
  def source(k):
   n=idx[k]
   if n not in handles:handles[n]=stack.enter_context(safe_open(str(S/n),framework='pt',device='cpu'))
   return handles[n]
  for l,ids in mask.items():
   for suffix,gg in [('router.gate.weight','ffn_gate_inp.weight'),('expert_bias','exp_probs_b')]:
    k=f'model.layers.{l}.mlp.{suffix}';n=f'blk.{l}.{gg}'
    a=source(k).get_tensor(k)[ids].float().contiguous().numpy()
    b=t[n].data
    assert t[n].tensor_type==gguf.GGMLQuantizationType.F32 and a.shape==b.shape and np.array_equal(a,b),(n,a.shape,b.shape,float(np.max(np.abs(a-b))) if a.shape==b.shape else None)
    assert digest(b)==pre['hashes']['primary_q4'][n]
    route.append(dict(hf=k,gg=n,sha256=digest(b),shape=list(a.shape)))
  for k,shape in expert_keys(mask):
   actual=tuple(source(k).get_slice(k).get_shape())
   assert actual==shape,(k,actual,shape)
   expert.append(dict(hf=k,shape=list(shape),shard=idx[k]))
 assert len(route)==94 and len(expert)==9024
 result=dict(status='PASS_PRIMARY_MASK_ROUTE_AND_TARGET_CPU_BRIDGE_PREFLIGHT',model_sha256=MODEL,mask_sha256=MSHA,route=route,expert_source_keys=expert,targets=targets,limits='Exact 94 selected HF router/bias tensors vs deployed GGUF and all 336 F16 nonrouting target hashes; 9024 original expert source keys/shapes verified, not full original expert numerical equality. NF4 quantization of HF expert weights is NOT equivalent to deployed Q4_K, explicit research forward remains unqualified; actual GPU forward/backward and deployed export required. No training.')
 p=O/'bridge-preflight.json'
 with p.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
 print('BRIDGE',sha(p),len(route),len(expert),len(targets),flush=True)
if __name__=='__main__':main()
