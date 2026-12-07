"""L11 real frozen GGUF bridge feasibility; transient updates only, no L12 candidate.
Use prior exact I60/I61 PyTorch packed weight implementation. Native bridge is L13.
"""
import collections as C,hashlib,json,math,os,pathlib as P,sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';O=R/'r33-evidence-v1/l11-train-plan-v1'
M=D/'anchor-fusion-v1/k64-q4mp.gguf';OUT=R/'r33-evidence-v1/l11-gradient-preflight-v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def pin(p,h):assert sha(p)==h,(str(p),h)
def digest(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def dump(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False)
 return sha(p)
class Bridge(nn.Module):
 def __init__(self):
  super().__init__()
  self.A=nn.Parameter(torch.empty(4,2048,device='cuda',dtype=torch.float32))
  nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
  self.B=nn.Parameter(torch.zeros(2048,4,device='cuda',dtype=torch.float32))
  self.g=nn.Parameter(torch.zeros(2048,device='cuda',dtype=torch.float32))
  self.b=nn.Parameter(torch.zeros((),device='cuda',dtype=torch.float32))
 def delta(self,h,base):
  f=h.float();f=f*torch.rsqrt(f.square().mean(-1,keepdim=True)+1e-5)
  z=F.linear(F.linear(f,self.A),self.B)
  lim=.1*torch.linalg.vector_norm(base.float(),dim=-1,keepdim=True)
  z=z*torch.minimum(torch.ones_like(lim),lim/torch.linalg.vector_norm(z,dim=-1,keepdim=True).clamp_min(1e-12))
  return z
 def gate(self,h):
  f=h.float();f=f*torch.rsqrt(f.square().mean(-1,keepdim=True)+1e-5)
  return .5*torch.sigmoid(f@self.g+self.b).unsqueeze(-1)
 def apply_bridge(self,h0,h1,blocks,arm,grad):
  gate=self.gate(h1)
  if arm=='single':return (h1.float()+gate*self.delta(h1,h1)).to(h1.dtype)
  assert arm=='loop'
  x=(h0.float()+self.delta(h1,h0)).to(h0.dtype)
  for i in range(15,19):x=checkpoint(blocks[i],x,use_reentrant=False) if grad else blocks[i](x)
  return (h1.float()+gate*(x.float()-h1.float())).to(h1.dtype)
def partition(z):
 v,ix=z.float().topk(32,dim=-1);p=(v-z.float().logsumexp(-1,keepdim=True)).exp()
 p=torch.cat([p,(1-p.sum(-1,keepdim=True)).clamp_min(1e-7)],-1);return ix,p/p.sum(-1,keepdim=True)
def objective(z,t,ix,p):
 q=(z.float().gather(-1,ix)-z.float().logsumexp(-1,keepdim=True)).exp()
 q=torch.cat([q,(1-q.sum(-1,keepdim=True)).clamp_min(1e-7)],-1);q=q/q.sum(-1,keepdim=True)
 kl=(p*(p.clamp_min(1e-30).log()-q.clamp_min(1e-30).log())).sum(-1).mean()
 ce=F.cross_entropy(z,t);return ce+.25*kl,ce,kl
def mem():return dict(allocated_mib=torch.cuda.memory_allocated()/2**20,reserved_mib=torch.cuda.memory_reserved()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
def main():
 pin(O/'plan.json','d4cab018962dbc3990f0d68678fbd06bfb2bf1799ce85511e95f72259beb5b8b')
 p=json.loads((O/'plan.json').read_text());q=json.loads((O/'panel-audit.json').read_text())
 assert q['status']=='FROZEN_PROSPECTIVE_DEV02_SOURCE_AUDIT_PASS' and q['plan_sha256']==sha(O/'plan.json') and q['exact_overlap']==0
 assert p['rank']==4 and p['params']==18433 and p['steps']==8 and p['lr']==.001
 pin(M,p['model_sha256']);pin(D/'i61_gguf_model.py','a432080fcd56e76435f8d69edf62044aa75e618c39b15a5e42bfd1f83359dd35');pin(D/'i60_gguf_linear.py','f36d237e38492f80fa64632998bc81aa0582f37cfb9e589c0f55fabfb28ba7c6')
 lease=json.loads((P.Path.home()/'.cache/v100-shared-lease/lease.json').read_text())
 assert lease['project']=='mt-pruning-platform' and lease['kind']=='gpu' and lease['batch']==lease['unit']=='r33-l11-gradient-preflight' and '/'+lease['unit']+'.service' in P.Path('/proc/self/cgroup').read_text()
 assert torch.cuda.get_device_capability()==(7,0)
 torch.set_num_threads(4);torch.manual_seed(127);torch.cuda.manual_seed_all(127)
 sys.path.insert(0,str(D));sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'))
 import gguf
 from i61_gguf_model import Store,Model
 from i60_gguf_linear import decode
 OUT.mkdir(mode=0o700)
 store=Store(gguf.GGUFReader(M).tensors);model=Model(store,adapt=False).eval()
 assert len(store.used)==766 and store.bytes==11288874752 and not list(model.parameters())
 frozen={n:(x,x._version) for n,x in model.named_buffers()};assert len(frozen)==766
 fh={n:digest(x) for n,(x,_) in frozen.items()};print('FROZEN',len(fh),mem(),flush=True)
 bridge=Bridge();assert sum(x.numel() for x in bridge.parameters())==18433
 initial={n:x.detach().cpu().clone() for n,x in bridge.named_parameters()};ih={n:digest(x) for n,x in initial.items()}
 # Exactly one existing fit row per direction; no selection or prospective outputs.
 rows=[next(x for x in p['rows'] if x['direction']==d and x['la2_role']=='fit') for d in ('zh-my','my-zh')]
 prepared=[]
 def suffix(h,start,grad):
  for l in range(19,48):h=checkpoint(model.blocks[l],h,use_reentrant=False) if grad else model.blocks[l](h)
  return model.logits(model.norm(h)[:,start-1:-1]).reshape(-1,120832)
 with torch.no_grad():
  for row in rows:
   ids=row['input_ids'];st=row['response_start'];assert row['la2_role']=='fit' and 0<st<len(ids)<=160
   t=torch.tensor([ids],device='cuda');x=decode(model.emb[t.reshape(-1)].contiguous(),model.emb_kind).reshape(1,len(ids),2048)
   for l in range(15):x=model.blocks[l](x)
   h0=x;h1=h0
   for l in range(15,19):h1=model.blocks[l](h1)
   z=suffix(h1,st,False);target=t[0,st:];ix,pr=partition(z)
   assert z.shape[0]==len(target) and torch.isfinite(z).all() and torch.isfinite(pr).all()
   for arm in ('single','loop'):
    y=bridge.apply_bridge(h0,h1,model.blocks,arm,False)
    assert torch.equal(y,h1),('zero init hidden mismatch',arm,row['id'])
    zz=suffix(y,st,False);assert torch.equal(z,zz),('zero init logit mismatch',arm,row['id']);del zz,y
   # Actual existing Model.hidden/logits baseline confirms explicit depth-one split.
   ref=model.logits(model.hidden(t,grad=False)[:,st-1:-1]).reshape(-1,120832)
   assert torch.equal(z,ref);del ref
   prepared.append((row,h0,h1,target,ix,pr,float(F.cross_entropy(z,target))))
   print('IDENTITY',row['id'],row['direction'],len(ids),mem(),flush=True);del z,t
 receipts={}
 for arm in ('single','loop'):
  with torch.no_grad():
   for n,x in bridge.named_parameters():x.copy_(initial[n].to('cuda'));x.grad=None
  assert ih=={n:digest(x) for n,x in bridge.named_parameters()}
  opt=torch.optim.AdamW(bridge.parameters(),lr=.001,weight_decay=0)
  torch.cuda.reset_peak_memory_stats();steps=[]
  for step,(row,h0,h1,t,ix,pr,basece) in enumerate(prepared):
   opt.zero_grad(set_to_none=True)
   y=bridge.apply_bridge(h0,h1,model.blocks,arm,True);z=suffix(y,row['response_start'],True)
   loss,ce,kl=objective(z,t,ix,pr);assert torch.isfinite(loss)
   loss.backward()
   grads={n:float(x.grad.float().norm()) for n,x in bridge.named_parameters() if x.grad is not None}
   assert set(grads)==set(initial) and all(math.isfinite(v) for v in grads.values())
   assert grads['B']>0,('zero bridge gradient',arm,step,grads)
   if step==1:assert grads['A']>0 and grads['g']+grads['b']>0,('dead gate/bridge',arm,grads)
   norm=float(torch.nn.utils.clip_grad_norm_(bridge.parameters(),1.));assert math.isfinite(norm) and norm>0
   opt.step();torch.cuda.synchronize()
   assert all(x._version==v and x.grad is None for x,v in frozen.values())
   m=mem();assert m['peak_reserved_mib']<=15000,('VRAM reserve limit',m)
   a=dict(step=step+1,id=row['id'],direction=row['direction'],loss=float(loss.detach()),ce=float(ce.detach()),base_ce=basece,kl=float(kl.detach()),grads=grads,grad_norm=norm,memory=m)
   steps.append(a);print('TRANSIENT',arm,json.dumps(a),flush=True);del y,z,loss,ce,kl
  # Exact transient sidecar serialization check only; discard optimizer and do not admit as trained candidate.
  ad={n:x.detach().cpu().numpy().astype('<f4',copy=True) for n,x in bridge.named_parameters()}
  assert any(not np.array_equal(v,initial[n].numpy()) for n,v in ad.items())
  arr=b''.join(ad[n].tobytes(order='C') for n in ('A','B','g','b'))
  assert len(arr)==18433*4
  path=OUT/(arm+'-transient.f32');path.write_bytes(arr);assert path.read_bytes()==arr
  receipts[arm]=dict(steps=steps,params=18433,transient_sha256=sha(path),transient_bytes=len(arr),identity_pass=True,gate_gradient_after_first_update=True)
  del opt
 assert fh=={n:digest(x) for n,(x,_) in frozen.items()} and sha(M)==p['model_sha256']
 result=dict(status='ACTUAL_L11_FROZEN_QUANTIZED_MODEL_GRADIENT_PREFLIGHT_PASS',plan_sha256=sha(O/'plan.json'),panel_audit_sha256=sha(O/'panel-audit.json'),model_sha256=p['model_sha256'],frozen_buffers=766,frozen_hashes=fh,packed_bytes=store.bytes,initial_hashes=ih,rows=[r['id'] for r in rows],arms=receipts,admitted_for_native=False,limits='Two fit-only transient optimizer steps each arm, actual packed model with dequantized PyTorch arithmetic; not native GGML numerical bridge, final L12 training, held quality, or exported production sidecar. No selection or prospective model inference. Restart from initial zero bridge for L12.')
 print('RESULT',dump(OUT/'result.json',result),flush=True)
if __name__=='__main__':main()
