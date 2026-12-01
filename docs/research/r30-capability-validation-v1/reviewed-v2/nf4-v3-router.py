"""K64 NF4/LoRA base + rank-8 router LoRA (derived from nf4-feasibility-v3.py by make-router-base.py).
Original HF checkpoint + exact robust64 mask; router weights frozen, Ar/Br adapters trainable.
Independent explicit HYV3 training forward (no cache, no generation/export claim).
No corpus or evaluation data: deterministic synthetic token IDs only.
"""
import contextlib, hashlib, json, math, os, pathlib, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import bitsandbytes as bnb
from safetensors import safe_open
P=pathlib.Path
R=P("/home/cc/.cache/mt-pruning")
S=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06"
M=R/"r28-mask-design/out/mask-robust64.json"
T=R/"r29-k64-qlora-feas-v1"
H=2048; D=128; HEADS=32; KV=4; K=64; RANK=8; ROUTER_SCALE=1.0
def need(ok,msg):
 if not ok:raise RuntimeError(msg)
def digest(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":")).encode()
def read(p,h):
 b=p.read_bytes();need(digest(b)==h,str(p));return json.loads(b)
def save(path,x):
 with path.open("x") as f:json.dump(x,f,sort_keys=True,indent=2,allow_nan=False);f.write("\n")
def mem():
 return dict(allocated_mib=torch.cuda.memory_allocated()/2**20,reserved_mib=torch.cuda.memory_reserved()/2**20,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
class Reader:
 def __init__(self):
  self.c=read(S/"config.json","1212e1c3d7e015085d58b14060130e966e94f143218ffcaedf660d8769b51aae")
  self.idx=read(S/"model.safetensors.index.json","b3313713c3788dc4d52f515ea8de5e63e5b05d3001883c152e4e3a18fe3b70c4")["weight_map"]
  x=json.loads(M.read_bytes());self.mask=x.get("kept",x)
  need(digest(canon(self.mask))=="b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3","mask")
  need(set(self.mask)==set(map(str,range(1,48))) and all(len(v)==K and v==sorted(set(v)) for v in self.mask.values()),"mask shape")
  c=self.c;need((c["num_hidden_layers"],c["hidden_size"],c["head_dim"],c["num_attention_heads"],c["num_key_value_heads"],c["num_experts_per_tok"],c["moe_intermediate_size"],c["num_shared_experts"],c["first_k_dense_replace"],c["router_scaling_factor"])==(48,H,D,HEADS,KV,8,768,1,1,2.826),"config")
  need(c["route_norm"] and c["moe_router_use_sigmoid"] and c["moe_router_enable_expert_bias"] and c["qk_norm"] and not c["enable_moe_fp32_combine"] and c["hidden_act"]=="silu" and not c.get("rope_scaling"),"architecture")
  self.stack=contextlib.ExitStack();self.files={};self.used=set()
 def get(self,key):
  name=self.idx[key]
  if name not in self.files:self.files[name]=self.stack.enter_context(safe_open(str(S/name),framework="pt",device="cpu"))
  self.used.add(key);return self.files[name].get_tensor(key)
 def close(self):self.stack.close()
class QLinear(nn.Module):
 def __init__(self,w,adapt=False,quant=True):
  super().__init__();self.shape=tuple(w.shape);out,inn=self.shape;self.quant=quant
  if quant:
   self.weight=bnb.nn.Params4bit(w.to(torch.float16).contiguous(),requires_grad=False,compress_statistics=True,quant_type="nf4").to("cuda")
   need(self.weight.dtype==torch.uint8 and self.weight.quant_state is not None and self.weight.quant_state.quant_type=="nf4" and self.weight.quant_state.nested and self.weight.numel()==(w.numel()+1)//2,"real nested NF4 storage")
  else:self.weight=nn.Parameter(w.to(device="cuda",dtype=torch.float16),requires_grad=False)
  self.adapt=adapt
  if adapt:
   self.A=nn.Parameter(torch.empty(RANK,inn,device="cuda",dtype=torch.float32));nn.init.kaiming_uniform_(self.A,a=math.sqrt(5));self.B=nn.Parameter(torch.zeros(out,RANK,device="cuda",dtype=torch.float32))
 def forward(self,x):
  y=bnb.matmul_4bit(x.contiguous(),self.weight.t(),quant_state=self.weight.quant_state) if self.quant else F.linear(x,self.weight)
  if self.adapt:y=y+(F.linear(F.linear(x.float(),self.A),self.B)*2.).to(y.dtype)
  return y
class Norm(nn.Module):
 def __init__(self,w):
  super().__init__();self.weight=nn.Parameter(w.to(device="cuda",dtype=torch.float16),requires_grad=False)
 def forward(self,x):
  z=x.float();return (z*torch.rsqrt(z.square().mean(-1,keepdim=True)+1e-5)).to(x.dtype)*self.weight
class MLP(nn.Module):
 def __init__(self,r,p,adapt=False,quant=True):
  super().__init__();self.gate=QLinear(r.get(p+".gate_proj.weight"),adapt,quant);self.up=QLinear(r.get(p+".up_proj.weight"),adapt,quant);self.down=QLinear(r.get(p+".down_proj.weight"),adapt,quant)
 def forward(self,x):return self.down(F.silu(self.gate(x))*self.up(x))
class MoE(nn.Module):
 def __init__(self,r,l,quant=True):
  super().__init__();p=f"model.layers.{l}.mlp";ids=r.mask[str(l)]
  self.router=nn.Parameter(r.get(p+".router.gate.weight")[ids].to(device="cuda",dtype=torch.float32),requires_grad=False)
  self.bias=nn.Parameter(r.get(p+".expert_bias")[ids].to(device="cuda",dtype=torch.float32),requires_grad=False)
  self.experts=nn.ModuleList([MLP(r,p+f".experts.{i}",False,quant) for i in ids])
  self.shared=MLP(r,p+".shared_mlp",True,quant)
  # Router LoRA: delta logits = v @ (Br @ Ar).T; Ar random, Br zero (zero initial delta, Br gradient live).
  self.Ar=nn.Parameter(torch.empty(RANK,H,device="cuda",dtype=torch.float32));nn.init.kaiming_uniform_(self.Ar,a=math.sqrt(5));self.Br=nn.Parameter(torch.zeros(len(ids),RANK,device="cuda",dtype=torch.float32))
 def forward(self,x):
  shape=x.shape;v=x.reshape(-1,H);p=F.linear(v.float(),self.router+(self.Br@self.Ar)*ROUTER_SCALE).sigmoid();ids=(p+self.bias).topk(8,dim=-1,sorted=False).indices
  weights=p.gather(1,ids);weights=weights/(weights.sum(-1,keepdim=True)+1e-20)*2.826
  z=torch.zeros_like(v)
  for i in ids.unique().tolist():
   row,slot=torch.where(ids==i)
   y=(self.experts[i](v[row])*weights[row,slot,None]).to(v.dtype)
   z.index_add_(0,row,y)
  return (z+self.shared(v)).reshape(shape)
def rot(x,c,s):
 a,b=x.chunk(2,-1);return x*c+torch.cat((-b,a),-1)*s
class Block(nn.Module):
 def __init__(self,r,l):
  super().__init__();p=f"model.layers.{l}";a=p+".self_attn"
  self.n1=Norm(r.get(p+".input_layernorm.weight"));self.n2=Norm(r.get(p+".post_attention_layernorm.weight"))
  self.q=QLinear(r.get(a+".q_proj.weight"),True);self.k=QLinear(r.get(a+".k_proj.weight"),True);self.v=QLinear(r.get(a+".v_proj.weight"),True);self.o=QLinear(r.get(a+".o_proj.weight"),True)
  self.qn=Norm(r.get(a+".q_norm.weight"));self.kn=Norm(r.get(a+".k_norm.weight"))
  self.mlp=MoE(r,l) if l else MLP(r,p+".mlp",True)
 def forward(self,x):
  b,n,_=x.shape;y=self.n1(x);q=self.qn(self.q(y).reshape(b,n,HEADS,D).transpose(1,2));k=self.kn(self.k(y).reshape(b,n,KV,D).transpose(1,2));v=self.v(y).reshape(b,n,KV,D).transpose(1,2)
  inv=1./(11158840.0**(torch.arange(0,D,2,device=x.device,dtype=torch.float32)/D));t=torch.arange(n,device=x.device,dtype=torch.float32)[:,None]*inv;emb=torch.cat((t,t),-1)
  c=emb.cos().to(x.dtype);s=emb.sin().to(x.dtype);q=rot(q,c,s);k=rot(k,c,s).repeat_interleave(HEADS//KV,dim=1);v=v.repeat_interleave(HEADS//KV,dim=1)
  a=q@k.transpose(-2,-1)*D**-0.5;a=a.masked_fill(torch.ones((n,n),device=x.device,dtype=torch.bool).triu(1),float("-inf"));z=(a.softmax(-1,dtype=torch.float32).to(x.dtype)@v).transpose(1,2).contiguous().reshape(b,n,-1)
  x=x+self.o(z);return x+self.mlp(self.n2(x))
class Model(nn.Module):
 def __init__(self,r):
  super().__init__();self.emb=nn.Parameter(r.get("model.embed_tokens.weight").to(device="cuda",dtype=torch.float16),requires_grad=False);self.blocks=nn.ModuleList()
  for l in range(48):
   self.blocks.append(Block(r,l))
   torch.cuda.synchronize()
   if l%4==0 or l==47:print("LOAD_LAYER",l,mem(),flush=True)
  self.norm=Norm(r.get("model.norm.weight"));self.head=nn.Parameter(r.get("lm_head.weight").to(device="cuda",dtype=torch.float16),requires_grad=False)
 def forward(self,t):
  x=F.embedding(t,self.emb).detach().requires_grad_(True)
  for layer in self.blocks:x=checkpoint(layer,x,use_reentrant=False)
  return F.linear(self.norm(x),self.head).float()
def inventory(model):
 q=[v for v in model.modules() if isinstance(v,QLinear) and v.quant];a=[p for p in model.parameters() if p.requires_grad]
 routed=[v for m in model.modules() if isinstance(m,MoE) for e in m.experts for v in (e.gate,e.up,e.down)]
 need(all(v.quant and v.weight.dtype==torch.uint8 and not v.weight.requires_grad for v in routed),"all routed weights quantized")
 return dict(quantized_linear=len(q),routed_quantized_linear=len(routed),routed_original_parameters=sum(math.prod(v.shape) for v in routed),routed_packed_bytes=sum(v.weight.numel()*v.weight.element_size() for v in routed),trainable_parameters=sum(p.numel() for p in a),frozen_parameters_storage_bytes=sum(p.numel()*p.element_size() for p in model.parameters() if not p.requires_grad))
def train(model,inp,loss_fn,steps):
 params=[(n,p) for n,p in model.named_parameters() if p.requires_grad];need(params and all(n.endswith((".A",".B")) for n,_ in params),"only adapters")
 base=[(n,p,p._version) for n,p in model.named_parameters() if not p.requires_grad]
 before={n:p.detach().clone() for n,p in params};opt=torch.optim.AdamW([p for _,p in params],lr=1e-4);result=[]
 for i in range(steps):
  opt.zero_grad(set_to_none=True);start=time.monotonic();sample=inp[i] if isinstance(inp,list) else inp;loss=loss_fn(model,sample);need(torch.isfinite(loss).item(),"finite loss");loss.backward()
  grads=[p.grad for _,p in params];need(all(g is not None and torch.isfinite(g).all().item() for g in grads),"finite adapter gradients");need(any(g.abs().max().item()>0 for g in grads),"nonzero gradient")
  grad=float(torch.nn.utils.clip_grad_norm_([p for _,p in params],1.0));need(math.isfinite(grad),"finite grad norm");opt.step();torch.cuda.synchronize()
  need(all(p.grad is None and p._version==v for _,p,v in base),"frozen base unchanged")
  row=dict(step=i+1,sequence_tokens=int(sample.shape[1]),loss=float(loss),grad_norm=grad,seconds=time.monotonic()-start,**mem());result.append(row);print("STEP",row,flush=True)
 changed=sum(not torch.equal(p,before[n]) for n,p in params);need(changed>0,"adapters updated")
 return result,dict(adapter_tensors=len(params),changed_adapter_tensors=changed,frozen_tensors_checked=len(base))
def main(mode):
 need(mode in ("block","full","length"),"mode")
 lease=json.loads(P("/home/cc/.cache/v100-shared-lease/lease.json").read_bytes());need(lease["project"]=="mt-pruning-platform" and lease["batch"]==f"r29-k64-nf4-{mode}" and lease["unit"]==f"r29-k64-nf4-{mode}","lease")
 need(torch.cuda.is_available() and torch.cuda.get_device_capability()==(7,0) and "sm_70" in torch.cuda.get_arch_list(),"actual SM70")
 torch.set_num_threads(4);torch.manual_seed(127);torch.cuda.manual_seed_all(127);torch.cuda.reset_peak_memory_stats()
 # Actual small NF4 backward precedes load, no model allocation if unsupported.
 w=torch.randn(128,128);q=QLinear(w,True);x=torch.randn(2,128,device="cuda",dtype=torch.float16,requires_grad=True);q(x).float().square().mean().backward();need(x.grad is not None and torch.isfinite(x.grad).all().item() and q.B.grad.abs().max().item()>0,"NF4 input/adapter backward");del q,x,w;torch.cuda.empty_cache()
 r=Reader();start=time.monotonic()
 try:
  if mode=="block":
   model=MoE(r,1);iv=inventory(model);need(iv["routed_quantized_linear"]==192,"64 complete experts")
   x=(torch.randn(1,16,H,device="cuda",dtype=torch.float16)*0.2).requires_grad_(True)
   rows,changes=train(model,x,lambda m,t:m(t).float().square().mean(),2)
  else:
   model=Model(r);iv=inventory(model);need(iv["routed_quantized_linear"]==47*64*3 and len(r.used)==9649,"full K64 coverage")
   def synthetic(n):
    x=torch.randint(1000,120000,(1,n),device="cuda");x[:,0]=120000;x[:,-1]=120025;return x
   if mode=="length":
    x=[synthetic(256),synthetic(512)]
    # Synthetic half-sequence prefix, compute loss only on response half.
    def target_loss(m,t):
     start=t.shape[1]//2-1
     return F.cross_entropy(m(t)[:,start:-1,:].reshape(-1,120832),t[:,start+1:].reshape(-1))
    rows,changes=train(model,x,target_loss,2)
   else:
    x=synthetic(32)
    rows,changes=train(model,x,lambda m,t:F.cross_entropy(m(t)[:,:-1,:].reshape(-1,120832),t[:,1:].reshape(-1)),2)
  out=dict(status="PASS_MECHANICAL_NF4_LORA_FEASIBILITY_"+mode.upper(),mode=mode,source_revision=S.name,mask_sha256="b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3",torch=torch.__version__,cuda=torch.version.cuda,bnb=bnb.__version__,gpu=torch.cuda.get_device_name(),arch=torch.cuda.get_arch_list(),source_tensors_read=len(r.used),inventory=iv,steps=rows,adapter_changes=changes,wall_seconds=time.monotonic()-start,memory=mem(),limitations="explicit HYV3 research forward, synthetic input, no quality or HF/PEFT/export equivalence claim; no trained deployable model")
  save(T/f"{mode}-receipt.json",out);print("COMPLETE",json.dumps(out),flush=True)
 finally:r.close()
if __name__=="__main__":main(sys.argv[1])
