"""I60 actual deployed matrix identity and GPU differentiable bridge pilot. No optimizer."""
import pathlib as P,hashlib,json,sys,contextlib,time
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';O=D/'i60-gguf-bridge-v1'
F=D/'i56-primary-transfer-v1/primary_fusion.gguf';S=R/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06'
MASK=R/'r31-k64-small-v1/mask-primary-K64-v2.json'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,p
 return json.loads(p.read_text())
def main():
 import numpy as np,torch,bitsandbytes as bnb
 from safetensors import safe_open
 from i60_gguf_linear import FrozenLinear,decode
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 assert sha(R/'r28-flex/llama.cpp/gguf-py/gguf/quants.py')=='f896726209ba8c91afd083dd87031c2d39dc4ef6a78e8a6c12763eeb8ed6ff84'
 assert sha(F)=='14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e'
 mask=rd(MASK,'0a819154c0306d3208220f05d8334d706cf99797964e014706a37c179207aefc')
 idx=rd(S/'model.safetensors.index.json','b3313713c3788dc4d52f515ea8de5e63e5b05d3001883c152e4e3a18fe3b70c4')['weight_map']
 lease=rd(P.Path.home()/'.cache/v100-shared-lease/lease.json');assert lease['project']=='mt-pruning-platform' and lease['batch']==lease['unit']=='r32-i60-gguf-bridge-v1' and lease['kind']=='gpu'
 assert '/r32-i60-gguf-bridge-v1.service' in P.Path('/proc/self/cgroup').read_text()
 assert torch.cuda.get_device_capability()==(7,0);torch.manual_seed(127);torch.cuda.manual_seed_all(127);torch.set_num_threads(2)
 ts={t.name:t for t in gguf.GGUFReader(F).tensors};assert len(ts)==766
 # Fixed layer quartiles, slot 0 and 32, all three projections. No output-driven selection.
 cases=[]
 for l in (1,16,32,47):
  for slot in (0,32):
   for op in ('gate','up','down'):
    name=f'blk.{l}.ffn_{op}_exps.weight';k=f'model.layers.{l}.mlp.experts.{mask[str(l)][slot]}.{op}_proj.weight'
    cases.append((name,slot,k,None))
 # Actual embedding/output blocks, same first 256 rows for reference.
 cases.extend([('token_embd.weight',None,'model.embed_tokens.weight',256),('output.weight',None,'lm_head.weight',256)])
 O.mkdir(mode=0o700);rows=[]
 def rel(a,b):return float((a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-12))
 with contextlib.ExitStack() as stack:
  fs={}
  for name,slot,key,limit in cases:
   t=ts[name];kind=t.tensor_type.name;assert kind in ('Q4_K','Q6_K')
   p=np.array(t.data if slot is None else t.data[slot],copy=True) if limit is None else np.array(t.data[:limit],copy=True)
   original=hashlib.sha256(p.tobytes()).hexdigest()
   ref=gguf.dequantize(p,t.tensor_type);assert ref.ndim==2 and np.isfinite(ref).all()
   b=torch.from_numpy(p).cuda();w=decode(b,kind,torch.float32)
   err=float((w.cpu()-torch.from_numpy(ref)).abs().max());assert err<=1e-7,(name,err)
   # FP16 conversion must match rounding of canonical decoded stored weights.
   w16=w.half();assert torch.equal(w16.cpu(),torch.from_numpy(ref).half())
   shard=idx[key]
   if shard not in fs:fs[shard]=stack.enter_context(safe_open(str(S/shard),framework='pt',device='cpu'))
   hf=fs[shard].get_tensor(key) if limit is None else fs[shard].get_slice(key)[:limit,:]
   assert tuple(hf.shape)==tuple(w.shape);hf=hf.half().contiguous()
   nf=bnb.nn.Params4bit(hf,requires_grad=False,compress_statistics=True,quant_type='nf4').to('cuda')
   nf_w=bnb.functional.dequantize_4bit(nf.data,nf.quant_state).float()
   assert nf_w.shape==w.shape and torch.isfinite(nf_w).all()
   # Synthetic fixed input and adjoint; no inference on evaluation sources.
   x=(torch.randn(16,w.shape[1],device='cuda',dtype=torch.float16)*.2).requires_grad_()
   g=torch.randn(16,w.shape[0],device='cuda',dtype=torch.float16)*.2
   m=FrozenLinear(b,kind);torch.cuda.reset_peak_memory_stats()
   z=m(x);z.backward(g);grad=x.grad.detach().clone()
   y=torch.nn.functional.linear(x.detach(),w16);gy=g@w16
   assert torch.equal(z,y) and torch.equal(grad,gy)
   assert torch.isfinite(z).all() and torch.isfinite(grad).all()
   qpeak=torch.cuda.max_memory_allocated()
   def timing(fn):
    a=torch.cuda.Event(enable_timing=True);e=torch.cuda.Event(enable_timing=True)
    xx=x.detach().clone().requires_grad_();fn(xx).backward(g);torch.cuda.synchronize()
    a.record()
    for _ in range(3):
     xx=x.detach().clone().requires_grad_();fn(xx).backward(g)
    e.record();e.synchronize();return a.elapsed_time(e)/3
   qms=timing(m);nf_fn=lambda x:bnb.matmul_4bit(x.contiguous(),nf.t(),quant_state=nf.quant_state)
   nx=x.detach().clone().requires_grad_();ny=nf_fn(nx);ny.backward(g);assert torch.isfinite(nx.grad).all()
   nms=timing(nf_fn)
   row=dict(name=name,slot=slot,hf_key=key,kind=kind,shape=list(w.shape),packed_sha256=original,canonical_max_abs=err,forward_equal=True,backward_equal=True,stored_vs_nf4_weight_rel=rel(nf_w,w),stored_vs_nf4_forward_rel=rel(ny,z),stored_vs_nf4_input_grad_rel=rel(nx.grad,grad),gguf_fwd_bwd_ms=qms,nf4_fwd_bwd_ms=nms,peak_allocated_mib=qpeak/2**20)
   rows.append(row);print('MATRIX',json.dumps(row),flush=True)
   del w,w16,nf,nf_w,x,g,m,z,grad,y,gy,nx,ny,b,hf,nf_fn;torch.cuda.empty_cache()
 assert len(rows)==26 and {r['kind'] for r in rows}=={'Q4_K','Q6_K'}
 assert sha(F)=='14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e'
 result=dict(status='ACTUAL_STORED_GGUF_MATRIX_FORWARD_BACKWARD_BRIDGE',rows=rows,model_sha256=sha(F),limits='24 actual expert projections plus 2 actual embedding/head row slices. Synthetic activation and adjoint. Compare stored GGUF decoded weights to NF4 from same original HF expert, not ggml activation quantization or full architecture equality. FP16 dense active-expert reconstruction may be slower; full model and training feasibility unproven. No optimizer or model mutation.')
 p=O/'result.json'
 with p.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
 print('RESULT',sha(p),len(rows),flush=True)
if __name__=='__main__':main()
