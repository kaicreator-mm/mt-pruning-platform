"""Synthetic-only mechanism diagnostic. Never loads real weights or corpus."""
import json,torch,torch.nn.functional as F,hashlib,pathlib,sys
torch.set_num_threads(2)
g=torch.Generator().manual_seed(270029)
kept=torch.tensor(sorted(torch.randperm(128,generator=g)[:96].tolist()))
def route(scores,bias,allowed,stable=False):
 choice=scores+bias
 if allowed is not None:choice=choice.masked_fill(~allowed,-torch.inf)
 if stable:ids=torch.argsort(choice,dim=-1,descending=True,stable=True)[:,:8]
 else:ids=torch.topk(choice,8,dim=-1,sorted=False).indices
 w=scores.gather(1,ids);w=w/(w.sum(-1,keepdim=True)+1e-20)*2.826
 return ids,w
allowed=torch.zeros(128,dtype=torch.bool);allowed[kept]=True
def compare(s,b,stable):
 a,aw=route(s,b,allowed,stable);c,cw=route(s[:,kept],b[kept],None,stable);c=kept[c]
 return dict(rows=len(s),set_mismatches=int((a.sort(-1).values!=c.sort(-1).values).any(-1).sum()),order_mismatches=int((a!=c).any(-1).sum()),weight_max_abs=float((aw-cw).abs().max()))
score=torch.sigmoid(torch.randn(256,128,generator=g));bias=torch.randn(128,generator=g)*.03
ties=torch.full((256,128),.5);zeros=torch.zeros(128)
r={}
for name,s,b in (("random",score,bias),("exact_ties",ties,zeros),("quantized_ties",(score*8).round()/8,zeros)):
 r[name]={"legacy":compare(s,b,False),"stable_origin_order":compare(s,b,True)}
 assert r[name]["stable_origin_order"]["set_mismatches"]==0 and r[name]["stable_origin_order"]["order_mismatches"]==0 and r[name]["stable_origin_order"]["weight_max_abs"]==0
# Full/compact FP32 GEMM can choose different kernels; check actual shapes.
# No checkpoint or real prompts used. CPU diagnostic only.
mat=[]
router=torch.randn(128,2048,generator=g).bfloat16().float()
for n in (1,2,8,32,128):
 x=torch.randn(n,2048,generator=g).bfloat16().float()
 a=F.linear(x,router);b=F.linear(x,router[kept]);delta=(a[:,kept]-b).abs()
 mat.append(dict(tokens=n,max_abs=float(delta.max()),different_cells=int((delta!=0).sum())))
print(json.dumps(dict(status="SYNTHETIC_ROUTING_MECHANISM_ONLY",torch=torch.__version__,seed=270029,legacy_vs_stable=r,fp32_router_full_vs_compact=mat,limits="Stable tie/order changes runtime semantics; no claim of fix on real weights, original masked equivalence remains FAIL. Must match actual native backend and establish compatibility before use."),indent=2,sort_keys=True))
