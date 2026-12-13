"""Fixed-capacity hierarchical memory, causal tag/collision abstention."""
import torch,math
from torch.nn import functional as F
from memory import Memory,rms,SIZES,OFFSETS
from hierarchical_coverage import keys,tag,fit_index,lookup
ORDERS=(1,1,2,3)
class HierarchicalMemory(Memory):
    def forward(self,h,index,mask,*,mode='on'):
        if mode=='off':return h
        if mode not in ('on','shuffled'):raise ValueError('mode')
        if index.shape!=h.shape[:-1]+(4,) or mask.shape!=index.shape or mask.dtype!=torch.bool or index.dtype!=torch.long or h.dtype!=self.table.dtype:raise ValueError('geometry')
        if h.device!=self.table.device or index.device!=h.device or mask.device!=h.device:raise ValueError('device')
        for j,(o,n) in enumerate(zip(OFFSETS,SIZES)):
            if not bool(((index[...,j]>=o)&(index[...,j]<o+n)).all()):raise ValueError('partition')
        if mode=='shuffled':index=torch.stack([o+((index[...,j]-o)*5+1)%n for j,(o,n) in enumerate(zip(OFFSETS,SIZES))],-1)
        e=(F.embedding(index,self.table)*mask.unsqueeze(-1)).flatten(-2)
        k=F.linear(e,self.key);v=F.linear(e,self.value)
        q=rms(h.float(),self.eps)*self.query_scale.float()
        gate=torch.sigmoid((q*rms(k.float(),self.eps)).sum(-1,keepdim=True)/math.sqrt(h.shape[-1]))
        return h+(gate*v.float()).to(h.dtype)
def indexed(ids,slots,seed):
    seq,_=keys(ids,[0]*len(ids),orders=ORDERS)
    ix=[];m=[]
    for ks in seq:
        ix.append([o+tag(k,j,seed)%n for j,(k,o,n) in enumerate(zip(ks,OFFSETS,SIZES))])
        m.append([lookup(k,j,slots,seed,min_support=1 if j<2 else 2) for j,k in enumerate(ks)])
    return ix,m
def self_test():
    seed=20261211
    rows=[{'ids':[11,12,11,12,13]}];slots,_=fit_index(rows,ORDERS,seed)
    ids=[11,12,13,9999];ix,mask=indexed(ids,slots,seed)
    assert indexed(ids[:2],slots,seed)==(ix[:2],mask[:2])
    assert not any(mask[-1])
    m=HierarchicalMemory(seed=seed);h=torch.randn(1,len(ids),2048)
    i=torch.tensor(ix).unsqueeze(0);a=torch.tensor(mask).unsqueeze(0)
    assert sum(p.numel() for p in m.parameters())==3147776
    assert torch.equal(m(h,i,a),h)
    with torch.no_grad():m.table.fill_(.02)
    y=m(h,i,a);assert torch.equal(y[:,-1],h[:,-1]) and not torch.equal(y[:,:-1],h[:,:-1])
    assert torch.equal(m(h,i,a,mode='off'),h)
    y.square().mean().backward()
    assert torch.isfinite(m.table.grad).all() and float(m.table.grad.norm())>0
    return {'causal_prefix':True,'unseen_abstention':True,'zero_init':True,'same_parameter_count':True,'off_exact':True,'finite_gradient':True,'support_threshold_high_order':2}
