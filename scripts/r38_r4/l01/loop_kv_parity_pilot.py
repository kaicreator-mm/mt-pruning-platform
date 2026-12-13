"""Synthetic CPU GQA + fixed-top-k MoE cache parity. No project data/weights."""
import json, time, torch, math
import torch.nn.functional as F
D,H,G,HD,E,K,V=64,8,2,16,8,2,64
SEEDS=(647,653,659)
LENGTHS=(32,64,128)
SCHEDULES={'base':(0,1,2),'repeat':(0,1,1,2)}
MODES=('fp16','fp32_attention','fp32')
TOL=.002

def norm(x):
    z=x.float();return (z*torch.rsqrt(z.square().mean(-1,keepdim=True)+1e-5)).to(x.dtype)

def model(seed,dtype):
    g=torch.Generator().manual_seed(seed)
    def w(o,i):return (torch.randn(o,i,generator=g)/math.sqrt(i)).to(dtype)
    return [(w(H*HD,D),w(G*HD,D),w(G*HD,D),w(D,H*HD),w(E,D),w(E,D),w(E*D,D)) for _ in range(3)],w(V,D)

def rotate(x,start):
    n=x.shape[-2];t=torch.arange(start,start+n,dtype=torch.float32)[:,None]/(11158840.**(torch.arange(0,HD,2)/HD));a,b=x.chunk(2,-1);z=torch.cat((t,t),-1)
    return x*z.cos().to(x.dtype)+torch.cat((-b,a),-1)*z.sin().to(x.dtype)

def forward(x,weights,head,schedule,mode,cache=None,start=0):
    routes=[]; n=x.shape[0]
    if cache is not None and set(cache)!=set(range(len(schedule))) and start:raise ValueError('incomplete visit cache')
    for visit,l in enumerate(schedule):
        qw,kw,vw,ow,rw,bw,ew=weights[l];y=norm(x)
        q=rotate(norm(F.linear(y,qw).view(n,H,HD).transpose(0,1)),start)
        k=rotate(norm(F.linear(y,kw).view(n,G,HD).transpose(0,1)),start)
        v=F.linear(y,vw).view(n,G,HD).transpose(0,1)
        if cache is not None:
            if start:
                pk,pv=cache[visit]
                if pk.shape[-2]!=start or pv.shape[-2]!=start:raise ValueError('visit cache position mismatch')
                k=torch.cat((pk,k),-2);v=torch.cat((pv,v),-2)
            cache[visit]=(k,v)
        kk=k.repeat_interleave(H//G,dim=0);vv=v.repeat_interleave(H//G,dim=0)
        mask=torch.arange(k.shape[-2])[None,:]>torch.arange(start,start+n)[:,None]
        if mode=='fp32_attention':
            a=(q.float()@kk.float().transpose(-1,-2))*HD**-.5
            z=(a.masked_fill(mask,-torch.inf).softmax(-1)@vv.float()).to(x.dtype)
        else:
            a=(q@kk.transpose(-1,-2))*HD**-.5
            z=a.masked_fill(mask,-torch.inf).softmax(-1,dtype=torch.float32).to(x.dtype)@vv
        x=x+F.linear(z.transpose(0,1).reshape(n,-1),ow)
        y=norm(x);p=F.linear(y.float(),rw.float()).sigmoid();ids=p.topk(K,dim=-1).indices
        wt=p.gather(1,ids);wt=wt/wt.sum(-1,keepdim=True)*2.826
        # All toy experts evaluated to isolate shape-dependent rounding. Not sparse-kernel timing.
        e=F.linear(y,ew).reshape(n,E,D).tanh();r=(e.gather(1,ids[:,:,None].expand(-1,-1,D))*wt[:,:,None]).sum(1).to(x.dtype)
        x=x+r;routes.append(ids.sort(-1).values)
    return F.linear(norm(x),head).float(),torch.stack(routes)

def trial(seed,n,mode,name):
    dt=torch.float32 if mode=='fp32' else torch.float16
    weights,head=model(seed,dt);g=torch.Generator().manual_seed(seed+1000);x=torch.randn(n,D,generator=g).to(dt);sched=SCHEDULES[name]
    with torch.inference_mode():
        ref,rr=forward(x,weights,head,sched,mode)
        # Actual FP16 same-schedule full prefix reference, separate from within-mode cache parity.
        hw,hh=model(seed,torch.float16);base,br=forward(x.half(),hw,hh,sched,'fp16')
        out=[];routes=[];cache={};prefill=n//2;st=time.perf_counter()
        z,r=forward(x[:prefill],weights,head,sched,mode,cache,0);out.append(z);routes.append(r)
        for i in range(prefill,n):
            z,r=forward(x[i:i+1],weights,head,sched,mode,cache,i);out.append(z);routes.append(r)
        cached=time.perf_counter()-st;out=torch.cat(out);routes=torch.cat(routes,dim=1)
        st=time.perf_counter()
        for i in range(prefill,n):forward(x[:i+1],weights,head,sched,mode)
        full=time.perf_counter()-st
        # Compare each step to its own full-prefix recomputation, not just final full sequence.
        prefix=[];pr=[]
        for i in range(prefill,n):
            z,r=forward(x[:i+1],weights,head,sched,mode);prefix.append(z[-1]);pr.append(r[:,-1])
        prefix=torch.stack(prefix);pr=torch.stack(pr,dim=1);delta=(out[prefill:]-prefix).abs();od=(out-ref).abs();same=(routes[:,prefill:]==pr).all(-1)
        return dict(seed=seed,length=n,schedule=name,mode=mode,max_prefix_delta=float(delta.max()),mean_prefix_delta=float(delta.mean()),max_whole_delta=float(od.max()),top1_disagreements=int((out[prefill:].argmax(-1)!=prefix.argmax(-1)).sum()),route_disagreements=int((~same).sum()),fp16_full_delta=float((ref-base).abs().max()),fp16_top1_disagreements=int((ref.argmax(-1)!=base.argmax(-1)).sum()),fp16_route_disagreements=int((~(rr==br).all(-1)).sum()),cache_ms=1000*cached,full_decode_ms=1000*full,cache_bytes=sum(t.numel()*t.element_size() for pair in cache.values() for t in pair),pass_parity=bool(delta.max()<=TOL and same.all() and (out[prefill:].argmax(-1)==prefix.argmax(-1)).all()))

def main():
    torch.set_num_threads(1);rows=[]
    for seed in SEEDS:
        for n in LENGTHS:
            for name in SCHEDULES:
                for mode in MODES:rows.append(trial(seed,n,mode,name))
    # negative control: incorrect visit namespace and incorrect position must fail closed
    w,h=model(647,torch.float32);x=torch.randn(4,D);c={};forward(x[:2],w,h,SCHEDULES['repeat'],'fp32',c,0)
    guards=[]
    for wrong,start in [({k:v for k,v in c.items() if k!=2},2),(c,1)]:
        try:forward(x[2:3],w,h,SCHEDULES['repeat'],'fp32',wrong,start)
        except ValueError as e:guards.append(str(e))
        else:guards.append('UNEXPECTED_ACCEPT')
    assert 'UNEXPECTED_ACCEPT' not in guards
    print(json.dumps(dict(scope='synthetic_cpu_gqa_moe_visit_cache',torch=torch.__version__,cuda=torch.cuda.is_available(),tolerance=TOL,comparisons=len(rows),guards=guards,rows=rows),indent=2))
if __name__=='__main__':main()
