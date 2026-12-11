"""Synthetic mechanism probe only: no Hy-MT3 or translation evidence."""
import json
import torch
from torch import nn

torch.set_num_threads(1)
D=32
SEEDS=(11,23,37)


def branches(x,w,g):
    a,m=w
    y=x+g[0]*torch.tanh(x@a)
    return y+g[1]*torch.tanh(y@m)


def run(seed, scenario):
    rng=torch.Generator().manual_seed(seed)
    rnd=lambda *shape:torch.randn(*shape,generator=rng)
    w=tuple(rnd(D,D)/D**.5 for _ in range(2))
    other=tuple(rnd(D,D)/D**.5 for _ in range(2))
    x=rnd(1024,D); h=branches(x,w,(1.,1.))
    # Reachable positive control vs independent missing transform.
    target=branches(h,w,(.35,.65)) if scenario=='reachable' else branches(h,other,(.35,.65))
    def mse(y):return (y[768:]-target[768:]).square().mean().item()
    out={'single':mse(h),'ungated_repeat':mse(branches(h,w,(1.,1.)))}
    for mode,size in [('scalar',1),('channel',D),('parallel_channel',D)]:
        p=nn.Parameter(torch.zeros(2,size));opt=torch.optim.Adam([p],lr=.02)
        def pred():
            g=p.tanh()
            if mode=='parallel_channel':return h+branches(x,w,g)-x
            return branches(h,w,g)
        initial=pred();assert torch.allclose(initial,h,atol=1e-6,rtol=0)
        for step in range(200):
            opt.zero_grad();loss=(pred()[:768]-target[:768]).square().mean();loss.backward()
            if step==0:assert torch.isfinite(p.grad).all() and p.grad.norm()>0
            opt.step()
        out[mode]=mse(pred().detach())
    return out


if __name__=='__main__':
    result={s:[run(seed,s) for seed in SEEDS] for s in ('reachable','independent')}
    print(json.dumps({'torch':torch.__version__,'seeds':SEEDS,'dim':D,'train':768,'test':256,'steps':200,'results':result,'means':{s:{k:sum(r[k] for r in rs)/len(rs) for k in rs[0]} for s,rs in result.items()}},indent=2))
