"""CPU saved-activation storage census for the chunked T01 loss.
Synthetic states and frozen linear projection at target vocabulary width only.
Not actual GGUF/V100 memory or performance evidence."""
import json,math,time
import torch
import torch.nn.functional as F
from semantic_boundary_chunked import chunked_objective

def census():
    torch.manual_seed(4401)
    torch.set_num_threads(2)
    rows,dim,vocab=96,32,120832
    x=torch.randn(rows,dim)*.1
    head=torch.randn(vocab,dim)*.1
    ids=torch.randint(vocab,(rows,))
    pos=47;bad=(int(ids[pos])+1)%vocab
    def one(mode):
        h=x.clone().requires_grad_()
        exclude={z.untyped_storage().data_ptr() for z in (h,ids,head)}
        kept={};calls=[];start=time.monotonic()
        def pack(t):
            s=t.untyped_storage()
            p=s.data_ptr()
            if s.nbytes() and p not in exclude:kept[p]=max(kept.get(p,0),s.nbytes())
            return t
        def project(z):
            calls.append(z.shape[0])
            return F.linear(z,head)
        # Hook only the forward-save phase, not transient tensors used in backward.
        with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
            if mode=='dense':
                z=project(h);loss=F.cross_entropy(z,ids)+.25*F.softplus(z[pos,bad]-z[pos,ids[pos]])
            else:
                loss=chunked_objective(h,ids,project,pos,bad,weight=.25,chunk_size=8,recompute=mode=='checkpoint')
        fwd_calls=len(calls)
        g=torch.autograd.grad(loss,h)[0]
        rec=dict(mode=mode,loss=float(loss.detach()),saved_noninput_storage_bytes=sum(kept.values()),largest_saved_storage_bytes=max(kept.values(),default=0),projection_max_rows=max(calls),forward_calls=fwd_calls,total_projection_calls=len(calls),wall_seconds=round(time.monotonic()-start,3))
        return rec,g
    recs=[];ref=None
    for mode in ('dense','chunk_only','checkpoint'):
        r,g=one(mode)
        if ref is None:ref=(r,g)
        else:
            r['loss_abs_delta']=abs(r['loss']-ref[0]['loss'])
            r['gradient_max_abs_delta']=float((g-ref[1]).abs().max())
            assert r['loss_abs_delta']<5e-6 and torch.allclose(g,ref[1],atol=2e-7,rtol=2e-5)
        recs.append(r)
    assert recs[2]['projection_max_rows']==8 and recs[2]['forward_calls']==12
    assert recs[2]['saved_noninput_storage_bytes']<recs[0]['saved_noninput_storage_bytes']/10
    print(json.dumps(dict(scope='SYNTHETIC_CPU_SAVED_STORAGE_ONLY',rows=rows,hidden=dim,vocab=vocab,records=recs),indent=2))
if __name__=='__main__':census()
