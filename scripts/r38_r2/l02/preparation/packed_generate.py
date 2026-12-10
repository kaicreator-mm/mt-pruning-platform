"""Prepared L02 full-prefix greedy generation; no native cache or dispatch."""
import torch


def generate(model, candidate, decode, window, ids, *, n_predict, eos,
             context_limit, width=2048, vocab=120832, check_resource=None):
    if tuple(window) not in ((3,3),(15,18)) or type(width) is not int or width<1 or type(vocab) is not int or vocab<2:
        raise ValueError('geometry')
    if not isinstance(ids,list) or not ids or any(type(t) is not int or not 0<=t<vocab for t in ids):
        raise ValueError('prompt token ids')
    if type(eos) is not int or not 0<=eos<vocab or type(n_predict) is not int or n_predict<1 or type(context_limit) is not int or len(ids)+n_predict>context_limit:
        raise ValueError('generation budget')
    if model.training or candidate.training:
        raise ValueError('evaluation mode required')
    out=[];calls=0;decisions=0;stop='LENGTH'
    with torch.no_grad():
        for _ in range(n_predict):
            prefix=ids+out
            x=torch.tensor(prefix,device=model.emb.device,dtype=torch.long)
            h=decode(model.emb[x].contiguous(),model.emb_kind)
            if h.numel()!=len(prefix)*width or not torch.isfinite(h).all():
                raise ValueError('embedding')
            obs={};y=candidate(model,h.reshape(1,len(prefix),width),window,observe=obs)
            if y.shape!=(1,len(prefix),width):raise ValueError('hidden geometry')
            z=model.logits(y[:,-1:])
            if z.shape!=(1,1,vocab) or not torch.isfinite(z).all():raise ValueError('logits')
            token=int(z.argmax(-1).item());decisions+=1
            calls+=obs['routed_expert_calls_per_token']*len(prefix)
            del x,h,y,z
            if check_resource is not None:check_resource()
            if token==eos:
                stop='EOS';break
            out.append(token)
    return {'tokens':out,'stop':stop,'decisions':decisions,'routed_expert_calls':calls}
