"""Single-request bounded greedy generation over the full-model CPU cache reference."""
import torch
from cached_window import CachedWindow

@torch.no_grad()
def greedy_cached(model,window,bridge,decode,ids,*,vocab,eos,n_predict,context_limit,repeat=True,specialize=True,check_resource):
    if any(type(v) is not int for v in (vocab,eos,n_predict,context_limit)) or vocab<2 or not 0<=eos<vocab or n_predict<1 or not 1<=context_limit<=2048:
        raise ValueError('generation settings')
    if not ids or any(type(t) is not int or not 0<=t<vocab for t in ids) or len(ids)+n_predict>context_limit:
        raise ValueError('token or context budget')
    if model.emb.shape[0]!=vocab:raise ValueError('embedding vocabulary')
    check_resource()
    cache=CachedWindow(window,model,bridge,max_tokens=context_limit,repeat=repeat,specialize=specialize,full_model=True)
    def logits(tokens):
        check_resource()
        t=torch.tensor(tokens,device=model.emb.device,dtype=torch.long)
        x=decode(model.emb[t].contiguous(),model.emb_kind).reshape(1,len(tokens),2048)
        y=cache.append(x,logits_vocab=vocab)
        check_resource()
        return y
    y=logits(ids);out=[];decisions=0;stop='LENGTH'
    for i in range(n_predict):
        token=int(y[0,0].argmax().item());decisions+=1
        if token==eos:
            stop='EOS';break
        out.append(token)
        if i+1<n_predict:y=logits([token])
    return dict(tokens=out,stop=stop,decisions=decisions,processed_tokens=cache.position,logical_slots=len(cache.slots))
