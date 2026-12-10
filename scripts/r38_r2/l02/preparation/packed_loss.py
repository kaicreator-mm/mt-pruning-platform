"""Prepared packed-model translation loss interface, no runtime load/dispatch."""
import torch
from torch.nn import functional as F


def make_loss(decode, window, *, width=2048, vocab=120832, observe=None):
    if tuple(window) not in ((3,3),(15,18)) or type(width) is not int or width<1 or type(vocab) is not int or vocab<2:
        raise ValueError('model geometry')
    def loss(model,candidate,row):
        ids,start=row['ids'],row['start']
        if row['role']!='fit' or type(start) is not int or not 1<=start<len(ids) or any(type(t) is not int or not 0<=t<vocab for t in ids):
            raise ValueError('fit token boundary or vocabulary')
        x=torch.tensor([ids],device=model.emb.device,dtype=torch.long)
        h=decode(model.emb[x.reshape(-1)].contiguous(),model.emb_kind)
        if h.numel()!=len(ids)*width or not torch.isfinite(h).all():
            raise ValueError('decoded embedding')
        obs={}
        y=candidate(model,h.reshape(1,len(ids),width),window,grad=True,observe=obs)
        if y.shape!=(1,len(ids),width):
            raise ValueError('hidden geometry')
        # Match L01: prediction at position t-1 supervises response token t.
        logits=model.logits(y[:,start-1:-1])
        if logits.shape!=(1,len(ids)-start,vocab) or not torch.isfinite(logits).all():
            raise ValueError('response logits')
        value=F.cross_entropy(logits.reshape(-1,vocab),x[0,start:])
        if not torch.isfinite(value):
            raise ValueError('nonfinite loss')
        if observe is not None:
            observe({'group':row['group'],'direction':row['direction'],'response_tokens':len(ids)-start,'block_calls':len(obs['block_calls']),'routed_expert_calls_per_token':obs['routed_expert_calls_per_token']})
        return value
    return loss
