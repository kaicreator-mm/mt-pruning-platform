"""Synthetic CPU reference for the single NG01 trainable memory proposal.
Fixed original-ID addressing, no tokenizer, corpus, model loader or optimizer.
"""
from dataclasses import dataclass
import math
import hashlib
import struct
import torch
from torch import nn
from torch.nn import functional as F

VOCAB=120832
EOS=120025
PAD=VOCAB
SIZES=(8192,8192,32768,32768)
OFFSETS=(0,8192,16384,49152)
ORDERS=(2,2,3,3)
ROWS=sum(SIZES)
WIDTH=32
HIDDEN=2048
ADDRESS_ID="ng02-blake2b64-keyed-le-v2"
HASH_PERSON=b"MT-NG02-HASH-v2"

@dataclass(frozen=True)
class History:
    ids:tuple=()
    segment:int|None=None

def addresses(ids,segments,history=History(),*,seed=20261211):
    """Address each observed token and causal suffix, never the next target.
    Request reset is explicit via fresh History. EOS resets after itself.
    Pure reference state, no in-place mutation, no cross-request globals.
    """
    if type(seed) is not int or not 0<=seed<2**31:raise ValueError('seed')
    if type(ids) not in (list,tuple) or type(segments) not in (list,tuple) or len(ids)!=len(segments):raise ValueError('sequence shape')
    if type(history) is not History or len(history.ids)>2 or any(type(t) is not int or not 0<=t<VOCAB or t==EOS for t in history.ids):raise ValueError('history')
    if history.segment is not None and (type(history.segment) is not int or history.segment<0):raise ValueError('history segment')
    if history.segment is None and history.ids:raise ValueError('history segment missing')
    last=history.ids;prev=history.segment;result=[]
    for token,seg in zip(ids,segments):
        if type(token) is not int or not 0<=token<VOCAB or type(seg) is not int or seg<0:raise ValueError('token/segment')
        if seg!=prev:last=()
        suffix=(PAD,PAD)+last+(token,)
        row=[]
        for head,(order,size,off) in enumerate(zip(ORDERS,SIZES,OFFSETS)):
            # Full causal suffix, uint32 LE IDs; keyed by uint32 LE seed/head.
            # BLAKE2b-64 uses its specified arithmetic; no host integer overflow.
            key=struct.pack("<II",seed,head)
            msg=struct.pack("<"+"I"*order,*suffix[-order:])
            digest=hashlib.blake2b(msg,key=key,digest_size=8,person=HASH_PERSON).digest()
            row.append(off+int.from_bytes(digest,"little")%size)
        result.append(row)
        last=() if token==EOS else (last+(token,))[-2:]
        prev=seg
    return result,History(last,prev)

def rms(x,eps):
    return x*torch.rsqrt(x.square().mean(dim=-1,keepdim=True)+eps)

class Memory(nn.Module):
    def __init__(self,*,seed=20261211,eps=1e-6):
        super().__init__()
        if type(seed) is not int or not 0<=seed<2**31:raise ValueError('seed')
        if not math.isfinite(eps) or eps<=0:raise ValueError('eps')
        self.eps=eps
        # Explicit CPU generator does not advance global RNG.
        g=torch.Generator(device='cpu').manual_seed(seed)
        self.table=nn.Parameter(torch.zeros(ROWS,WIDTH))
        self.key=nn.Parameter(torch.empty(HIDDEN,4*WIDTH))
        self.value=nn.Parameter(torch.empty(HIDDEN,4*WIDTH))
        with torch.no_grad():
            self.key.uniform_(-1/math.sqrt(4*WIDTH),1/math.sqrt(4*WIDTH),generator=g)
            self.value.uniform_(-1/math.sqrt(4*WIDTH),1/math.sqrt(4*WIDTH),generator=g)
        self.query_scale=nn.Parameter(torch.ones(HIDDEN))
    def forward(self,h,index,*,mode='on'):
        if h.shape[-1]!=HIDDEN or index.shape!=h.shape[:-1]+(4,) or index.dtype!=torch.long:raise ValueError('input geometry')
        if index.device!=h.device or self.table.device!=h.device or h.dtype!=self.table.dtype:raise ValueError('device/dtype')
        if mode not in ('on','off','shuffled'):raise ValueError('mode')
        for j,(o,n) in enumerate(zip(OFFSETS,SIZES)):
            if not bool(((index[...,j]>=o)&(index[...,j]<o+n)).all()):raise ValueError('partition')
        if mode=='off':return h
        if mode=='shuffled':
            # Fixed within-head bijection, an inference intervention on the same
            # trained table. Not a distinct learning arm or causal quality proof.
            index=torch.stack([o+((index[...,j]-o)*5+1)%n for j,(o,n) in enumerate(zip(OFFSETS,SIZES))],-1)
        e=F.embedding(index,self.table).flatten(-2)
        k=F.linear(e,self.key);v=F.linear(e,self.value)
        q=rms(h.float(),self.eps)*self.query_scale.float()
        gate=torch.sigmoid((q*rms(k.float(),self.eps)).sum(dim=-1,keepdim=True)/math.sqrt(HIDDEN))
        return h+(gate*v.float()).to(h.dtype)

def accounting():
    p=ROWS*WIDTH+2*HIDDEN*(4*WIDTH)+HIDDEN
    return dict(parameters=p,table_parameters=ROWS*WIDTH,fp16_weights=p*2,fp32_weights=p*4,
        fp32_gradient=p*4,fp32_adam_moments=p*8,fp32_master=p*4,
        fp32_training_state=p*16,mixed_training_state_conservative=p*18,
        cpu_fp32_resident_if_single_copy=p*4,cpu_fp16_resident_if_single_copy=p*2,
        cpu_plus_gpu_mixed_if_separate_fp32_cpu_copy=p*22,
        minimum_deploy_reclaim_fp16=p*2,linear_macs_per_token=2*HIDDEN*4*WIDTH,
        history_max_token_ids_per_sequence=2,
        excludes=['allocator/serialization overhead','activation/checkpoint workspace','index and segment tensors','base model and optimizer framework metadata'])
