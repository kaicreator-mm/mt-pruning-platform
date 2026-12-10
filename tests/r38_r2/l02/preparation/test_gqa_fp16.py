"""CPU-only synthetic precision checks; not GPU or model parity."""
import math
import unittest
import torch
from gqa_reference import compact_attention, rope
from logical_kv import LogicalKV


def scalar_rope(x, start):
    # Independent scalar angles and split-half rotation, double precision.
    y=x.double()
    out=torch.empty_like(y)
    for t in range(x.shape[-2]):
        for j in range(64):
            angle=(start+t)*math.exp(-math.log(11158840.0)*j/64)
            c,s=math.cos(angle),math.sin(angle)
            a,b=y[...,t,j],y[...,t,j+64]
            out[...,t,j]=a*c-b*s
            out[...,t,j+64]=b*c+a*s
    return out


def expanded(q,k,v):
    # Independent per-head expanded reference, using the same production RoPE
    # for precision comparison; scalar RoPE is checked separately.
    q,k=rope(q,0),rope(k,0).repeat_interleave(8,dim=1)
    v=v.repeat_interleave(8,dim=1)
    n=q.shape[-2]
    scores=(q@k.transpose(-2,-1))*128**-.5
    return scores.masked_fill(torch.ones(n,n,dtype=torch.bool).triu(1),-torch.inf).softmax(-1,dtype=torch.float32).to(q.dtype)@v


def fixture(dtype):
    gen=torch.Generator().manual_seed(187)
    return tuple((torch.randn(2,h,13,128,generator=gen)*.4).to(dtype) for h in (32,4,4))


class PrecisionTests(unittest.TestCase):
    def test_independent_scalar_rope(self):
        gen=torch.Generator().manual_seed(42)
        for dtype in (torch.float32,torch.float16):
            x=(torch.randn(1,4,5,128,generator=gen)*.4).to(dtype)
            for start in (0,17,4093,8187):
                a=rope(x,start).double(); b=scalar_rope(x,start)
                err=float((a-b).abs().max())
                print('rope',dtype,start,'max_abs',err)
                torch.testing.assert_close(a,b,atol=0.002 if dtype==torch.float16 else 0.0004,rtol=0)

    def test_fp16_compact_and_chunked(self):
        q,k,v=fixture(torch.float16)
        expected=expanded(q,k,v)
        full=compact_attention(q,k,v,0)
        torch.testing.assert_close(full,expected,atol=.001,rtol=.001)
        print('fp16_full_max_abs',float((full-expected).abs().max()))
        for sizes in ((1,)*13,(3,4,6),(8,5)):
            c=LogicalKV((15,),2,13);i=0;out=[]
            for size in sizes:
                c.begin(i,size)
                args=[x[:,:,i:i+size] for x in (q,k,v)]
                z=compact_attention(*args,i,cache=c,key=(15,0))
                compact_attention(*args,i,cache=c,key=(15,1))
                c.commit();out.append(z);i+=size
            actual=torch.cat(out,dim=2)
            print('fp16_chunk',sizes,'max_abs',float((actual-expected).abs().max()))
            torch.testing.assert_close(actual,expected,atol=.001,rtol=.001)
            self.assertEqual(c.payload_bytes,2*2*2*4*13*128*2)

    def test_precision_against_float32(self):
        q,k,v=fixture(torch.float16)
        a=compact_attention(q,k,v,0).float()
        b=compact_attention(q.float(),k.float(),v.float(),0)
        err=float((a-b).abs().max())
        print('fp16_vs_fp32_max_abs',err)
        torch.testing.assert_close(a,b,atol=.002,rtol=.002)

if __name__=='__main__':unittest.main()
