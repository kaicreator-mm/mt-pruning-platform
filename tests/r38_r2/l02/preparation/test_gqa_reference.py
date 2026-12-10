import unittest
import torch
from gqa_reference import compact_attention, rope, HEAD_DIM
from logical_kv import LogicalKV


def expanded(q,k,v):
    # Independent full-prefix implementation of the pinned reference attention.
    q,k=rope(q,0),rope(k,0).repeat_interleave(8,dim=1)
    v=v.repeat_interleave(8,dim=1)
    n=q.shape[-2]
    s=q@k.transpose(-2,-1)*HEAD_DIM**-.5
    return s.masked_fill(torch.ones(n,n,dtype=torch.bool).triu(1),-torch.inf).softmax(-1,dtype=torch.float32).to(q.dtype)@v


def forward(x,visits,cache=None,oracle=False):
    pos=0 if cache is None else cache.position
    if cache is not None:cache.begin(pos,x.shape[-2])
    try:
        for j in range(visits):
            for layer in (15,16,17,18):
                q=x.repeat_interleave(8,dim=1)*(.5+layer*.01)
                k=x*.7;v=x*.8
                y=expanded(q,k,v) if oracle else compact_attention(q,k,v,pos,cache=cache,key=None if cache is None else (layer,j))
                x=x+.1*y.reshape(x.shape[0],4,8,x.shape[-2],128).mean(2)
        if cache is not None:cache.commit()
        return x
    except BaseException:
        if cache is not None:cache.abort()
        raise


class Tests(unittest.TestCase):
    def test_full_against_expanded(self):
        x=torch.randn(1,4,7,128,generator=torch.Generator().manual_seed(12))*.2
        for n in (2,3,4):
            a,b=forward(x,n),forward(x,n,oracle=True)
            torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
            print('full',n,'max_abs',float((a-b).abs().max()))
    def test_chunk_parity_and_payload(self):
        x=torch.randn(1,4,7,128,generator=torch.Generator().manual_seed(12))*.2
        for n in (2,3,4):
            expected=forward(x,n,oracle=True)
            for sizes in ((1,)*7,(2,3,2),(4,3)):
                c=LogicalKV((15,16,17,18),n,7);i=0;out=[]
                for s in sizes:out.append(forward(x[:,:,i:i+s],n,c));i+=s
                actual=torch.cat(out,dim=-2)
                torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
                self.assertEqual(c.payload_bytes,2*4*n*4*7*128*4)
                self.assertEqual(c.position,7)
                print('chunk',n,sizes,'max_abs',float((actual-expected).abs().max()),'bytes',c.payload_bytes)
    def test_future_token_causality(self):
        x=torch.randn(1,4,7,128,generator=torch.Generator().manual_seed(12))*.2
        y=x.clone();y[:,:,4:]+=1
        for n in (2,3,4):torch.testing.assert_close(forward(x,n)[:,:,:4],forward(y,n)[:,:,:4],atol=1e-6,rtol=1e-5)
    def test_reject_missing_prefix_and_geometry(self):
        q=torch.ones(1,32,1,128);k=torch.ones(1,4,1,128)
        for args in ((q,k,k,1),(q[:,:8],k,k,0),(q,k.double(),k,0)):
            with self.assertRaises(ValueError):compact_attention(*args)
        c=LogicalKV((15,),2,2);c.begin(0,1)
        with self.assertRaises(ValueError):compact_attention(q,k,k,1,cache=c,key=(15,0))
        c.abort();self.assertEqual(c.position,0)

if __name__=='__main__':unittest.main()
