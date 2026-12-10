import unittest
import torch
from logical_kv import LogicalKV

def forward(x, cache):
    # Two shared synthetic attention blocks. Visit-specific inputs are causal.
    p=cache.position
    cache.begin(p,x.shape[-2])
    h=x
    try:
        for layer,visit in cache.keys:
            q=h*(.7+layer*.1)
            k=h*(.3+layer*.2)
            v=h*(.5+layer*.1)
            kk,vv=cache.append((layer,visit),k,v)
            mask=torch.arange(kk.shape[-2])[None,:]<=torch.arange(p,p+h.shape[-2])[:,None]
            score=(q@kk.transpose(-2,-1))/h.shape[-1]**.5
            h=h+torch.softmax(score.masked_fill(~mask,-torch.inf),-1)@vv
        cache.commit()
        return h
    except BaseException:
        cache.abort()
        raise

class Tests(unittest.TestCase):
    def test_chunk_parity(self):
        x=torch.randn(1,2,9,8,generator=torch.Generator().manual_seed(7))*.2
        for n in (2,3,4):
            full=forward(x,LogicalKV((3,4),n,9))
            for sizes in ((1,)*9,(2,3,4),(4,5)):
                c=LogicalKV((3,4),n,9);out=[];i=0
                for s in sizes:out.append(forward(x[:,:,i:i+s],c));i+=s
                actual=torch.cat(out,dim=-2)
                torch.testing.assert_close(actual,full,atol=1e-6,rtol=1e-5)
                self.assertEqual(c.position,9)
                self.assertEqual(c.payload_bytes,2*2*n*1*2*9*8*4)
                print('visits',n,'chunks',sizes,'max_abs',float((actual-full).abs().max()),'payload_bytes',c.payload_bytes)
    def test_isolation(self):
        c=LogicalKV((3,),2,3);c.begin(0,1);x=torch.ones(1,1,1,2);a,_=c.append((3,0),x,x);a.zero_();c.append((3,1),2*x,2*x);c.commit();c.begin(1,1);a,_=c.append((3,0),x,x);b,_=c.append((3,1),x,x);self.assertTrue(torch.equal(a[...,0,:],x[...,0,:]));self.assertTrue(torch.equal(b[...,0,:],2*x[...,0,:]));c.commit()
    def test_atomic_abort(self):
        c=LogicalKV((3,),2,3);x=torch.ones(1,1,1,2);c.begin(0,1);c.append((3,0),x,x)
        with self.assertRaises(ValueError):c.commit()
        c.abort();self.assertEqual(c.position,0);self.assertEqual(c.payload_bytes,0);c.begin(0,1);c.append((3,0),x,x);c.append((3,1),x,x);c.commit();before=c.payload_bytes;c.begin(1,1);c.append((3,0),x,x);c.abort();self.assertEqual(c.position,1);self.assertEqual(c.payload_bytes,before)
    def test_fail_closed(self):
        c=LogicalKV((3,),2,2);x=torch.ones(1,1,1,2)
        for pos,n in ((1,1),(0,0),(0,3)):
            with self.assertRaises(ValueError):c.begin(pos,n)
        c.begin(0,1)
        for key,k,v in (((3,2),x,x),((3,0),x,x.double()),((3,0),x*float('nan'),x)):
            with self.assertRaises(ValueError):c.append(key,k,v)
        c.append((3,0),x,x)
        with self.assertRaises(ValueError):c.append((3,0),x,x)
        c.append((3,1),x,x);c.commit();c.begin(1,1)
        with self.assertRaises(ValueError):c.append((3,0),x.double(),x.double())
        c.abort()

if __name__=='__main__':unittest.main()
