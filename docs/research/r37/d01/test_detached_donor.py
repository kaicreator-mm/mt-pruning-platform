import unittest
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from detached_donor import NumpyDonor, Withdrawal, add_detached_donor, payload_bound

class TestDonor(unittest.TestCase):
    def setUp(self):
        self.calls=[]
        self.router=np.array([[0.,0.],[1.,0.],[-1.,0.],[0.,1.]],np.float32)
        self.bias=np.array([1.,0.,0.,-1.],np.float32)
        def load(e):
            self.calls.append(e)
            a=np.eye(2,dtype=np.float32)
            return a,a,a*(e+1)
        self.provider=NumpyDonor(self.router,self.bias,[0,3],load,top=2,chunk=1)
    def test_original_weights_no_renorm(self):
        x=np.array([[2.,1.],[-2.,1.]],np.float32)
        z=self.provider(x)
        p=1/(1+np.exp(-x@self.router.T))
        e=np.array([1,2]);w=2.826*p[np.arange(2),e]/(.5+p[np.arange(2),e])
        exp=(x/(1+np.exp(-x)))*x*(e+1)[:,None]*w[:,None]
        np.testing.assert_allclose(z,exp,rtol=1e-6,atol=1e-6)
        self.assertEqual(self.calls,[1,2])
    def test_current_state_recompute(self):
        h=torch.tensor([[2.,1.]],requires_grad=True)
        s=h*2
        a=add_detached_donor(s,h,self.provider,.5)
        h2=torch.tensor([[-2.,1.]],requires_grad=True)
        b=add_detached_donor(h2*2,h2,self.provider,.5)
        self.assertEqual(self.calls,[1,2]);self.assertFalse(torch.equal(a-s,b-h2*2))
    def test_detached_gradient(self):
        h=torch.tensor([[2.,1.]],requires_grad=True)
        y=add_detached_donor(h*2,h,self.provider,.5)
        y.sum().backward();torch.testing.assert_close(h.grad,torch.full_like(h,2))
    def test_zero_identity(self):
        h=torch.ones(1,2,requires_grad=True);s=h*2
        y=add_detached_donor(s,h,self.provider,0)
        self.assertIs(y,s);self.assertEqual(self.calls,[])
        y.sum().backward();torch.testing.assert_close(h.grad,torch.full_like(h,2))
    def test_checkpoint_recompute(self):
        h=torch.tensor([[2.,1.]],requires_grad=True)
        alpha=Withdrawal(4).at(0)
        def step(x):return add_detached_donor(x*2,x,self.provider,alpha)
        y=checkpoint(step,h,use_reentrant=True);y.sum().backward()
        self.assertEqual(self.calls,[1,1]);torch.testing.assert_close(h.grad,torch.full_like(h,2))
    def test_schedule(self):
        for n in range(4,65):
            w=Withdrawal(n);a=[w.at(i) for i in range(n)]
            self.assertGreaterEqual(sum(x==0 for x in a)*4,n)
            self.assertTrue(all(x>=y for x,y in zip(a,a[1:])))
        self.assertEqual(payload_bound()['per_expert_token_mac'],4718592)
    def test_invalid(self):
        with self.assertRaises(ValueError):self.provider(np.array([[float('nan'),0.]]))
        with self.assertRaises(ValueError):add_detached_donor(torch.ones(1,2),torch.ones(1,2),self.provider,.6)

if __name__=='__main__':unittest.main(verbosity=2)
