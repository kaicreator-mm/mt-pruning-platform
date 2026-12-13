import unittest,torch
from torch import nn
from torch.nn import functional as F
from response_ce import response_ce

class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.h=torch.randn(1,9,16)
        self.ids=torch.tensor([0,1,2,3,4,5,6,7,8])
        self.head=nn.Linear(16,10,bias=False).requires_grad_(False)
    def test_exact_alignment(self):
        l=response_ce(self.h,self.ids,3,self.head,chunk=2)
        expected=F.cross_entropy(self.head(self.h[:,2:-1]).reshape(-1,10),self.ids[3:])
        torch.testing.assert_close(l,expected)
    def test_prompt_ignored(self):
        h=self.h.clone();h[:,:2]+=100;h[:,-1]+=100
        torch.testing.assert_close(response_ce(h,self.ids,3,self.head),response_ce(self.h,self.ids,3,self.head))
    def test_checkpoint_gradient(self):
        a=self.h.clone().requires_grad_();b=self.h.clone().requires_grad_()
        x=response_ce(a,self.ids,3,self.head,chunk=2);y=response_ce(b,self.ids,3,self.head,chunk=2,training=True)
        x.backward();y.backward();torch.testing.assert_close(x,y);torch.testing.assert_close(a.grad,b.grad)
    def test_optimizer_smoke(self):
        a=nn.Linear(16,16,bias=False);nn.init.zeros_(a.weight)
        opt=torch.optim.SGD(a.parameters(),lr=.1);frozen=self.head.weight.detach().clone()
        def loss():return response_ce(self.h+a(self.h),self.ids,3,self.head,chunk=2,training=True)
        initial=float(loss().detach())
        for _ in range(4):
            opt.zero_grad();l=loss();l.backward();self.assertTrue(torch.isfinite(a.weight.grad).all());opt.step()
        self.assertLess(float(loss().detach()),initial);self.assertTrue(torch.equal(frozen,self.head.weight));self.assertIsNone(self.head.weight.grad)
    def test_bad_span(self):
        for n in (0,9):self.assertRaises(ValueError,response_ce,self.h,self.ids,n,self.head)
    def test_bad_shape(self):self.assertRaises(ValueError,response_ce,self.h[:,:-1],self.ids,3,self.head)
    def test_nonfinite(self):self.assertRaises(ValueError,response_ce,self.h,self.ids,3,lambda h:self.head(h)*float('nan'))
if __name__=='__main__':unittest.main()
