import unittest,torch
from r33_d03_fact_train import teacher_partition,partition_kl,loss_terms
class T(unittest.TestCase):
 def test_identity_and_tail(self):
  torch.manual_seed(127);z=torch.randn(3,40);ix,p=teacher_partition(z,4)
  self.assertTrue(torch.allclose(partition_kl(z,ix,p),torch.zeros(3),atol=1e-6))
  q=z.clone();q[0,ix[0,0]]+=2
  self.assertGreater(float(partition_kl(q,ix,p)[0]),0)
 def test_matched_replay_and_gradient(self):
  z=torch.randn(4,40,requires_grad=True);ix,p=teacher_partition(z.detach(),4);t=torch.tensor([1,2,3,4]);m=torch.tensor([True,False,True,False])
  a=loss_terms(z,t,ix,p,m,'replay','ce')[0];b=loss_terms(z,t,ix,p,m,'replay','fact')[0];self.assertTrue(torch.equal(a,b))
  a=loss_terms(z,t,ix,p,m,'fit','ce')[0];b=loss_terms(z,t,ix,p,m,'fit','fact')[0]
  b.backward();self.assertTrue(torch.isfinite(z.grad).all());self.assertGreater(float(z.grad.abs().sum()),0)
if __name__=='__main__':unittest.main()
