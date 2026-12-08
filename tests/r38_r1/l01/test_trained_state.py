import unittest,torch
from mtpruning.r38_r1.loop.trained_state import TrainedLoopState
class Loop(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(127);self.m=TrainedLoopState(8,4);self.h=torch.randn(1,7,8);self.calls=[]
 def visit(self,x,i):
  self.calls.append(i);return x+torch.tanh(x)
 def test_disabled(self):
  u=self.m(self.h,self.visit,enabled=False);self.assertEqual(self.calls,[0]);self.assertTrue(torch.equal(u,self.h+torch.tanh(self.h)))
 def test_enabled_zero_gate(self):
  u=self.m(self.h,self.visit,enabled=True);self.assertEqual(self.calls,[0,1]);self.assertTrue(torch.equal(u,self.h+torch.tanh(self.h)))
 def test_gradient_order(self):
  opt=torch.optim.SGD(self.m.parameters(),lr=.1)
  a=self.m(self.h,self.visit,enabled=True);a.square().mean().backward()
  self.assertGreater(float(self.m.g.grad.norm()+self.m.b.grad.abs()),0)
  self.assertEqual(float(self.m.A.grad.norm()+self.m.B.grad.norm()),0)
  opt.step();opt.zero_grad()
  self.m(self.h,self.visit,enabled=True).square().mean().backward()
  self.assertGreater(float(self.m.A.grad.norm()+self.m.B.grad.norm()),0)
 def test_full_prefix_causality_when_visits_causal(self):
  # This proves only compositional causality of the reference recurrence.
  # Does not establish native incremental cache behavior.
  def f(x,i):return x+x.cumsum(dim=1)
  with torch.no_grad():self.m.b.fill_(.25)
  a=self.m(self.h,f,enabled=True);b=self.m(self.h[:,:4],f,enabled=True)
  self.assertTrue(torch.allclose(a[:,:4],b,rtol=1e-6,atol=1e-6))
if __name__=='__main__':unittest.main()
