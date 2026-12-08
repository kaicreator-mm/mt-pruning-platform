import pathlib,sys,unittest,torch
R=pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0,str(R/'scripts/r38_r1/n02'))
from support_lookup import Support,signature
from mtpruning.r38_r1.engram.memory import EngramLite
class Memory(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(127);self.m=EngramLite();self.h=torch.randn(1,5,2048)
  self.s=Support([(g,[3,4,5,6,7,8]) for g in ('a','b','c')],{})
  r=self.s.sequence([3,4,5,6,7],'a')
  self.lookup=lambda:(torch.tensor([[a[0] for a in r]]),torch.tensor([[a[1] for a in r]],dtype=torch.bool))
 def test_disabled_zero_and_candidate(self):
  def forbidden():raise AssertionError('off lookup')
  self.assertIs(self.m(self.h,forbidden,enabled=False),self.h)
  self.assertGreater(float(self.m.candidate(self.h,self.lookup).norm()),0)
  self.assertTrue(torch.equal(self.m(self.h,self.lookup,enabled=True),self.h))
 def test_rejection_and_prefix(self):
  self.assertEqual(self.s.at([99,100])[1],[False]*4)
  self.assertEqual(self.s.at([3])[1],[False]*4)
  self.assertEqual(self.s.sequence([3,4,5,6])[:3],self.s.sequence([3,4,5,99])[:3])
  t=Support([('a',[3,4,5,6])],{})
  self.assertEqual(t.at([3,4,5])[1],[False]*4)
  t=self.s;t.buckets[2][signature(2,('T:4','T:5'))].add(('T:9','T:9'))
  self.assertEqual(t.at([3,4,5])[1][:2],[False,False])
 def test_first_gate_then_table(self):
  opt=torch.optim.SGD(self.m.parameters(),lr=.1)
  for step in range(2):
   opt.zero_grad();old=self.m.table.weight.detach().clone()
   self.m(self.h,self.lookup,enabled=True).square().mean().backward()
   self.assertGreater(float(self.m.g.grad.norm()+self.m.b.grad.abs()),0)
   grad=float(self.m.table.weight.grad.norm())
   opt.step()
   if not step:self.assertEqual(grad,0);self.assertTrue(torch.equal(old,self.m.table.weight))
   else:self.assertGreater(grad,0);self.assertFalse(torch.equal(old,self.m.table.weight))
 def test_no_memory_control_after_training(self):
  with torch.no_grad():self.m.b.fill_(1)
  def reject():return torch.zeros(1,5,4,dtype=torch.long),torch.zeros(1,5,4,dtype=torch.bool)
  self.assertTrue(torch.equal(self.m(self.h,reject,enabled=True),self.h))
 def test_layout(self):
  self.assertEqual(self.m.table.weight.numel(),2621440)
  self.assertEqual(self.m.asset_bytes()['table_fp16'],5242880)
if __name__=='__main__':unittest.main()
