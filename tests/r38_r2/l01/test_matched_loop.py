import sys,unittest
from pathlib import Path
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts/r38_r2/l01'))
from matched_loop import WindowAdapter,window_forward
class Fixture(nn.Module):
 def __init__(self):
  super().__init__();self.blocks=nn.ModuleList([nn.Linear(8,8,bias=False) for _ in range(48)])
  for m in self.blocks:
   with torch.no_grad():m.weight.copy_(torch.eye(8)*.99+torch.ones(8,8)*.001)
  self.norm=nn.Identity()
  self.requires_grad_(False)
class TestLoop(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(127);self.m=Fixture();self.x=torch.randn(1,6,8)
 def test_window_matched_and_identity(self):
  for window in ([3,3],[15,18]):
   ref={};base=window_forward(self.m,self.x,None,{'window':None},observe=ref)
   for mode in ('sequential_shared_block','parallel_nonrecurrent_branch','parameter_only_nonrecurrent_residual'):
    a=WindowAdapter(8,4);arm=dict(window=window,mode=mode);on={};off={}
    y=window_forward(self.m,self.x,a,arm,observe=on)
    z=window_forward(self.m,self.x,a,arm,enabled=False,observe=off)
    self.assertTrue(torch.equal(y,base));self.assertTrue(torch.equal(z,base))
    self.assertEqual(off['block_calls'],ref['block_calls'])
    extra=0 if mode=='parameter_only_nonrecurrent_residual' else window[1]-window[0]+1
    self.assertEqual(len(on['block_calls']),48+extra)
    self.assertGreater(on['candidate_delta_norm'],0)
    self.assertEqual(sum(p.numel() for p in a.parameters()),73)
 def test_parallel_independence(self):
  a=WindowAdapter(8,4);h=self.x;u=h+.2;calls=[]
  def v(x,i):calls.append(x.detach().clone());return x*.9
  for z in (u,u+.5):a.branch(h,z,v,'parallel_nonrecurrent_branch')
  self.assertTrue(torch.equal(*calls))
  calls.clear()
  for z in (u,u+.5):a.branch(h,z,v,'sequential_shared_block')
  self.assertFalse(torch.equal(*calls))
 def test_gradients(self):
  for mode in ('sequential_shared_block','parallel_nonrecurrent_branch','parameter_only_nonrecurrent_residual'):
   a=WindowAdapter(8,4);opt=torch.optim.AdamW(a.parameters(),lr=.01,weight_decay=0)
   arm=dict(window=[3,3],mode=mode)
   for j in range(2):
    opt.zero_grad(set_to_none=True);y=window_forward(self.m,self.x,a,arm,grad=True);y.square().mean().backward()
    self.assertGreater(float(a.g.grad.norm()+a.b.grad.abs()),0)
    if j==0:self.assertEqual(float(a.A.grad.norm()+a.B.grad.norm()),0)
    else:self.assertGreater(float(a.A.grad.norm()*a.B.grad.norm()),0)
    opt.step()
   self.assertTrue(all(p.grad is None for p in self.m.parameters()))
if __name__=='__main__':unittest.main()
