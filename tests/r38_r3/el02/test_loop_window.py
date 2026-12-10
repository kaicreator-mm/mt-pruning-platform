import unittest
import torch
from torch import nn
from test_visit_attention import Base as AttentionBase,Norm
from test_visit_router import Base as MoEBase
from expert_tied_block import ExpertTiedBlock
from loop_window import LoopWindow

class Block(AttentionBase):
    def __init__(self):
        super().__init__();self.n2=Norm(2048);self.mlp=MoEBase()
    def forward(self,x):
        z=super().forward(x);return z+self.mlp(self.n2(z))

class Model(nn.Module):
    def __init__(self,window):
        super().__init__();lo,hi=window;self.blocks=nn.ModuleList(Block() if lo<=i<=hi else nn.Identity() for i in range(48));self.norm=nn.Identity()

class Tests(unittest.TestCase):
    def test_observed_all_axes_both_visits(self):
        torch.manual_seed(23);b=Block();x=torch.randn(1,3,2048);ref=b(x)
        for axis in ('control','router','attention','combined'):
            a=ExpertTiedBlock(axis)
            for visit,enabled in ((0,True),(1,True),(1,False)):
                seen=[];y=a(b,x,visit=visit,enabled=enabled,observe_kv=lambda v,*p:seen.append(('kv',v,p)),observe_route=lambda v,*p:seen.append(('route',v,p)))
                self.assertTrue(torch.equal(y,ref));self.assertEqual([(k,v) for k,v,_ in seen],[('kv',visit),('route',visit)])
                self.assertEqual(seen[0][2][0].shape,(1,4,3,128));self.assertEqual(seen[1][2][0].shape,(3,8))
    def test_four_layer_window_order_and_parity(self):
        torch.manual_seed(4);m=Model((15,18));w=LoopWindow((15,18),'router');x=torch.randn(1,2,2048)*.1
        seen=[];out=w(m,x,observe=lambda l,v,k,*p:seen.append((l,v,k,p)))
        self.assertEqual([(l,v,k) for l,v,k,_ in seen],[(l,v,k) for v in (0,1) for l in range(15,19) for k in ('kv','route')]);self.assertEqual(len(w.schedule()),52)
        ref=x
        for i,v in w.schedule():ref=m.blocks[i](ref)
        self.assertTrue(torch.equal(out,ref));self.assertTrue(torch.equal(out,w(m,x,specialize=False)))
        single=x
        for b in m.blocks:single=b(single)
        self.assertTrue(torch.equal(single,w(m,x,repeat=False)));self.assertEqual(len(w.schedule(False)),48)
        self.assertEqual(sum(p.numel() for p in w.parameters()),4*8448)
        self.assertEqual(len({m.blocks[i].mlp.gate.packed.data_ptr() for i in range(15,19)}),4)
    def test_single_layer_trained_stage_and_prefix(self):
        torch.manual_seed(7);m=Model((3,3));w=LoopWindow((3,3),'combined');x=torch.randn(1,3,2048)*.1
        ptr={n:b.data_ptr() for n,b in m.named_buffers()};versions={n:b._version for n,b in m.named_buffers()}
        baseline=w(m,x,specialize=False).detach();opt=torch.optim.SGD(w.parameters(),lr=.0001);y=w(m,x);y.square().mean().backward();opt.step()
        self.assertFalse(torch.equal(baseline,w(m,x)));self.assertTrue(torch.equal(baseline,w(m,x,specialize=False)));self.assertEqual(ptr,{n:b.data_ptr() for n,b in m.named_buffers()});self.assertEqual(versions,{n:b._version for n,b in m.named_buffers()})
        with torch.no_grad():torch.testing.assert_close(w(m,x)[:,:2],w(m,x[:,:2]),rtol=3e-5,atol=3e-5)
    def test_reject_invalid_geometry(self):
        with self.assertRaises(ValueError):LoopWindow((1,2),'control')
        m=Model((3,3));w=LoopWindow((3,3),'control');m.blocks[4]=m.blocks[3]
        with self.assertRaises(ValueError):w(m,torch.zeros(1,2,2048))

if __name__=='__main__':unittest.main()
