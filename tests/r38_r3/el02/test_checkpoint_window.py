import unittest
import torch
from test_cached_generation import Model
from loop_window import LoopWindow
from matched_loop import WindowAdapter

class CheckpointTests(unittest.TestCase):
    def test_checkpoint_gradient_parity(self):
        for window in ((3,3),(15,18)):
            torch.manual_seed(101)
            m=Model(torch.float32);w=LoopWindow(window,'router');b=WindowAdapter()
            with torch.no_grad():b.b.fill_(.2)
            b.requires_grad_(False).eval()
            x=m.emb[[1,2,3]].unsqueeze(0)
            before={n:(t.data_ptr(),t._version) for n,t in m.named_buffers()}
            y=w(m,x,bridge=b);y.square().mean().backward()
            grads={n:p.grad.clone() for n,p in w.named_parameters()}
            w.zero_grad(set_to_none=True)
            z=w(m,x,bridge=b,checkpoint_grad=True);z.square().mean().backward()
            torch.testing.assert_close(y,z,atol=0,rtol=0)
            for n,p in w.named_parameters():
                torch.testing.assert_close(p.grad,grads[n],atol=1e-8,rtol=1e-5)
                self.assertTrue(torch.isfinite(p.grad).all())
            self.assertTrue(all(a.router.B.grad.norm()>0 for a in w.adapters.values()))
            self.assertTrue(all(p.grad is None for p in b.parameters()))
            self.assertEqual(before,{n:(t.data_ptr(),t._version) for n,t in m.named_buffers()})
            with self.assertRaisesRegex(ValueError,'checkpoint gradient policy'):
                w(m,x,bridge=b,checkpoint_grad=True,observe=lambda *args:None)
    def test_reject_no_grad_checkpoint(self):
        m=Model(torch.float32);w=LoopWindow((3,3),'router')
        with torch.no_grad(),self.assertRaisesRegex(ValueError,'checkpoint gradient policy'):
            w(m,m.emb[[1,2]].unsqueeze(0),checkpoint_grad=True)
