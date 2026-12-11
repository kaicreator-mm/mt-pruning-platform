"""Full-prefix CPU integration of the matched nonrecurrent control."""
import unittest
import torch
from matched_loop import WindowAdapter, window_forward
from frozen_bridge import freeze_bridge
from loop_window import LoopWindow
from parallel_control import parallel_control
from test_bridge_window import Model


class Tests(unittest.TestCase):
    def check_window(self, w):
        torch.manual_seed(29)
        x = torch.randn(1, 2, 2048)
        model = Model(w)
        original = WindowAdapter()
        with torch.no_grad():
            original.b.fill_(.3)
        bridge = freeze_bridge({k: v.detach().clone() for k,v in original.state_dict().items()})
        a = LoopWindow(w, 'router')
        before = {n:(p.data_ptr(),p._version) for n,p in model.named_buffers()}
        bstate = {n:p.detach().clone() for n,p in bridge.named_parameters()}
        pobs, robs = [], []
        p = parallel_control(a, model, x, bridge, observe=lambda l,v,k,*t:pobs.append((l,v,k)))
        r = a(model, x, bridge=bridge, observe=lambda l,v,k,*t:robs.append((l,v,k)))
        trace = {}
        ref = window_forward(model, x, original,
                             dict(window=w, mode='parallel_nonrecurrent_branch'), observe=trace)
        self.assertTrue(torch.equal(p, ref))
        self.assertFalse(torch.equal(p,r))
        self.assertEqual(trace['block_calls'], a.schedule(True))
        expected = [(l,v,k) for l,v in a.schedule(True) if w[0]<=l<=w[1] for k in ('kv','route')]
        self.assertEqual(pobs, expected)
        self.assertEqual(robs, expected)
        self.assertEqual(sum(t.numel() for t in a.parameters()),8448*(w[1]-w[0]+1))
        p[:,:,0].square().mean().backward()
        self.assertTrue(all(torch.isfinite(b.router.B.grad).all() and b.router.B.grad.norm()>0
                            for b in a.adapters.values()))
        self.assertTrue(all(t.grad is None for t in bridge.parameters()))
        torch.optim.SGD(a.parameters(),lr=.01).step()
        with torch.no_grad():
            p2 = parallel_control(a,model,x,bridge)
            off = parallel_control(a,model,x,bridge,specialize=False)
            self.assertFalse(torch.equal(p,p2))
            self.assertTrue(torch.equal(p,off))
            prefix = parallel_control(a,model,x[:,:1],bridge)
            torch.testing.assert_close(p2[:,:1],prefix,atol=2e-4,rtol=2e-4)
        self.assertEqual(before,{n:(p.data_ptr(),p._version) for n,p in model.named_buffers()})
        self.assertTrue(all(torch.equal(t,bstate[n]) for n,t in bridge.named_parameters()))

    def test_l3(self):
        self.check_window((3,3))

    def test_l15_18(self):
        self.check_window((15,18))


if __name__ == '__main__':
    unittest.main()
