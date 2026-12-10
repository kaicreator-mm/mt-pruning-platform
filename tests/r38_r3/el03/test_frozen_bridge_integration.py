"""Synthetic CPU integration, not real-model EL03 admission."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import torch
from bridge_checkpoint import read_bridge
from frozen_bridge import freeze_bridge, paired_window
from loop_window import LoopWindow
from matched_loop import WindowAdapter, window_forward
from test_bridge_window import Model


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.x = torch.randn(1, 2, 2048)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = Path(self.tmp.name) / 'bridge.pt'
        self.original = WindowAdapter()
        with torch.no_grad():
            self.original.b.fill_(.3)
        torch.save(dict(plan_sha256='a'*64, arm='fixture', update=22,
                        adapter=self.original.state_dict(), optimizer={}), p)
        self.bridge = freeze_bridge(read_bridge(p, sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                                                plan_sha256='a'*64, arm='fixture'))

    def check_window(self, w):
        m = Model(w)
        a = LoopWindow(w, 'router')
        before = {n: (p.data_ptr(), p._version) for n, p in m.named_buffers()}
        bridge_before = {n: p.detach().clone() for n, p in self.bridge.named_parameters()}
        co, ca = [], []
        c, y = paired_window(a, m, self.x, self.bridge,
                             observe_control=lambda l,v,k,*p: co.append((l,v,k)),
                             observe_candidate=lambda l,v,k,*p: ca.append((l,v,k)))
        ref = window_forward(m, self.x, self.original,
                             dict(window=w, mode='sequential_shared_block'))
        self.assertTrue(torch.equal(c, ref))
        self.assertTrue(torch.equal(c, y))
        self.assertEqual(co, ca)
        self.assertEqual(set(co), {(l,v,k) for l in range(w[0],w[1]+1)
                                   for v in (0,1) for k in ('kv','route')})
        self.assertEqual(len(co), len(set(co)))
        y[:,:,0].square().mean().backward()
        self.assertTrue(all(p.router.B.grad.norm() > 0 for p in a.adapters.values()))
        self.assertTrue(all(p.grad is None for p in self.bridge.parameters()))
        torch.optim.SGD(a.parameters(), lr=.01).step()
        with torch.no_grad():
            c2, y2 = paired_window(a, m, self.x, self.bridge)
            self.assertTrue(torch.equal(c, c2))
            self.assertFalse(torch.equal(c2, y2))
        self.assertEqual(before, {n:(p.data_ptr(),p._version) for n,p in m.named_buffers()})
        self.assertTrue(all(torch.equal(p, bridge_before[n]) for n,p in self.bridge.named_parameters()))

    def test_l3(self):
        self.check_window((3,3))

    def test_l15_18(self):
        self.check_window((15,18))


if __name__ == '__main__':
    unittest.main()
