import unittest
import torch
from torch import nn
from matched_loop import WindowAdapter
from parallel_control import parallel_control, _ParallelBridge


class Fixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.delta = nn.Parameter(torch.tensor(0.1))
        self.calls = []

    def forward(self, model, x, *, repeat, specialize, observe, bridge):
        self.calls.append((id(model), id(x), repeat, specialize))
        u = x * 1.1
        def visit(z, j):
            if observe is not None:
                observe(j, z.detach().clone())
            return z * 1.2 + (self.delta if specialize else 0)
        return bridge.branch(x, u, visit, 'sequential_shared_block', repeat)[0]


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.b = WindowAdapter().requires_grad_(False).eval()
        with torch.no_grad():
            self.b.b.fill_(0.3)
        self.x = torch.randn(1, 2, 2048)

    def test_reference(self):
        w, m = Fixture(), nn.Identity()
        a, b = [], []
        y = parallel_control(w, m, self.x, self.b, observe=lambda j,z:a.append((j,z)))
        r = w(m, self.x, repeat=True, specialize=True, observe=lambda j,z:b.append((j,z)), bridge=self.b)
        ref, _ = self.b.branch(self.x, self.x*1.1, lambda z,j:z*1.2+w.delta, 'parallel_nonrecurrent_branch')
        self.assertTrue(torch.equal(y, ref))
        self.assertFalse(torch.equal(y, r))
        self.assertEqual(w.calls[0], w.calls[1])
        self.assertEqual([j for j,z in a], [j for j,z in b])
        self.assertFalse(torch.equal(a[0][1], b[0][1]))
        y.sum().backward()
        self.assertGreater(abs(w.delta.grad.item()), 0)
        self.assertTrue(all(p.grad is None for p in self.b.parameters()))

    def test_independence(self):
        inputs=[]
        p=_ParallelBridge(self.b)
        for scale in (1.1, 1.7):
            p.branch(self.x, self.x*scale, lambda z,j:(inputs.append(z.detach().clone()) or z), 'sequential_shared_block')
        self.assertTrue(torch.equal(*inputs))

    def test_rejections(self):
        with self.assertRaises(ValueError):
            _ParallelBridge(WindowAdapter())
        p=_ParallelBridge(self.b)
        with self.assertRaises(ValueError):
            p.branch(self.x,self.x,lambda z,j:z,'sequential_shared_block',False)
        with self.assertRaises(ValueError):
            parallel_control(Fixture(),nn.Identity(),self.x,self.b,specialize=1)


if __name__ == '__main__':
    unittest.main()
