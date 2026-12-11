"""EL03 preactivation: freeze the exact inherited bridge, not its gradients to input.
No actual checkpoint selection, data access, GPU admission or optimizer continuation.
"""
import torch
from matched_loop import WindowAdapter


def freeze_bridge(state, *, device='cpu'):
    """Consume validated read_bridge output; retain original recurrence implementation."""
    shapes = {'A': (4, 2048), 'B': (2048, 4), 'g': (2048,), 'b': ()}
    if not isinstance(state, dict) or set(state) != set(shapes):
        raise ValueError('bridge keys')
    for key, shape in shapes.items():
        x = state[key]
        if (type(x) is not torch.Tensor or x.device.type != 'cpu'
                or x.layout != torch.strided or x.dtype != torch.float32
                or tuple(x.shape) != shape or not bool(torch.isfinite(x).all())):
            raise ValueError('invalid bridge tensor: ' + key)
    # WindowAdapter initializes random weights before strict replacement; preserve CPU RNG.
    with torch.random.fork_rng(devices=[]):
        bridge = WindowAdapter(width=2048, rank=4)
    bridge.load_state_dict(state, strict=True)
    bridge.requires_grad_(False).eval()
    return bridge.to(device=device)


def paired_window(window, model, x, bridge, *, observe_control=None, observe_candidate=None):
    """Same physical model, bridge, visits and inputs; toggle only specialization.
    Control uses no_grad; candidate remains differentiable. Not a comparison against
    single-pass or the separate nonrecurrent matched controls from L01.
    """
    if type(bridge) is not WindowAdapter or bridge.training or any(p.requires_grad for p in bridge.parameters()):
        raise ValueError('exact frozen bridge required')
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError('frozen physical model required')
    with torch.no_grad():
        control = window(model, x, repeat=True, specialize=False, bridge=bridge, observe=observe_control)
    candidate = window(model, x, repeat=True, specialize=True, bridge=bridge, observe=observe_candidate)
    return control, candidate


def _self_test():
    import unittest
    from torch import nn

    class FixtureWindow(nn.Module):
        def __init__(self):
            super().__init__()
            self.delta = nn.Parameter(torch.zeros(()))
            self.calls = []
        def forward(self, model, x, *, repeat, specialize, bridge, observe):
            self.calls.append((id(model), id(x), id(bridge), repeat, specialize))
            u = x * 1.1
            def visit(z, j):
                if observe is not None:
                    observe(j)
                return z * 1.2 + (self.delta if specialize else 0)
            return bridge.branch(x, u, visit, 'sequential_shared_block', repeat)[0]

    class Tests(unittest.TestCase):
        def setUp(self):
            torch.manual_seed(9)
            self.original = WindowAdapter()
            with torch.no_grad():
                self.original.b.fill_(.3)
            self.state = {k: v.detach().clone() for k, v in self.original.state_dict().items()}
            self.x = torch.randn(1, 2, 2048)
        def test_strict_copy_and_rng(self):
            rng = torch.random.get_rng_state().clone()
            b = freeze_bridge(self.state)
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            self.assertFalse(b.training)
            for k, p in b.named_parameters():
                self.assertTrue(torch.equal(p, self.state[k]))
                self.assertFalse(p.requires_grad)
                self.assertNotEqual(p.data_ptr(), self.state[k].data_ptr())
        def test_original_parity(self):
            b = freeze_bridge(self.state)
            args = (self.x, self.x * 1.1, lambda z, j: z * 1.2, 'sequential_shared_block')
            self.assertTrue(torch.equal(b.branch(*args)[0], self.original.branch(*args)[0]))
        def test_pair_gradient_and_identity(self):
            b = freeze_bridge(self.state)
            w, m = FixtureWindow(), nn.Identity()
            before = {k: v.clone() for k, v in b.state_dict().items()}
            control_visits, candidate_visits = [], []
            c, y = paired_window(w, m, self.x, b, observe_control=control_visits.append, observe_candidate=candidate_visits.append)
            self.assertTrue(torch.equal(c, y))
            self.assertEqual(w.calls[0][:-1], w.calls[1][:-1])
            self.assertEqual((w.calls[0][-1], w.calls[1][-1]), (False, True))
            self.assertEqual(control_visits, candidate_visits)
            self.assertFalse(c.requires_grad)
            y.sum().backward()
            self.assertGreater(abs(w.delta.grad.item()), 0)
            self.assertTrue(all(p.grad is None for p in b.parameters()))
            with torch.no_grad():
                w.delta.add_(.1)
            c2, y2 = paired_window(w, m, self.x, b)
            self.assertTrue(torch.equal(c, c2))
            self.assertFalse(torch.equal(c2, y2))
            self.assertTrue(all(torch.equal(v, before[k]) for k, v in b.state_dict().items()))
        def test_reject_malformed_state(self):
            self.state['b'] = torch.tensor(float('nan'))
            with self.assertRaises(ValueError):
                freeze_bridge(self.state)
        def test_reject_unfrozen(self):
            with self.assertRaises(ValueError):
                paired_window(FixtureWindow(), nn.Identity(), self.x, self.original)
            with self.assertRaises(ValueError):
                paired_window(FixtureWindow(), nn.Linear(1, 1), self.x, freeze_bridge(self.state))

    return unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful()


if __name__ == '__main__':
    import sys
    if sys.argv[1:] != ['--self-test']:
        raise SystemExit('Only synthetic --self-test is exposed')
    raise SystemExit(0 if _self_test() else 1)
