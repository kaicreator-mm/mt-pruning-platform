"""The routed-token count of B02 on toy tensors: a mechanism check, not a measurement."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r7', 'scripts/r38_r7/b02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import b02_worker  # sets up the pinned R5/R6.1 module paths; torch-free at import

try:
    import torch
except ImportError:
    torch = None

import b02_schedule as schedule
import routed_tokens


def toy_mlp(seed=0, experts=10, width=16, hidden=8):
    g = torch.Generator().manual_seed(seed)
    bank = lambda a, b: SimpleNamespace(packed=torch.randn(experts, a, b, generator=g) * 0.2, kind='q')
    return SimpleNamespace(router=torch.randn(experts, width, generator=g) * 0.5,
                           bias=torch.zeros(experts), gate=bank(hidden, width), up=bank(hidden, width),
                           down=bank(width, hidden), shared=torch.nn.Linear(width, width, bias=False))


class RoutedTokenRecordTests(unittest.TestCase):
    def test_batch_and_lease(self):
        args = routed_tokens.build_parser().parse_args(
            ['controller', '--source-commit', 'c', '--phase', 'routed-tokens', '--version', '1'])
        self.assertEqual(routed_tokens.resolve_batch(args), 'r38-r7-b02-routed-tokens-v1')
        self.assertEqual(routed_tokens.forward(args),
                         ['--phase', 'routed-tokens', '--version', '1', '--dataset-version', '1',
                          '--profile-version', '3'])
        args.grouped = True
        args.version, args.profile_version = 2, 4
        self.assertEqual(routed_tokens.forward(args)[-3:], ['--profile-version', '4', '--grouped'])
        self.assertEqual(routed_tokens.LEASE, (45, 2400))


@unittest.skipUnless(torch is not None, 'torch not installed')
class RoutedTokenTests(unittest.TestCase):
    def test_hits_count_every_selected_position(self):
        ids = torch.tensor([[0, 1], [1, 2], [0, 0]])
        self.assertEqual(routed_tokens.hits(ids, 4), {0: 3, 1: 2, 2: 1})
        self.assertEqual(routed_tokens.hits(ids[1:], 4), {0: 2, 1: 1, 2: 1})
        table = {0: 5}
        routed_tokens.add(table, routed_tokens.hits(ids, 4))
        routed_tokens.add(table, {2: 1})
        self.assertEqual(table, {0: 8, 1: 2, 2: 2})

    def test_the_counted_routing_is_the_routing_of_the_moe(self):
        import expert_adapters
        import fast_moe
        mlp, x = toy_mlp(), torch.randn(3, 5, 16)
        ids = routed_tokens.routed(mlp, x, expert_adapters.TOP_K)
        self.assertEqual(tuple(ids.shape), (15, 8))
        count = routed_tokens.hits(ids, 10)
        mass = expert_adapters.routing_mass(mlp, x)
        # the experts that receive routing weight are exactly the experts that were selected
        self.assertEqual(sorted(count), sorted(mass))
        self.assertEqual(sum(count.values()), 15 * 8)
        self.assertTrue(all(count[e] > 0 for e in mass))
        # a bias moves the selection and the count follows
        moved = SimpleNamespace(**dict(vars(mlp), bias=torch.linspace(4.0, -4.0, 10)))
        self.assertEqual(set(routed_tokens.hits(routed_tokens.routed(moved, x, 8), 10)),
                         set(expert_adapters.routing_mass(moved, x)))
        self.assertNotEqual(routed_tokens.routed(moved, x, 8).sum(), int(ids.sum()))
        self.assertEqual(schedule.select_experts({str(l): mass for l in schedule.LAYERS}),
                         {str(l): [int(e) for e in sorted(mass, key=lambda e: (-mass[e], e))[:2]]
                          for l in schedule.LAYERS})
        self.assertEqual(fast_moe.TOP_K, expert_adapters.TOP_K)


if __name__ == '__main__':
    unittest.main()
