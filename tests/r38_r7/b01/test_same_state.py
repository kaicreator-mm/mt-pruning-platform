"""R38-R7 B01 same-state capture: registration, position choice, the pinned mask and the
decomposition of a toy MoE (a mechanism check, not a measurement)."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r7', 'scripts/r38_r7/b02', 'scripts/r38_r7/b01', 'scripts/r38_r7/a01',
           'scripts/r32-recovery', 'scripts/r38_r5/b01'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import same_state_worker as worker  # sets up the pinned module paths; torch-free at import

try:
    import torch
except ImportError:
    torch = None


class RegistrationTests(unittest.TestCase):
    def test_batch_lease_and_forwarding(self):
        args = worker.build_parser().parse_args(
            ['controller', '--source-commit', 'c', '--phase', 'same-state', '--version', '2', '--grouped'])
        self.assertEqual(worker.resolve_batch(args), 'r38-r7-b01-same-state-v2')
        self.assertEqual(worker.forward(args),
                         ['--phase', 'same-state', '--version', '2', '--dataset-version', '1', '--grouped'])
        self.assertEqual(worker.LEASE, (75, 4200))
        self.assertEqual((worker.LAYERS, worker.PER_ROW, worker.TOP_K), ((3, 8, 15, 31), (4, 4), 8))

    def test_positions_are_evenly_spaced_over_prompt_and_response(self):
        taken, flags = worker.positions({'ids': list(range(40)), 'start': 30})
        self.assertEqual(taken, [3, 11, 18, 26, 30, 32, 35, 37])
        self.assertEqual(flags, [False] * 4 + [True] * 4)
        # a short row keeps every position it has
        taken, flags = worker.positions({'ids': list(range(6)), 'start': 4})
        self.assertEqual((taken, flags), ([0, 1, 2, 3, 4], [False, False, False, True, True]))

    def test_mask_is_pinned_before_use(self):
        mask = {str(layer): list(range(layer, layer + 64)) for layer in worker.LAYERS}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'mask.json'
            path.write_text(json.dumps(mask), encoding='ascii')
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(worker.load_mask(path, sha)[31][:3], [31, 32, 33])
            with self.assertRaises(RuntimeError):                 # another pin
                worker.load_mask(path, '0' * 64)
            path.write_text(json.dumps({'kept': dict(mask, **{'3': list(range(63))})}), encoding='ascii')
            with self.assertRaises(RuntimeError):                 # a layer with 63 experts
                worker.load_mask(path, hashlib.sha256(path.read_bytes()).hexdigest())


@unittest.skipUnless(torch is not None, 'torch not installed')
class DecompositionTests(unittest.TestCase):
    def test_the_captured_parts_reproduce_the_pinned_moe(self):
        import fast_moe
        from i60_gguf_linear import decode
        g = torch.Generator().manual_seed(3)
        packed = lambda *shape: torch.randint(0, 24, shape, generator=g, dtype=torch.uint8)    # small, finite scales
        share = torch.randn(256, 256, generator=g)
        mlp = SimpleNamespace(                      # the decoder reads blocks of 256 weights
            router=torch.randn(6, 256, generator=g), bias=torch.zeros(6),
            gate=SimpleNamespace(packed=packed(6, 256, 144), kind='Q4_K'),
            up=SimpleNamespace(packed=packed(6, 256, 144), kind='Q4_K'),
            down=SimpleNamespace(packed=packed(6, 256, 210), kind='Q6_K'),
            shared=lambda v: (v.float() @ share.T).to(v.dtype))
        X = torch.randn(9, 256, generator=g).to(torch.float16)
        probability = torch.sigmoid(X.float() @ mlp.router.T)
        ids, weights = worker.routing(probability, mlp.bias, top_k=4)
        self.assertEqual((tuple(ids.shape), round(float(weights.sum(1).mean()), 3)), ((9, 4), 2.826))
        outputs = torch.stack([worker.expert(X, mlp.gate, mlp.up, mlp.down, e) for e in range(6)])
        pinned = fast_moe.grouped_moe(mlp, X, decode, top_k=4)
        self.assertTrue(bool(torch.isfinite(pinned).all()) and bool(torch.isfinite(outputs).all()))
        scale = pinned.float().abs().mean()

        def gap(value):
            return float((value.float() - pinned.float()).abs().mean() / scale)

        self.assertLess(gap(worker.combine(outputs, ids, weights).to(X.dtype) + mlp.shared(X)), 1e-3)
        self.assertGreater(gap(worker.combine(outputs, ids.roll(1, 1), weights).to(X.dtype) + mlp.shared(X)), 1e-2)
        # a packed bank outside a module carries what the expert function reads
        bank = worker.PackedBank(mlp.gate.packed, mlp.gate.kind)
        self.assertTrue(torch.equal(worker.expert(X, bank, mlp.up, mlp.down, 2), outputs[2]))

    def test_the_teacher_shared_expert_is_read_matrix_by_matrix(self):
        import numpy as np
        import i61_gguf_model

        def store(kinds, data):
            shapes = dict(worker.SHARED)
            tensors = [SimpleNamespace(name='blk.7.ffn_%s_shexp.weight' % name, tensor_type=SimpleNamespace(name=kinds[name]),
                                       shape=shapes[name][::-1], data=data[name]) for name in ('gate', 'up', 'down')]
            return i61_gguf_model.Store(tensors, device='cpu')

        x = torch.randn(2, 2048).to(torch.float16)
        half = {name: np.full(shape, 0.25, dtype=np.float16) for name, shape in worker.SHARED.items()}
        weights = worker.teacher_shared(store({n: 'F16' for n in half}, half), 'blk.7.')
        self.assertEqual([kind for _, kind in weights.values()], ['F16', 'F16', 'F16'])
        self.assertEqual(tuple(worker.dense(x, weights).shape), (2, 2048))
        # the K128 file keeps gate and up in Q4_K and down in Q6_K or Q4_K: read matrix by matrix
        packed = {'gate': np.full((768, 1152), 8, dtype=np.uint8), 'up': np.full((768, 1152), 8, dtype=np.uint8),
                  'down': np.full((2048, 630), 8, dtype=np.uint8)}
        kinds = {'gate': 'Q4_K', 'up': 'Q4_K', 'down': 'Q6_K'}
        weights = worker.teacher_shared(store(kinds, packed), 'blk.7.')
        self.assertEqual({n: k for n, (_, k) in weights.items()}, kinds)
        self.assertEqual(tuple(worker.dense(x, weights).shape), (2, 2048))
        kinds['down'] = 'Q4_K'
        packed['down'] = np.full((2048, 432), 8, dtype=np.uint8)
        self.assertEqual(worker.teacher_shared(store(kinds, packed), 'blk.7.')['down'][1], 'Q4_K')
        with self.assertRaises(RuntimeError):                       # any other kind is refused, not guessed
            worker.teacher_shared(store(dict(kinds, up='Q8_0'), packed), 'blk.7.')

if __name__ == '__main__':
    unittest.main()
