"""R39-DENSE-R1 P02: the fine-tuning smoke (scripts/r39_specialization/p02_smoke/smoke.py). The parts that
need torch run where torch is installed (the V100 venv)."""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization', HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p02_smoke',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import smoke  # noqa: E402

try:
    import torch
except ImportError:
    torch = None


class WithoutTorch(unittest.TestCase):
    def test_the_arms_and_the_recipe_are_fixed(self):
        self.assertEqual(sorted(smoke.ARMS), ['hf18-fp16', 'hf7-nf4'])
        self.assertEqual((smoke.LORA['steps'], smoke.LORA['r'], smoke.LORA['lr']), (3, 16, 1e-4))
        self.assertIsNone(smoke.ARMS['hf18-fp16']['quantization'])
        self.assertEqual(smoke.ARMS['hf7-nf4']['quantization']['bnb_4bit_quant_type'], 'nf4')

    def test_the_recipe_names_the_loss_positions(self):
        rows = [{'input_ids': [1, 2, 3, 4], 'labels': [-100, -100, 3, 4]}, {'input_ids': [1, 2, 3], 'labels': [-100, 2, 3]}]
        self.assertEqual(sum(sum(label != -100 for label in row['labels']) for row in rows), 4)


@unittest.skipUnless(torch is not None, 'torch is not installed here')
class WithTorch(unittest.TestCase):
    def test_the_attention_modules_are_found_by_name(self):
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj, self.k_proj, self.v_proj, self.o_proj, self.mlp = (torch.nn.Linear(4, 4) for _ in range(5))
        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList([Block(), Block()])
        self.assertEqual(len(smoke.attention_modules(model)), 8)
        self.assertNotIn('layers.0.mlp', smoke.attention_modules(model))

    def test_the_batch_is_padded_and_masked(self):
        rows = [{'input_ids': [1, 2, 3, 4], 'labels': [-100, -100, 3, 4]}, {'input_ids': [5, 6, 7], 'labels': [-100, 6, 7]}]
        if not torch.cuda.is_available():
            batch = smoke.tensors(rows, 99, device='cpu')
        else:
            batch = smoke.tensors(rows, 99)
        self.assertEqual(batch['input_ids'].shape, (2, 4))
        self.assertEqual(batch['input_ids'][1].tolist(), [5, 6, 7, 99])
        self.assertEqual(batch['attention_mask'][1].tolist(), [1, 1, 1, 0])
        self.assertEqual(batch['labels'][0].tolist(), [-100, -100, 3, 4])

    def test_logit_comparisons(self):
        left = torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[2.0, 0.0], [0.0, 3.0]]])
        facts = smoke.compare(left, left)
        self.assertEqual((facts['max_abs'], facts['same_argmax'], facts['positions']), (0.0, 4, 4))
        self.assertTrue(smoke.close(facts))
        moved = left.clone()
        moved[0, 0] = torch.tensor([1.005, 0.0])
        self.assertTrue(smoke.close(smoke.compare(moved, left)))
        flipped = left.clone()
        flipped[0, 0] = torch.tensor([0.0, 2.0])
        self.assertFalse(smoke.close(smoke.compare(flipped, left)))


if __name__ == '__main__':
    unittest.main()
