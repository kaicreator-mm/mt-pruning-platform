"""R39-DENSE-R1 P02: the fine-tuning smoke (scripts/r39_specialization/p02_smoke/p02_path.py). The parts that
need torch run where torch is installed (the V100 venv); the whole path runs on a tiny model on the CPU."""
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization', HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p02_smoke',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import p02_path  # noqa: E402

try:
    import torch
except ImportError:
    torch = None


def tiny_rows():
    return [{'id': 'row-%d' % i, 'track': 'FT',
             'input_ids': [1] + [10 + (i * 7 + j) % 200 for j in range(6)],
             'labels': [-100] * 4 + [10 + (i * 7 + 4 + j) % 200 for j in range(3)]} for i in range(8)]


class WithoutTorch(unittest.TestCase):
    def test_the_arms_and_the_recipe_are_fixed(self):
        self.assertEqual(sorted(p02_path.ARMS), ['hf18-fp16', 'hf7-nf4'])
        self.assertEqual((p02_path.LORA['steps'], p02_path.LORA['r'], p02_path.LORA['lr']), (3, 16, 1e-4))
        self.assertIsNone(p02_path.ARMS['hf18-fp16']['quantization'])
        self.assertEqual(p02_path.ARMS['hf7-nf4']['quantization']['bnb_4bit_quant_type'], 'nf4')

    def test_the_recipe_names_the_loss_positions(self):
        self.assertEqual(sum(sum(label != -100 for label in row['labels']) for row in tiny_rows()), 24)


@unittest.skipUnless(torch is not None, 'torch is not installed here')
class WithTorch(unittest.TestCase):
    def test_the_attention_modules_are_found_by_name(self):
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj, self.k_proj, self.v_proj, self.o_proj, self.mlp = (torch.nn.Linear(4, 4) for _ in range(5))
        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList([Block(), Block()])
        self.assertEqual(len(p02_path.attention_modules(model)), 8)
        self.assertNotIn('layers.0.mlp', p02_path.attention_modules(model))

    def test_the_batch_is_padded_and_masked(self):
        rows = [{'input_ids': [1, 2, 3, 4], 'labels': [-100, -100, 3, 4]}, {'input_ids': [5, 6, 7], 'labels': [-100, 2, 3]}]
        batch = p02_path.tensors(rows, 99, device='cpu')
        self.assertEqual(batch['input_ids'].shape, (2, 4))
        self.assertEqual(batch['input_ids'][1].tolist(), [5, 6, 7, 99])
        self.assertEqual(batch['attention_mask'][1].tolist(), [1, 1, 1, 0])
        self.assertEqual(batch['labels'][0].tolist(), [-100, -100, 3, 4])

    def test_logit_comparisons(self):
        left = torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[2.0, 0.0], [0.0, 3.0]]])
        facts = p02_path.compare(left, left)
        self.assertEqual((facts['max_abs'], facts['same_argmax'], facts['positions']), (0.0, 4, 4))
        self.assertTrue(p02_path.close(facts))
        moved = left.clone()
        moved[0, 0] = torch.tensor([1.005, 0.0])
        self.assertTrue(p02_path.close(p02_path.compare(moved, left)))
        flipped = left.clone()
        flipped[0, 0] = torch.tensor([0.0, 2.0])
        self.assertFalse(p02_path.close(p02_path.compare(flipped, left)))

    def test_the_whole_path_runs_on_a_tiny_model_on_the_cpu(self):
        try:
            from transformers import AutoModelForCausalLM, HunYuanDenseV1Config
        except ImportError:
            self.skipTest('this transformers has no HunYuanDenseV1Config at the top level')
        config = HunYuanDenseV1Config(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128,
                                      bos_token_id=1, eos_token_id=2, pad_token_id=0)

        def loader():
            torch.manual_seed(0)
            return AutoModelForCausalLM.from_config(config)

        recipe, p02_path.LORA = dict(p02_path.LORA), dict(p02_path.LORA, lr=1e-2)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                facts = p02_path.exercise('hf18-fp16', loader, 0, tiny_rows(), Path(tmp) / 'out', device='cpu')
                with self.assertRaises(SystemExit):
                    p02_path.exercise('hf18-fp16', loader, 0, tiny_rows(), Path(tmp) / 'out', device='cpu')
        finally:
            p02_path.LORA = recipe
        self.assertEqual(facts['status'], 'USABLE', facts['failed_checks'])
        self.assertEqual((facts['actual_training_updates'], facts['actual_training_tokens']), (3, 72))
        self.assertEqual(facts['steps'][0]['peak_allocated_mib'], None)


if __name__ == '__main__':
    unittest.main()
