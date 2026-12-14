import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for rel in ('scripts/r38_r4/l02', 'scripts/r38_r5/b01'):
    sys.path.insert(0, str(ROOT / rel))

import torch

import b01_driver
from adapter import MultiLayerOutputAdapter

COMMIT = '1' * 40
MANIFEST = '2' * 64
CONFIG = {'optimizer': {'learning_rate': 0.0001, 'weight_decay': 0.01,
                        'gradient_accumulation': 4, 'max_optimizer_steps': 32}}


def make_rows():
    rows = {'train': [], 'probe': [], 'generation': []}
    for role, count in (('train', 128), ('probe', 32), ('generation', 16)):
        for index in range(count):
            direction = ('my-zh', 'zh-my')[index % 2]
            row = {'ids': [1, 4, 5, 7, 3, 4, 5, 4], 'start': 3, 'direction': direction,
                   'group': f'{role}-{index // 2 if role != "train" else index}',
                   'token_record_sha256': f'{role}-token-{index}'}
            if role == 'generation':
                # Prompt-only rows (start == len(ids)) sharing evaluation families with the probe.
                row['group'] = f'probe-{index // 2}'
                row['ids'] = row['ids'][:3]
                row['start'] = 3
                row['generation_cap'] = 2
                row['reference'] = 'toy'
            rows[role].append(row)
    return rows


def binding():
    vocab, width = 16, 8
    emb = torch.zeros(vocab, width)
    for token in range(vocab):
        emb[token, token % width] = 1.0
    head = torch.zeros(vocab, width)
    # Token 5 self-loops (logit 4) over a weaker EOS (logit 1): BASE is capped, never early-EOS.
    head[5] = emb[5] * 4
    head[0] = emb[5] * 1
    head[7] = emb[7] * 4
    for token in range(vocab):
        if not bool(head[token].any()):
            head[token] = emb[token] * 2

    def hidden(adapter, ids, _training):
        # Each selected Adapter returns attention_output + scale * delta.
        x = emb[ids].unsqueeze(0)
        if adapter is not None:
            x = x + 0.25 * sum((adapter(layer, x) - x) for layer in adapter.layers_selected)
        return x

    return hidden, lambda value: value @ head.T, lambda: 'frozen'


def score(row, new_ids):
    return {'chrfpp': 50.0, 'digit_multiset_diff': False,
            'hypothesis_sha256': b01_driver.digest_ids(new_ids),
            'reference_sha256': b01_driver.digest_ids(row['reference']),
            'hypothesis': 'toy'}


class DriverTests(unittest.TestCase):
    def test_train_then_paired_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            hidden, logits, frozen = binding()
            adapter = MultiLayerOutputAdapter(8, (3, 11, 23, 37), rank=2, alpha=4)
            out = Path(tmp) / 'run'
            result = b01_driver.run(out, make_rows(), adapter, hidden, logits,
                                    guard=lambda: None, frozen_identity=frozen,
                                    expected_frozen=frozen(), eos=0, device='cpu',
                                    source_commit=COMMIT, dataset_manifest_sha256=MANIFEST,
                                    training_config=CONFIG)
            self.assertEqual(result['status'], 'DEVELOPMENT_TRAINING_TERMINAL')
            self.assertEqual(result['totals'], {'optimizer_steps': 32, 'micro_steps': 128,
                                                'supervised_tokens': 32 * 4 * 5})
            steps = result['steps']
            self.assertAlmostEqual(steps[0]['learning_rate'], 0.00005)
            self.assertAlmostEqual(steps[1]['learning_rate'], 0.0001)
            self.assertGreater(steps[-1]['learning_rate'], 0)
            self.assertTrue(all(step['adapter_change_norm'] > 0 for step in steps))
            self.assertTrue(all(len(step['micro_samples']) == 4 for step in steps))
            checkpoint = torch.load(out / 'B01/32.pt', map_location='cpu', weights_only=True)
            self.assertEqual(checkpoint['validation_result'], result['probe'])
            self.assertEqual(result['probe']['base'], result['probe']['before'])
            self.assertEqual(result['final_reload']['status'], 'VERIFIED')
            reloaded = MultiLayerOutputAdapter(8, (3, 11, 23, 37), rank=2, alpha=4)
            reloaded.load_state_dict(checkpoint['adapter'], strict=True)
            rows = make_rows()['generation']
            base = b01_driver.generate_panel(rows, None, hidden, logits, score, check=lambda: None,
                                             frozen_identity=frozen, eos=0, device='cpu',
                                             target=Path(tmp) / 'BASE', name='BASE')
            candidate = b01_driver.generate_panel(rows, reloaded, hidden, logits, score,
                                                  check=lambda: None, frozen_identity=frozen,
                                                  eos=0, device='cpu', target=Path(tmp) / 'B01',
                                                  name='B01')
            self.assertEqual((len(base), len(candidate)), (16, 16))
            for generation in base + candidate:
                self.assertEqual(generation['generated_tokens'], 2)
                self.assertIs(generation['capped'], True)
                self.assertIs(generation['eos'], False)
                self.assertGreater(generation['generation_tokens_per_second'], 0)

    def test_family_isolation_and_config_guards(self):
        rows = make_rows()
        rows['train'][0]['group'] = rows['probe'][0]['group']
        adapter = MultiLayerOutputAdapter(8, (3, 11, 23, 37), rank=2, alpha=4)
        hidden, logits, frozen = binding()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'isolation'):
                b01_driver.run(Path(tmp) / 'run', rows, adapter, hidden, logits,
                               guard=lambda: None, frozen_identity=frozen,
                               expected_frozen=frozen(), eos=0,
                               source_commit=COMMIT, dataset_manifest_sha256=MANIFEST,
                               training_config=CONFIG)
            self.assertFalse((Path(tmp) / 'run').exists())
            with self.assertRaisesRegex(ValueError, 'config mismatch'):
                b01_driver.run(Path(tmp) / 'run2', make_rows(), adapter, hidden, logits,
                               guard=lambda: None, frozen_identity=frozen,
                               expected_frozen=frozen(), eos=0,
                               source_commit=COMMIT, dataset_manifest_sha256=MANIFEST,
                               training_config={'optimizer': {'learning_rate': 0.001,
                                                              'weight_decay': 0.01,
                                                              'gradient_accumulation': 4,
                                                              'max_optimizer_steps': 32}})
            self.assertFalse((Path(tmp) / 'run2').exists())


if __name__ == '__main__':
    unittest.main()
