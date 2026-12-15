import hashlib
import json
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
                        'gradient_accumulation': 4, 'max_optimizer_steps': 128}}
LAYERS = (3, 11, 23, 37)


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


def train(out, rows, **extra):
    hidden, logits, frozen = binding()
    return b01_driver.run(out, rows, MultiLayerOutputAdapter(8, LAYERS, rank=2, alpha=4), hidden, logits,
                          guard=lambda: None, frozen_identity=frozen,
                          expected_frozen=frozen(), eos=0, device='cpu',
                          source_commit=COMMIT, dataset_manifest_sha256=MANIFEST,
                          training_config=CONFIG, **extra)


class DriverTests(unittest.TestCase):
    def test_train_then_paired_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = train(Path(tmp) / 'run', make_rows())
            self.assertEqual(result['status'], 'DEVELOPMENT_TRAINING_TERMINAL')
            self.assertEqual(result['totals'], {'optimizer_steps': 128, 'micro_steps': 512,
                                                'supervised_tokens': 128 * 4 * 5})
            self.assertEqual(result['start_step'], 0)
            steps = result['steps']
            self.assertAlmostEqual(steps[0]['learning_rate'], 0.0001 / 6)
            self.assertAlmostEqual(steps[5]['learning_rate'], 0.0001)
            self.assertGreater(steps[-1]['learning_rate'], 0)
            self.assertTrue(all(step['adapter_change_norm'] > 0 for step in steps))
            self.assertTrue(all(len(step['micro_samples']) == 4 for step in steps))
            self.assertEqual([c['step'] for c in result['checkpoints']], [32, 64, 96, 128])
            self.assertTrue(all(c['reload_verified'] for c in result['checkpoints']))
            checkpoint = torch.load(Path(tmp) / 'run/B01/128.pt', map_location='cpu', weights_only=True)
            self.assertEqual(checkpoint['validation_result'], result['probe'])
            self.assertEqual(result['probe']['base'], result['probe']['before'])
            self.assertEqual(result['final_reload']['status'], 'VERIFIED')
            for step in (32, 64, 96, 128):
                saved = torch.load(Path(tmp) / ('run/B01/%03d.pt' % step), map_location='cpu', weights_only=True)
                self.assertEqual(saved['optimizer_steps'], step)
                self.assertEqual(saved['totals']['optimizer_steps'], step)
            reloaded = MultiLayerOutputAdapter(8, LAYERS, rank=2, alpha=4)
            reloaded.load_state_dict(checkpoint['adapter'], strict=True)
            rows = make_rows()['generation']
            hidden, logits, frozen = binding()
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
                self.assertEqual(generation['decoder'], 'full_prefix')
                self.assertIsNone(generation['decoder_stats'])
                # One leading-logit gap per generated token, kept with the token ids.
                self.assertEqual(len(generation['top2_margins']), generation['generated_tokens'])
                self.assertEqual(len(generation['generated_ids']), generation['generated_tokens'])
                self.assertEqual(generation['min_top2_margin'], min(generation['top2_margins']))

    def test_explicit_resume_reproduces_the_uninterrupted_run(self):
        rows = make_rows()
        with tempfile.TemporaryDirectory() as tmp:
            full = train(Path(tmp) / 'full', rows)
            middle = Path(tmp) / 'full/B01/064.pt'
            digest = hashlib.sha256(middle.read_bytes()).hexdigest()
            resumed = train(Path(tmp) / 'resumed', rows, resume={'path': middle, 'sha256': digest})
            self.assertEqual(resumed['start_step'], 64)
            self.assertEqual([s['step'] for s in resumed['steps']], list(range(65, 129)))
            self.assertEqual(resumed['totals'], full['totals'])
            self.assertEqual(resumed['final_reload']['adapter_identity'],
                             full['final_reload']['adapter_identity'])
            # Same final state and same fixed probe; only the starting probe differs.
            self.assertEqual(resumed['probe']['after'], full['probe']['after'])
            self.assertEqual(resumed['probe']['base'], full['probe']['base'])
            final = torch.load(Path(tmp) / 'resumed/B01/128.pt', map_location='cpu', weights_only=True)
            uninterrupted = torch.load(Path(tmp) / 'full/B01/128.pt', map_location='cpu', weights_only=True)
            for index, state in final['optimizer']['state'].items():
                other = uninterrupted['optimizer']['state'][index]
                for field in ('exp_avg', 'exp_avg_sq', 'step'):
                    self.assertTrue(torch.equal(state[field], other[field]))
            self.assertEqual(final['resumed_from_step'], 64)
            # Only checkpoints written by this run exist in its own directory.
            self.assertFalse((Path(tmp) / 'resumed/B01/064.pt').exists())
            with self.assertRaisesRegex(RuntimeError, 'hash drift'):
                train(Path(tmp) / 'bad', rows, resume={'path': middle, 'sha256': '0' * 64})
            # A refused resume is still recorded as a failed attempt, never replayed.
            terminal = json.loads((Path(tmp) / 'bad/terminal.json').read_text(encoding='utf-8'))
            self.assertEqual((terminal['status'], terminal['phase']), ('FAILED_NO_REPLAY', 'RESUME'))
            with self.assertRaisesRegex(RuntimeError, 'identity mismatch'):
                b01_driver.resume_state(
                    MultiLayerOutputAdapter(8, LAYERS, rank=2, alpha=4), middle,
                    expected_sha256=digest, source_commit=COMMIT, dataset_manifest_sha256=MANIFEST,
                    training_config_sha256='f' * 64, model_identity='frozen', lr=0.0001, weight_decay=0.01)

    def test_resume_accepts_a_checkpoint_written_by_another_process(self):
        rows = make_rows()
        with tempfile.TemporaryDirectory() as tmp:
            train(Path(tmp) / 'full', rows)
            saved = torch.load(Path(tmp) / 'full/B01/064.pt', map_location='cpu', weights_only=True)
            # The real frozen identity pairs a weight checksum with storage entries of
            # (name, object id, data pointer, version). Ids and pointers differ per process.
            saved['model_identity'] = ('b' * 64, (('emb', 1, 2, 0), ('head', 3, 4, 0)))
            moved = Path(tmp) / 'moved.pt'
            torch.save(saved, moved)
            digest = hashlib.sha256(moved.read_bytes()).hexdigest()

            def resume(identity):
                fresh, _, _ = b01_driver.resume_state(
                    MultiLayerOutputAdapter(8, LAYERS, rank=2, alpha=4), moved,
                    expected_sha256=digest, source_commit=COMMIT, dataset_manifest_sha256=MANIFEST,
                    training_config_sha256=b01_driver.digest(CONFIG), model_identity=identity,
                    lr=0.0001, weight_decay=0.01)
                return fresh

            fresh = resume(('b' * 64, (('emb', 900, 800, 0), ('head', 700, 600, 0))))
            self.assertEqual(b01_driver._adapter_identity(fresh), saved['adapter_identity'])
            for other in (('b' * 64, (('emb', 900, 800, 0), ('head', 700, 600, 1))),  # version moved
                          ('c' * 64, (('emb', 900, 800, 0), ('head', 700, 600, 0))),  # other weights
                          ('b' * 64, (('head', 900, 800, 0), ('emb', 700, 600, 0))),  # other order
                          'frozen'):  # not the structured identity
                with self.assertRaisesRegex(RuntimeError, 'identity mismatch'):
                    resume(other)

    def test_family_isolation_and_config_guards(self):
        rows = make_rows()
        rows['train'][0]['group'] = rows['probe'][0]['group']
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'isolation'):
                train(Path(tmp) / 'run', rows)
            self.assertFalse((Path(tmp) / 'run').exists())
            hidden, logits, frozen = binding()
            with self.assertRaisesRegex(ValueError, 'config mismatch'):
                b01_driver.run(Path(tmp) / 'run2', make_rows(), MultiLayerOutputAdapter(8, LAYERS, rank=2, alpha=4),
                               hidden, logits, guard=lambda: None, frozen_identity=frozen,
                               expected_frozen=frozen(), eos=0, source_commit=COMMIT,
                               dataset_manifest_sha256=MANIFEST,
                               training_config={'optimizer': {'learning_rate': 0.001, 'weight_decay': 0.01,
                                                              'gradient_accumulation': 4,
                                                              'max_optimizer_steps': 128}})
            self.assertFalse((Path(tmp) / 'run2').exists())

    def test_schedule_covers_whole_epochs_and_keeps_the_rung1_order(self):
        train_rows = make_rows()['train']
        keys = [r['token_record_sha256'] for r in train_rows]
        schedule = b01_driver.train_schedule(train_rows)
        self.assertEqual(len(schedule), 512)
        self.assertEqual([r['token_record_sha256'] for r in schedule[:128]], keys)
        for epoch in range(4):
            self.assertEqual(sorted(r['token_record_sha256'] for r in schedule[epoch * 128:(epoch + 1) * 128]),
                             sorted(keys))
        self.assertNotEqual([r['token_record_sha256'] for r in schedule[128:256]], keys)


if __name__ == '__main__':
    unittest.main()
