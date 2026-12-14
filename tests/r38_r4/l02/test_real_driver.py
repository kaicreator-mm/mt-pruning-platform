"""Focused tests for real_driver.run (synthetic/tiny toy bindings only).

Covers the complete four-arm chain on the 48-block CPU toy model plus fast
deterministic EOS/cap, checkpoint reload, direction-balance, frozen-drift,
no-op-update, guard-failure and exclusive-output checks. No real corpus or GPU
is used. Torch-dependent cases are skipped cleanly when torch is unavailable.
"""
import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
for rel in ('scripts/r38_r4/l02', 'scripts/r38_r4/q00'):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import torch
    from torch import nn
except ModuleNotFoundError:  # pragma: no cover - exercised on torch-less hosts
    torch = None
    nn = None

if torch is not None:
    import attribution
    import l02_worker
    import real_driver
    from output_adapter import OutputAdapter, matched_pair

COMMIT = '0' * 40
MANIFEST_SHA = '1' * 64
CONFIG = {
    'lr': 0.001,
    'weight_decay': 0.01,
    'steps_per_arm': 12,
    'micro_batch': 1,
    'grad_accum': 1,
    'max_grad_norm': 1.0,
    'checkpoint_every': 4,
}
NO_TORCH = unittest.skipIf(torch is None, 'torch is not installed in this Python environment')


def build_tiny_binding(seed=7):
    """Fast deterministic frozen model: token 4->5->EOS, token 7 self-loops."""
    vocab, width, eos = 16, 8, 0
    emb = torch.zeros(vocab, width)
    for t in range(vocab):
        emb[t, t % width] = 2.0
        emb[t, (t + 3) % width] = 0.5
    head = torch.zeros(vocab, width)
    for t in (2, 3, 4, 5):
        head[t] = emb[t - 1] * 5.0
    head[eos] = emb[5] * 5.0
    head[7] = emb[7] * 5.0
    for t in range(vocab):
        if not bool(head[t].any()):
            head[t] = emb[t] * 5.0

    def hidden(arm, ad, ids, training):
        x = emb[ids].unsqueeze(0)
        if arm in ('BARE_REPEAT', 'REPEAT_ADAPTER'):
            x = x * 0.95
        return ad(x) if ad is not None else x

    def frozen_identity():
        return real_driver._digest_obj({
            'emb': emb.tolist(),
            'head': head.tolist(),
        })

    rows = l02_worker.synthetic_panel(vocab, seed)
    rows['generation'] = [
        {'ids': [1, 4, 3, 4], 'start': 2, 'direction': 'my-zh',
         'token_record_sha256': 'tiny-gen-0', 'group': 'tiny-gen-group-0'},
        {'ids': [1, 7, 3, 4], 'start': 2, 'direction': 'zh-my',
         'token_record_sha256': 'tiny-gen-1', 'group': 'tiny-gen-group-1', 'generation_cap': 3},
    ]
    return {
        'hidden': hidden,
        'logits': lambda h: h @ head.T,
        'frozen_identity': frozen_identity,
        'eos': eos,
        'vocab': vocab,
        'rows': rows,
    }


def score_tiny(row, new_ids):
    return {
        'hypothesis': ','.join(map(str, new_ids)),
        'reference': ','.join(map(str, row['ids'][row['start']:])),
        'chrfpp': 50.0,
        'digit_multiset_diff': False,
        'hypothesis_sha256': real_driver.digest_ids(new_ids),
        'reference_sha256': real_driver.digest_ids(row['ids'][row['start']:]),
    }


def make_adapters(seed=11, width=8, rank=2):
    a, b = matched_pair(width, rank, seed)
    return {'NONREPEAT_ADAPTER': a, 'REPEAT_ADAPTER': b}


@NO_TORCH
class RealDriverApiTests(unittest.TestCase):
    def test_signature_defaults_and_constants(self):
        sig = inspect.signature(real_driver.run)
        params = sig.parameters
        self.assertEqual(params['device'].default, 'cpu')
        self.assertEqual(params['lr'].default, 0.0001)
        self.assertEqual(params['weight_decay'].default, 0.01)
        for name in ('guard', 'frozen_identity', 'expected_frozen', 'eos',
                     'source_commit', 'dataset_manifest_sha256', 'training_config'):
            self.assertEqual(params[name].kind, inspect.Parameter.KEYWORD_ONLY)
            self.assertIs(params[name].default, inspect.Parameter.empty)
        self.assertEqual(real_driver.ARMS,
                         ('BASE', 'BARE_REPEAT', 'NONREPEAT_ADAPTER', 'REPEAT_ADAPTER'))
        self.assertEqual(real_driver.TRAINABLE, ('NONREPEAT_ADAPTER', 'REPEAT_ADAPTER'))
        self.assertEqual(real_driver.LOGICAL_VISITS,
                         {'BASE': 48, 'BARE_REPEAT': 49, 'NONREPEAT_ADAPTER': 48, 'REPEAT_ADAPTER': 49})

    def test_default_cap_formula(self):
        row = {'ids': [1] * 10, 'start': 3}  # response_len = 7
        self.assertEqual(real_driver.default_generation_cap(row), 64)
        row['ids'] = [1] * 40  # response_len = 37 -> 85
        self.assertEqual(real_driver.default_generation_cap(row), 85)
        row['ids'] = [1] * 300  # response_len = 297 -> clamped to 192
        self.assertEqual(real_driver.default_generation_cap(row), 192)


@NO_TORCH
class RealDriverChainTests(unittest.TestCase):
    def test_full_chain_metrics_checkpoints_reload_and_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run'
            binding = l02_worker.build_toy(31337)
            rows = l02_worker.synthetic_panel(binding['vocab'], 31337)
            rows['generation'][0]['generation_cap'] = 4
            adapters = make_adapters(seed=31337, width=8, rank=4)
            initial = {k: v.detach().clone() for k, v in adapters['NONREPEAT_ADAPTER'].state_dict().items()}
            expected = binding['frozen_identity']()
            result = real_driver.run(
                out, rows, adapters, binding['hidden'], binding['logits'], l02_worker.score_row,
                guard=lambda: None, frozen_identity=binding['frozen_identity'],
                expected_frozen=expected, eos=binding['eos'], device='cpu', lr=0.001,
                source_commit=COMMIT, dataset_manifest_sha256=MANIFEST_SHA, training_config=CONFIG)
            self.assertEqual(result['status'], 'DEVELOPMENT_TERMINAL')
            self.assertIs(result['promotion_eligible'], False)
            self.assertEqual(result['totals'], {
                'update_attempts': 24, 'confirmed_updates': 24,
                'generation_attempts': 8, 'scored_generations': 8,
            })
            self.assertEqual(json.loads((out / 'terminal.json').read_text()), result)
            self.assertEqual(binding['frozen_identity'](), expected)
            self.assertGreater(result['wall_seconds'], 0)
            self.assertEqual(len(result['checkpoints']), 6)

            visits = {'BASE': 48, 'BARE_REPEAT': 49, 'NONREPEAT_ADAPTER': 48, 'REPEAT_ADAPTER': 49}
            train_orders = {}
            for arm in real_driver.ARMS:
                summary = result['arms'][arm]
                self.assertEqual(summary['status'], 'COMPLETE')
                self.assertGreater(summary['wall_seconds'], 0)
                self.assertEqual(summary['logical_physical_block_visits'], visits[arm])
                self.assertEqual(len(summary['probe_before']), 4)
                self.assertEqual(len(summary['probe_after']), 4)
                for r in summary['probe_before']:
                    self.assertGreater(r['tokens'], 0)
                    self.assertTrue(torch.isfinite(torch.tensor(r['nll'])))
                if arm in real_driver.TRAINABLE:
                    self.assertEqual(len(summary['steps']), 12)
                    self.assertTrue(any(abs(x['nll'] - y['nll']) > 1e-6
                                        for x, y in zip(summary['probe_before'], summary['probe_after'])))
                else:
                    self.assertEqual(summary['steps'], [])
                    self.assertEqual(summary['probe_before'], summary['probe_after'])

            # Direction balance and identical training order across both trainable arms.
            for arm in real_driver.TRAINABLE:
                steps = result['arms'][arm]['steps']
                dirs = [s['direction'] for s in steps]
                self.assertEqual(dirs.count('my-zh'), 6)
                self.assertEqual(dirs.count('zh-my'), 6)
                train_orders[arm] = [s['token_record_sha256'] for s in steps]
            self.assertEqual(train_orders['NONREPEAT_ADAPTER'], train_orders['REPEAT_ADAPTER'])
            for arm in real_driver.ARMS:
                gen_dirs = [g['direction'] for g in result['arms'][arm]['generation']]
                self.assertEqual(gen_dirs, ['my-zh', 'zh-my'])

            # Detailed pre/post evidence and checkpoint sidecars on disk.
            for arm in real_driver.TRAINABLE:
                sub = out / arm
                self.assertEqual(sorted(p.name for p in sub.glob('*.pt')),
                                 ['04.pt', '08.pt', '12.pt'])
                for i, step_rec in enumerate(result['arms'][arm]['steps'], 1):
                    row = rows['train'][i - 1]
                    pre = json.loads((sub / f'{i:02d}.attempt.json').read_text())
                    post = json.loads((sub / f'{i:02d}.result.json').read_text())
                    self.assertEqual(post, step_rec)
                    for rec in (pre, post):
                        self.assertEqual(rec['arm_step'], i)
                        self.assertEqual(rec['global_step'], i + (12 if arm == 'REPEAT_ADAPTER' else 0))
                        self.assertEqual(rec['micro_steps'], 1)
                        self.assertEqual(rec['learning_rate'], 0.001)
                        self.assertEqual(rec['train_tokens'], len(row['ids']) - row['start'])
                        self.assertEqual(rec['direction'], row['direction'])
                        self.assertEqual(rec['model_identity'], expected)
                        self.assertIs(rec['frozen_unchanged'], True)
                        for k in ('allocated_bytes', 'reserved_bytes'):
                            self.assertIs(type(rec['gpu'][k]), int)
                            self.assertGreaterEqual(rec['gpu'][k], 0)
                    self.assertEqual(post['phase'], 'POST_UPDATE')
                    self.assertEqual(post['train_loss'], post['ce_loss'])
                    self.assertTrue(0 < post['train_loss'] < 100)
                    self.assertEqual(post['retention_loss'], 0.0)
                    self.assertEqual(post['semantic_loss'], 0.0)
                    self.assertEqual(post['kd_loss'], 0.0)
                    self.assertTrue(0 < post['gradient_norm'] < 1e6)
                    self.assertEqual(post['gradient_norm_post_clip'], min(post['gradient_norm'], 1.0))
                    self.assertEqual(set(post['gradient_norms']), {'down.weight', 'up.weight'})
                    self.assertGreater(post['adapter_change_norm'], 0)
                    self.assertIs(post['adapter_changed'], True)
                    self.assertIs(post['params_finite'], True)
                    self.assertGreater(post['elapsed_seconds'], 0)
                    if i == 1:
                        # Zero-init up.weight means the gradient update to down.weight
                        # is zero on step 1; only tiny AdamW weight decay touches it.
                        self.assertGreater(post['adapter_change_norms']['up.weight'],
                                           post['adapter_change_norms']['down.weight'])
                    if i % 4 == 0:
                        cp_bytes = (out / post['checkpoint_path']).read_bytes()
                        import hashlib
                        self.assertEqual(post['checkpoint_sha256'], hashlib.sha256(cp_bytes).hexdigest())
                    else:
                        self.assertIsNone(post['checkpoint_sha256'])

            # The two distinct zero-init contracts: nonrepeat==BASE and repeat==BARE_REPEAT.
            for reference, adapted in (('BASE', 'NONREPEAT_ADAPTER'),
                                       ('BARE_REPEAT', 'REPEAT_ADAPTER')):
                for x, y in zip(result['arms'][reference]['probe_before'],
                                result['arms'][adapted]['probe_before']):
                    self.assertAlmostEqual(x['nll'], y['nll'], places=6)
            for arm in real_driver.TRAINABLE:
                final_state = torch.load(out / arm / '12.pt', map_location='cpu', weights_only=True)
                for name in ('down.weight', 'up.weight'):
                    self.assertFalse(torch.equal(final_state['adapter'][name], initial[name]))

            # Per-arm manifests and explicit final reload verification. The root
            # checkpoints.json is intentionally left to the outer worker/chain.
            self.assertFalse((out / 'checkpoints.json').exists())
            self.assertEqual(len(result['checkpoints']), 6)
            for arm in real_driver.TRAINABLE:
                manifest = json.loads((out / arm / 'checkpoints.json').read_text())
                self.assertEqual(manifest['recovery'], 'SAVED_NOT_AUTOMATIC')
                self.assertEqual([c['step'] for c in manifest['checkpoints']], [4, 8, 12])
                self.assertEqual([c['reload_verified'] for c in manifest['checkpoints']],
                                 [False, False, True])
                reload_rec = json.loads((out / arm / 'reload.json').read_text())
                self.assertEqual(reload_rec['status'], 'VERIFIED')
                self.assertEqual(reload_rec['step'], 12)
                self.assertEqual(reload_rec['tensors_verified'], ['down.weight', 'up.weight'])
                self.assertIs(reload_rec['optimizer_state_verified'], True)
                self.assertIs(reload_rec['used_for_probe_after_and_generation'], True)
                self.assertEqual(reload_rec['checkpoint_sha256'], manifest['checkpoints'][-1]['sha256'])

                # Independent third-party reload of step-12 adapter and AdamW state.
                ck = torch.load(out / arm / '12.pt', map_location='cpu', weights_only=True)
                self.assertEqual(ck['source_commit'], COMMIT)
                self.assertEqual(ck['global_step'], 12 if arm == 'NONREPEAT_ADAPTER' else 24)
                self.assertEqual(ck['validation_result'], {'status': 'PENDING_FINAL_PROBE', 'arm_step': 12})
                self.assertEqual(ck['dataset_manifest_sha256'], MANIFEST_SHA)
                self.assertEqual(ck['training_config_sha256'], result['training_config_sha256'])
                self.assertEqual(ck['model_identity'], expected)
                self.assertIsInstance(ck['cpu_rng'], torch.Tensor)
                fresh = OutputAdapter(8, 4)
                fresh.load_state_dict(ck['adapter'], strict=True)
                opt = torch.optim.AdamW(fresh.parameters(), lr=0.001, weight_decay=0.01)
                opt.load_state_dict(ck['optimizer'])
                fresh2 = OutputAdapter(8, 4)
                fresh2.load_state_dict(ck['adapter'], strict=True)
                opt2 = torch.optim.AdamW(fresh2.parameters(), lr=0.001, weight_decay=0.01)
                opt2.load_state_dict(ck['optimizer'])
                real_driver._verify_optimizer_state(opt, opt2)
                self.assertEqual(len(opt.state_dict()['state']), 2)
                self.assertEqual(float(ck['optimizer']['state'][0]['step']), 12.0)
                for p, q in zip(fresh.parameters(), adapters[arm].parameters()):
                    self.assertTrue(torch.equal(p, q))

            # Probe counts, generation cap/EOS/score/hash/elapsed fields.
            self.assertEqual(result['arms']['NONREPEAT_ADAPTER']['probe_before_tokens'],
                             result['arms']['NONREPEAT_ADAPTER']['probe_after_tokens'])
            for arm in real_driver.ARMS:
                gens = result['arms'][arm]['generation']
                self.assertEqual(len(gens), 2)
                self.assertEqual(gens[0]['cap'], 4)
                self.assertEqual(gens[1]['cap'], real_driver.default_generation_cap(rows['generation'][1]))
                for i, g in enumerate(gens):
                    self.assertNotEqual(g['eos'], g['capped'])
                    self.assertIs(type(g['eos']), bool)
                    self.assertIs(type(g['capped']), bool)
                    self.assertEqual(g['prompt_tokens'], rows['generation'][i]['start'])
                    self.assertEqual(g['reference_tokens'],
                                     len(rows['generation'][i]['ids']) - rows['generation'][i]['start'])
                    self.assertGreaterEqual(g['generated_tokens'], 1)
                    self.assertLessEqual(g['generated_tokens'], g['cap'])
                    if g['capped']:
                        self.assertEqual(g['generated_tokens'], g['cap'])
                    self.assertGreater(g['elapsed_seconds'], 0)
                    for key in ('chrfpp', 'digit_multiset_diff', 'hypothesis_sha256',
                                'reference_sha256', 'generated_ids_sha256'):
                        self.assertIn(key, g)
                    self.assertEqual(len(g['generated_ids_sha256']), 64)
            attr = attribution.analyze({arm: result['arms'][arm]['generation'] for arm in real_driver.ARMS})
            self.assertEqual(set(attr['directions']), {'my-zh', 'zh-my'})
            self.assertIs(attr['promotion_eligible'], False)


@NO_TORCH
class RealDriverTinyFailureAndCapTests(unittest.TestCase):
    def run_tiny(self, out, binding, adapters=None, **overrides):
        if adapters is None:
            adapters = make_adapters()
        kwargs = dict(
            guard=lambda: None,
            frozen_identity=binding['frozen_identity'],
            expected_frozen=binding['frozen_identity'](),
            eos=binding['eos'],
            device='cpu',
            source_commit=COMMIT,
            dataset_manifest_sha256=MANIFEST_SHA,
            training_config={},
        )
        kwargs.update(overrides)
        return real_driver.run(out, binding['rows'], adapters, binding['hidden'],
                               binding['logits'], score_tiny, **kwargs)

    def test_default_lr_eos_and_row_cap_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run'
            binding = build_tiny_binding(19)
            result = self.run_tiny(out, binding)
            self.assertEqual(result['lr'], 0.0001)
            self.assertEqual(result['status'], 'DEVELOPMENT_TERMINAL')
            for arm in real_driver.ARMS:
                eos_row, cap_row = result['arms'][arm]['generation']
                self.assertEqual(eos_row['cap'], 64)  # default min(192, max(64, 2+48))
                self.assertEqual(eos_row['generated_tokens'], 2)
                self.assertIs(eos_row['eos'], True)
                self.assertIs(eos_row['capped'], False)
                self.assertEqual(cap_row['cap'], 3)
                self.assertEqual(cap_row['generated_tokens'], 3)
                self.assertIs(cap_row['eos'], False)
                self.assertIs(cap_row['capped'], True)
            # Pure greedy decoder in real_driver matches the raw generated-id hash.
            self.assertEqual(result['arms']['BASE']['generation'][0]['generated_ids_sha256'],
                             real_driver.digest_ids([5, 0]))
            self.assertEqual(result['arms']['BASE']['generation'][1]['generated_ids_sha256'],
                             real_driver.digest_ids([7, 7, 7]))

    def test_frozen_drift_fails_with_retained_totals(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run'
            binding = build_tiny_binding(23)
            base_hidden = binding['hidden']
            expected = binding['frozen_identity']()
            flipped = ('0' if expected[0] != '0' else '1') + expected[1:]
            drift = {'on': False, 'train_calls': 0}

            def drifting_identity():
                return flipped if drift['on'] else expected

            def hidden(arm, ad, ids, training):
                if training:
                    drift['train_calls'] += 1
                    if drift['train_calls'] == 2:
                        drift['on'] = True
                return base_hidden(arm, ad, ids, training)

            binding['hidden'] = hidden
            with self.assertRaisesRegex(RuntimeError, 'frozen identity drift'):
                self.run_tiny(out, binding, frozen_identity=drifting_identity)
            terminal = json.loads((out / 'terminal.json').read_text())
            self.assertEqual(terminal['status'], 'FAILED_NO_REPLAY')
            self.assertEqual(terminal['error_type'], 'RuntimeError')
            self.assertEqual(terminal['totals'], {
                'update_attempts': 2, 'confirmed_updates': 1,
                'generation_attempts': 4, 'scored_generations': 4,
            })
            self.assertIs(terminal['promotion_eligible'], False)
            self.assertTrue((out / 'NONREPEAT_ADAPTER' / '01.result.json').is_file())
            self.assertTrue((out / 'NONREPEAT_ADAPTER' / '02.attempt.json').is_file())
            self.assertFalse((out / 'NONREPEAT_ADAPTER' / '02.result.json').exists())
            arm_term = json.loads((out / 'NONREPEAT_ADAPTER' / 'terminal.json').read_text())
            self.assertEqual(arm_term['status'], 'FAILED_RETAINED')
            self.assertFalse((out / 'REPEAT_ADAPTER').exists())

    def test_noop_adapter_update_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run'
            binding = build_tiny_binding(29)
            with mock.patch.object(torch.optim.AdamW, 'step', return_value=None):
                with self.assertRaisesRegex(RuntimeError, 'did not change'):
                    self.run_tiny(out, binding)
            terminal = json.loads((out / 'terminal.json').read_text())
            self.assertEqual(terminal['status'], 'FAILED_NO_REPLAY')
            self.assertEqual(terminal['error_type'], 'RuntimeError')
            self.assertEqual(terminal['totals']['update_attempts'], 1)
            self.assertEqual(terminal['totals']['confirmed_updates'], 0)

    def test_guard_trip_fails_before_first_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run'
            binding = build_tiny_binding(31)
            base_hidden = binding['hidden']

            def hidden(arm, ad, ids, training):
                if training:
                    raise RuntimeError('lease expired')
                return base_hidden(arm, ad, ids, training)

            binding['hidden'] = hidden
            with self.assertRaisesRegex(RuntimeError, 'lease expired'):
                self.run_tiny(out, binding)
            terminal = json.loads((out / 'terminal.json').read_text())
            self.assertEqual(terminal['status'], 'FAILED_NO_REPLAY')
            self.assertEqual(terminal['totals']['update_attempts'], 1)
            self.assertEqual(terminal['totals']['confirmed_updates'], 0)

    def test_direction_imbalance_duplicate_group_and_bad_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            binding = build_tiny_binding(37)
            binding['rows']['train'][0]['direction'] = 'my-zh'
            binding['rows']['train'][1]['direction'] = 'my-zh'
            out = Path(tmp) / 'imbalanced'
            with self.assertRaisesRegex(ValueError, 'direction balance'):
                self.run_tiny(out, binding)
            self.assertFalse(out.exists())

            binding = build_tiny_binding(37)
            binding['rows']['probe'][0]['group'] = binding['rows']['train'][0]['group']
            out = Path(tmp) / 'dup-group'
            with self.assertRaisesRegex(ValueError, 'duplicate panel'):
                self.run_tiny(out, binding)
            self.assertFalse(out.exists())

            for bad_cap in (0, 193, 1.5, True):
                binding = build_tiny_binding(37)
                binding['rows']['generation'][0]['generation_cap'] = bad_cap
                out = Path(tmp) / f'bad-cap-{bad_cap}'
                with self.assertRaisesRegex(ValueError, 'generation_cap'):
                    self.run_tiny(out, binding)
                self.assertFalse(out.exists())

    def test_adapter_config_and_existing_dir_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            binding = build_tiny_binding(41)
            adapters = make_adapters()
            with torch.no_grad():
                adapters['REPEAT_ADAPTER'].up.weight.fill_(0.1)
            out = Path(tmp) / 'nonmatched'
            with self.assertRaisesRegex(ValueError, 'matched zero initialization'):
                self.run_tiny(out, binding, adapters=adapters)
            self.assertFalse(out.exists())

            for bad_kw in (
                {'lr': 0.0},
                {'training_config': {'lr': 0.5}},
                {'training_config': {'micro_batch': 2}},
                {'training_config': {'optimizer': {'gradient_clip_norm': 2.0}}},
                {'training_config': {'updates_per_trainable_arm': 8}},
                {'source_commit': ''},
                {'dataset_manifest_sha256': 'not-a-sha'},
            ):
                with self.assertRaises(ValueError):
                    self.run_tiny(Path(tmp) / 'bad-args', binding, **bad_kw)
                self.assertFalse((Path(tmp) / 'bad-args').exists())

            out = Path(tmp) / 'existing'
            out.mkdir()
            with self.assertRaises(FileExistsError):
                self.run_tiny(out, binding)
            self.assertEqual(list(out.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
