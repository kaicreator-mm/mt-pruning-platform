import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r4/l02', 'scripts/r38_r5/b01', 'scripts/r38_r6/b01', 'scripts/r38_r6/b03',
           'tests/r38_r5/b01', 'tests/r38_r6/b01', 'tests/r38_r6/b03'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import torch

torch.manual_seed(20261216)     # the toy adapter's random start

import b01_driver
import pref_driver
import pref_rows
import stage2_driver
from adapter import MultiLayerOutputAdapter
from test_b01_driver import CONFIG, LAYERS, MANIFEST, binding
from test_pref_rows import pref_panel
from test_stage2_driver import start_from

DIRECTIONS = ('my-zh', 'zh-my')
PANEL = 'd' * 64
COMMIT = 'c' * 40


def adapter():
    return MultiLayerOutputAdapter(8, LAYERS, rank=2, alpha=4)


def settings(arm, targets=None):
    return dict(pref_driver.config(arm, targets), initial_optimizer_steps=8, checkpoint_interval=4)


def reference_of(panel, start):
    """The reference pass of the toy start model over the toy panel, as the worker binds it."""
    hidden, logits, _ = binding()
    loaded, _, _ = stage2_driver.load_start(
        adapter(), start['path'], expected_sha256=start['sha256'], expected_step=128,
        stage1_config_sha256=b01_driver.digest(CONFIG), stage1_dataset_sha256=MANIFEST,
        source_commit=COMMIT, model_identity='frozen', lr=1e-4, weight_decay=0.01,
        start_source_commit=COMMIT)
    loaded.eval()
    reference = pref_driver.reference_pass(panel, loaded, hidden, logits, guard=lambda: None, device='cpu')
    reference.update(panel_sha256=PANEL, start_checkpoint_sha256=start['sha256'],
                     by_chosen={entry['chosen']: entry for entry in reference['pairs']})
    return reference


class ObjectiveTests(unittest.TestCase):
    def test_the_configuration_is_the_stage_plus_the_numbers_of_the_objective(self):
        self.assertEqual(pref_driver.config('ce'), dict(stage2_driver.STAGE))
        self.assertEqual(pref_driver.config('dpo'), dict(stage2_driver.STAGE, beta=0.1))
        margin = pref_driver.config('margin', {'my-zh': 0.25, 'zh-my': -0.5})
        self.assertEqual((margin['margin_weight'], margin['margin_target']), (1.0, {'my-zh': 0.25, 'zh-my': -0.5}))
        for arm, targets in (('teacher', None), ('margin', None), ('margin', {'my-zh': 1.0}),
                             ('margin', {'my-zh': 1.0, 'zh-my': float('nan')})):
            with self.assertRaises(ValueError):
                pref_driver.config(arm, targets)

    def test_the_margin_targets_are_the_median_gaps_of_each_direction(self):
        records = [{'direction': 'my-zh', 'gap': gap} for gap in (0.1, 0.3, 0.2)]
        records += [{'direction': 'zh-my', 'gap': gap} for gap in (-0.4, 0.0)]
        self.assertEqual(pref_driver.margin_targets(records), {'my-zh': 0.2, 'zh-my': -0.2})
        with self.assertRaisesRegex(ValueError, 'no pair'):
            pref_driver.margin_targets(records[:3])
        summary = pref_driver.summarize([dict(r, semantic_difference='number', gap_sum=r['gap'] * 10)
                                         for r in records])
        self.assertEqual(summary['per_direction']['my-zh']['prefers_chosen'], 3)
        self.assertEqual(summary['per_direction']['zh-my']['prefers_chosen'], 0)   # a gap of zero is no preference
        self.assertEqual(summary['per_category']['number']['pairs'], 5)

    def test_the_losses_are_the_objectives_of_the_docstring(self):
        entry = {'gap': 0.5, 'gap_sum': 20.0}
        nll_chosen, nll_twin = torch.tensor(1.5, requires_grad=True), torch.tensor(1.2, requires_grad=True)
        loss, parts = pref_driver.pair_loss(nll_chosen, nll_twin, (10, 8), entry, 'margin',
                                            {'margin_weight': 2.0, 'margin_target': {'my-zh': 0.1}}, 'my-zh')
        # gap = -1.5 + 1.2 = -0.3; hinge = 0.1 + 0.3 = 0.4; loss = 1.5 + 2 * 0.4
        self.assertAlmostEqual(float(loss), 2.3, places=6)
        self.assertEqual([parts[k] for k in ('translation', 'active', 'start_gap')], [1.5, True, 0.5])
        self.assertAlmostEqual(parts['margin'], 0.4, places=5)
        self.assertAlmostEqual(parts['gap'], -0.3, places=5)
        loss.backward()
        # d loss / d nll = (1 + w, -w): the chosen translation is pushed up, the twin down
        self.assertEqual((float(nll_chosen.grad), float(nll_twin.grad)), (3.0, -2.0))
        loss, parts = pref_driver.pair_loss(torch.tensor(1.0), torch.tensor(2.0), (5, 4), entry, 'margin',
                                            {'margin_weight': 1.0, 'margin_target': {'my-zh': 0.5}}, 'my-zh')
        self.assertEqual((float(loss), parts['active']), (1.0, False))          # gap 1.0 above the target
        # DPO: change = (5 * -1.0 - 4 * -2.0) - 20 = -17 under the reference; loss = softplus(0.1 * 17)
        loss, parts = pref_driver.pair_loss(torch.tensor(1.0), torch.tensor(2.0), (5, 4), entry, 'dpo',
                                            {'beta': 0.1}, 'zh-my')
        self.assertAlmostEqual(float(loss), 1.867786, places=5)
        self.assertEqual((parts['active'], parts['gap_sum_change']), (True, -17.0))
        self.assertEqual((parts['logp_chosen'], parts['logp_rejected']), (-1.0, -2.0))

    def test_the_reference_pass_is_bound_to_the_panel_and_the_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            panel = pref_panel()
            start = start_from(tmp)
            reference = reference_of(panel, start)
            self.assertEqual((reference['status'], len(reference['pairs'])), ('REFERENCE_PASS_COMPLETE', 16))
            self.assertEqual(sorted(reference['by_chosen']), sorted(p['chosen'] for p in panel['pairs']))
            self.assertEqual(reference['margin_targets'], pref_driver.margin_targets(reference['pairs']))
            self.assertTrue(all(r['tokens'] == 5 and r['rejected_tokens'] == 5 for r in reference['pairs']))
            pref_driver.validate_reference(reference, panel, start['sha256'])
            with self.assertRaisesRegex(ValueError, 'panel and the start'):
                pref_driver.validate_reference(reference, panel, '0' * 64)
            without = dict(reference, by_chosen={k: v for k, v in list(reference['by_chosen'].items())[:15]})
            with self.assertRaisesRegex(ValueError, 'cover every pair'):
                pref_driver.validate_reference(without, panel, start['sha256'])
            moved = dict(reference, by_chosen=dict(reference['by_chosen']))
            first = next(iter(moved['by_chosen']))
            moved['by_chosen'][first] = dict(moved['by_chosen'][first], tokens=4)
            with self.assertRaisesRegex(ValueError, 'does not match its pair'):
                pref_driver.validate_reference(moved, panel, start['sha256'])
            with self.assertRaisesRegex(ValueError, 'not the medians'):
                pref_driver.validate_reference(dict(reference, margin_targets={'my-zh': 9.0, 'zh-my': 9.0}),
                                               panel, start['sha256'])


class PreferenceDriverTests(unittest.TestCase):
    """The B03 training loop on the toy model."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.panel = pref_panel()
        cls.start = start_from(cls.tmp.name)
        cls.reference = reference_of(cls.panel, cls.start)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_arm(self, name, arm, **extra):
        hidden, logits, frozen = binding()
        config = settings(arm, self.reference['margin_targets'] if arm == 'margin' else None)
        return pref_driver.run_preference(
            Path(self.tmp.name) / name, self.panel, adapter(), hidden, logits, arm=arm,
            schedule=pref_rows.schedule(self.panel, arm, steps=8), start=self.start, guard=lambda: None,
            frozen_identity=frozen, expected_frozen=frozen(), eos=0, device='cpu', source_commit=COMMIT,
            dataset_manifest_sha256=PANEL, config=config,
            **dict(extra, **({'reference': self.reference} if 'reference' not in extra else {})))

    def test_every_arm_trains_its_own_objective_and_ends_with_verified_checkpoints(self):
        expected = {'ce': (0, 'ce_loss'), 'margin': (2, 'margin_loss'), 'dpo': (2, 'preference_loss')}
        for arm, (pairs, term) in expected.items():
            result = self.run_arm(arm, arm)
            self.assertEqual(result['status'], 'DEVELOPMENT_TRAINING_TERMINAL')
            self.assertEqual([(c['step'], c['reload_verified']) for c in result['checkpoints']],
                             [(132, True), (136, True)])
            # The start (128 R5 updates of four samples) plus this run's eight updates.
            self.assertEqual((result['totals']['optimizer_steps'], result['totals']['micro_steps']),
                             (136, 128 * 4 + 8 * (4 if arm == 'ce' else 2)))
            self.assertEqual(result['schedule']['passes'], 32)
            for record in result['steps']:
                self.assertEqual(record['pairs'], pairs)
                self.assertGreaterEqual(record[term], 0.0)       # a hinge can be at rest in one update
                self.assertAlmostEqual(record['train_loss'], sum(record['micro_losses']) / (4 if arm == 'ce' else 2),
                                       places=6)
                self.assertTrue(all(('rejected_tokens' in m) == (arm != 'ce') for m in record['micro_samples']))
                self.assertTrue(all(m['semantic_difference'] == 'number' for m in record['micro_samples']
                                    if 'rejected_tokens' in m))
            if arm == 'margin':
                # A pair's loss is its cross-entropy plus the hinge on its gap; the hinge is at
                # rest once the gap reaches the target (the median gap under the start).
                target = result['config']['margin_target']
                for record in result['steps']:
                    self.assertTrue(0 <= record['pairs_active'] <= 2)
                    self.assertEqual(record['pairs_active'], sum(m['active'] for m in record['micro_samples']))
                    # The loss of an update is the cross-entropy of its two chosen rows plus
                    # the mean hinge; a gap at or above the target leaves the hinge at rest.
                    self.assertAlmostEqual(record['train_loss'], record['ce_loss'] + record['margin_loss'], places=5)
                    for m in record['micro_samples']:
                        if 'rejected_tokens' in m:
                            self.assertEqual(m['active'], m['gap'] < target[m['direction']])
            else:
                self.assertGreater(sum(record[term] for record in result['steps']), 0.0)
            saved = torch.load(Path(self.tmp.name) / arm / 'B01' / '136.pt', weights_only=True)
            self.assertEqual((saved['stage_arm'], saved['stage_updates']), (arm, 8))
            self.assertEqual(saved['dataset_manifest_sha256'], PANEL)

    def test_plain_ce_does_not_require_a_reference_pass(self):
        result = self.run_arm('ce-without-reference', 'ce', reference=None)
        self.assertEqual(result['segment']['last_update'], 8)
        start_micro = torch.load(self.start['path'], weights_only=True)['totals']['micro_steps']
        weights = len(pref_rows.schedule(self.panel, 'ce', steps=8)[0])
        self.assertEqual(result['totals']['micro_steps'], start_micro + 8 * weights)
        self.assertEqual(result['config']['initial_optimizer_steps'], 8)

    def test_the_same_schedule_and_reference_end_in_the_same_adapter(self):
        first = self.run_arm('again-1', 'dpo')
        second = self.run_arm('again-2', 'dpo')
        self.assertEqual(first['checkpoints'][-1]['adapter_identity'], second['checkpoints'][-1]['adapter_identity'])

    def test_the_checks_run_before_anything(self):
        hidden, logits, frozen = binding()
        common = dict(arm='margin', start=self.start, guard=lambda: None, frozen_identity=frozen,
                      expected_frozen=frozen(), eos=0, device='cpu', source_commit=COMMIT,
                      dataset_manifest_sha256=PANEL, reference=self.reference)
        schedule = pref_rows.schedule(self.panel, 'margin', steps=8)
        with self.assertRaisesRegex(ValueError, 'margin targets of the configuration'):
            pref_driver.run_preference(Path(self.tmp.name) / 'x1', self.panel, adapter(), hidden, logits,
                                       schedule=schedule, config=settings('margin', {'my-zh': 0.0, 'zh-my': 0.0}),
                                       **common)
        with self.assertRaisesRegex(ValueError, 'updates of the arm'):
            pref_driver.run_preference(Path(self.tmp.name) / 'x2', self.panel, adapter(), hidden, logits,
                                       schedule=schedule[:-1], config=settings('margin', self.reference['margin_targets']),
                                       **common)
        short_reference = dict(self.reference, by_chosen={k: v for k, v in list(self.reference['by_chosen'].items())[:15]})
        with self.assertRaisesRegex(ValueError, 'cover the schedule'):
            pref_driver.run_preference(Path(self.tmp.name) / 'x3', self.panel, adapter(), hidden, logits,
                                       schedule=schedule, config=settings('margin', short_reference['margin_targets']),
                                       **dict(common, reference=short_reference))
        with self.assertRaisesRegex(ValueError, 'stop after'):
            pref_driver.run_preference(Path(self.tmp.name) / 'x4', self.panel, adapter(), hidden, logits,
                                       schedule=schedule, config=settings('margin', self.reference['margin_targets']),
                                       stop_after=3, **common)
        self.assertFalse(any((Path(self.tmp.name) / name).exists() for name in ('x1', 'x2', 'x3', 'x4')))

        def failing_guard():
            raise RuntimeError('lease lost')

        with self.assertRaisesRegex(RuntimeError, 'lease lost'):
            pref_driver.run_preference(Path(self.tmp.name) / 'x5', self.panel, adapter(), hidden, logits,
                                       schedule=schedule, config=settings('margin', self.reference['margin_targets']),
                                       **dict(common, guard=failing_guard))
        # A run that fails after it started leaves its record and is never replayed.
        failed = json.loads((Path(self.tmp.name) / 'x5' / 'terminal.json').read_bytes())
        self.assertEqual((failed['status'], failed['phase']), ('FAILED_NO_REPLAY', 'LOAD_START'))
        with self.assertRaises(FileExistsError):
            pref_driver.run_preference(Path(self.tmp.name) / 'x5', self.panel, adapter(), hidden, logits,
                                       schedule=schedule, config=settings('margin', self.reference['margin_targets']),
                                       **common)


if __name__ == '__main__':
    unittest.main()
