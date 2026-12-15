import hashlib
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for rel in ('scripts/r38_r4/l02', 'scripts/r38_r5/b01', 'scripts/r38_r6/b01', 'tests/r38_r5/b01'):
    sys.path.insert(0, str(ROOT / rel))

import torch

import b01_driver
import stage2_driver
from adapter import MultiLayerOutputAdapter
from test_b01_driver import CONFIG, LAYERS, MANIFEST, binding, make_rows

POOLS = stage2_driver.POOLS


def stage_panel():
    """The toy R5 panel with all four pools equally present in each direction and a
    row-specific last target token, so that sampling changes the gradients."""
    panel = make_rows()
    for index, row in enumerate(panel['train']):
        row['pool'] = POOLS[(index // 2) % 4]
        row['ids'] = row['ids'][:-1] + [8 + index % 8]
        row['origin'] = 'ALT_REFERENCE' if index % 3 else 'K128_TEACHER_TOKENS'
    return panel


def adapter():
    return MultiLayerOutputAdapter(8, LAYERS, rank=2, alpha=4)


def start_from(tmp, name='r5'):
    """A toy R5 run whose final checkpoint is the stage start."""
    hidden, logits, frozen = binding()
    b01_driver.run(Path(tmp) / name, make_rows(), adapter(), hidden, logits, guard=lambda: None,
                   frozen_identity=frozen, expected_frozen=frozen(), eos=0, device='cpu',
                   source_commit='c' * 40, dataset_manifest_sha256=MANIFEST, training_config=CONFIG)
    path = Path(tmp) / name / 'B01' / '128.pt'
    return {'path': path, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'step': 128,
            'training_config_sha256': b01_driver.digest(CONFIG), 'dataset_manifest_sha256': MANIFEST}


def stage(out, panel, arm, start, **extra):
    hidden, logits, frozen = binding()
    return stage2_driver.run_stage(
        out, panel, adapter(), hidden, logits, arm=arm, start=start, guard=lambda: None,
        frozen_identity=frozen, expected_frozen=frozen(), eos=0, device='cpu',
        source_commit='c' * 40, dataset_manifest_sha256='d' * 64,
        stage_config=extra.pop('stage_config', dict(stage2_driver.STAGE)), **extra)


class ScheduleTests(unittest.TestCase):
    def test_curriculum_follows_the_mix_inside_each_direction_and_uniform_is_flat(self):
        rows = stage_panel()['train']
        curriculum = stage2_driver.stage_schedule(rows, 'curriculum')
        uniform = stage2_driver.stage_schedule(rows, 'uniform')
        self.assertEqual((len(curriculum), len(uniform)), (512, 512))
        for schedule in (curriculum, uniform):
            # Every update: four samples, two per direction.
            for step in range(128):
                micro = schedule[4 * step:4 * step + 4]
                self.assertEqual(Counter(r['direction'] for r in micro), {'my-zh': 2, 'zh-my': 2})
            self.assertTrue(all(row in rows for row in schedule))
        self.assertEqual(curriculum, stage2_driver.stage_schedule(rows, 'curriculum'))  # seeded
        for direction in ('my-zh', 'zh-my'):
            pools = Counter(r['pool'] for r in curriculum if r['direction'] == direction)
            self.assertEqual(sum(pools.values()), 256)
            for pool in POOLS:
                # 16 rows per pool and direction, cap 8: 35% of 256 needs 90 draws, 16 rows give 128.
                self.assertLessEqual(abs(pools[pool] - 256 * stage2_driver.MIX[pool]), 1.0, pool)
            counts = Counter(r['token_record_sha256'] for r in uniform if r['direction'] == direction)
            self.assertEqual(max(counts.values()) - min(counts.values()), 0)  # 256 draws, 64 rows

    def test_a_small_pool_is_not_repeated_past_the_cap(self):
        rows = stage_panel()['train']
        for row in rows:
            if row['pool'] == 'persistent_errors' and row['direction'] == 'my-zh':
                row['pool'] = 'normal_translation'
        rows[0]['pool'] = 'persistent_errors'  # the only my-zh row left in that pool
        schedule = stage2_driver.stage_schedule(rows, 'curriculum')
        mine = [r for r in schedule if r['direction'] == 'my-zh']
        # One row carries the whole pool: its cap bounds the pool, the rest flows to the others.
        self.assertLessEqual(max(Counter(r['token_record_sha256'] for r in schedule).values()),
                             stage2_driver.STAGE['max_row_repeats'])
        self.assertEqual(sum(r['pool'] == 'persistent_errors' for r in mine),
                         stage2_driver.STAGE['max_row_repeats'])
        self.assertEqual(len(mine), 256)
        # 64 rows per direction times three draws cannot fill 256 draws.
        with self.assertRaisesRegex(ValueError, 'too few rows'):
            stage2_driver.stage_schedule(rows, 'curriculum', cap=3)

    def test_learning_rate_is_the_r5_shape_at_a_third_of_the_peak(self):
        for update in (1, 6, 64, 128):
            self.assertAlmostEqual(
                stage2_driver.stage_learning_rate(update, 1e-4, 128, 6, 1.0),
                b01_driver.learning_rate(update, 1e-4))
        self.assertAlmostEqual(stage2_driver.stage_learning_rate(6, 1e-4, 128, 6, 0.3), 3e-5)
        self.assertGreater(stage2_driver.stage_learning_rate(128, 1e-4, 128, 6, 0.3), 0)


class StageTests(unittest.TestCase):
    def test_stage_inherits_the_optimizer_state_and_reproduces_the_r5_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            start = start_from(tmp)
            r5 = torch.load(start['path'], map_location='cpu', weights_only=True)
            result = stage(Path(tmp) / 'a2', stage_panel(), 'curriculum', start)
            self.assertEqual(result['status'], 'DEVELOPMENT_TRAINING_TERMINAL')
            self.assertEqual([c['step'] for c in result['checkpoints']], [192, 256])
            self.assertEqual(result['start_step'], 128)
            self.assertEqual(result['totals']['optimizer_steps'], 256)
            self.assertEqual(result['totals']['micro_steps'], 1024)
            self.assertEqual(result['probe']['before'], r5['validation_result']['after'])
            self.assertAlmostEqual(max(s['learning_rate'] for s in result['steps']), 3e-5)
            self.assertTrue(all(len(s['micro_samples']) == 4 for s in result['steps']))
            self.assertEqual({m['pool'] for s in result['steps'] for m in s['micro_samples']}, set(POOLS))
            final = torch.load(Path(tmp) / 'a2/B01/256.pt', map_location='cpu', weights_only=True)
            self.assertEqual(final['stage_arm'], 'curriculum')
            self.assertEqual(final['stage1_training_config_sha256'], b01_driver.digest(CONFIG))
            # AdamW moments and per-parameter step counts continue from the R5 checkpoint.
            for index, state in final['optimizer']['state'].items():
                self.assertEqual(int(state['step']), 256)
                self.assertFalse(torch.equal(state['exp_avg'],
                                              r5['optimizer']['state'][index]['exp_avg']))
            self.assertFalse((Path(tmp) / 'a2/B01/064.pt').exists())
            # Same start, same size, another sampling: another model.
            other = stage(Path(tmp) / 'a1', stage_panel(), 'uniform', start)
            self.assertEqual(other['totals'], result['totals'])
            self.assertNotEqual(other['final_reload']['adapter_identity'],
                                result['final_reload']['adapter_identity'])
            self.assertEqual(other['schedule']['pools']['my-zh:persistent_errors'], 64)

    def test_the_start_is_authenticated_and_a_refusal_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            start = start_from(tmp)
            middle = Path(tmp) / 'r5/B01/064.pt'
            bad = dict(start, path=middle, sha256=hashlib.sha256(middle.read_bytes()).hexdigest())
            with self.assertRaisesRegex(RuntimeError, 'identity mismatch'):
                stage(Path(tmp) / 'wrong-step', stage_panel(), 'uniform', bad)  # not the final checkpoint
            with self.assertRaisesRegex(RuntimeError, 'hash drift'):
                stage(Path(tmp) / 'wrong-hash', stage_panel(), 'uniform', dict(start, sha256='0' * 64))
            with self.assertRaisesRegex(RuntimeError, 'identity mismatch'):
                stage(Path(tmp) / 'wrong-config', stage_panel(), 'uniform',
                      dict(start, training_config_sha256='f' * 64))
            for name, phase in (('wrong-step', 'LOAD_START'), ('wrong-hash', 'LOAD_START'),
                                ('wrong-config', 'LOAD_START')):
                terminal = json.loads((Path(tmp) / name / 'terminal.json').read_text(encoding='utf-8'))
                self.assertEqual((terminal['status'], terminal['phase']), ('FAILED_NO_REPLAY', phase))
            with self.assertRaises(FileExistsError):
                stage(Path(tmp) / 'wrong-step', stage_panel(), 'uniform', start)  # no replay

    def test_row_and_config_guards(self):
        panel = stage_panel()
        for row in panel['train']:
            if row['pool'] == 'retention' and row['direction'] == 'zh-my':
                row['pool'] = 'normal_translation'
        with tempfile.TemporaryDirectory() as tmp:
            start = start_from(tmp)
            with self.assertRaisesRegex(ValueError, 'every pool needs training rows'):
                stage(Path(tmp) / 'a2', panel, 'curriculum', start)
            with self.assertRaisesRegex(ValueError, 'repeat cap'):
                stage(Path(tmp) / 'cap', stage_panel(), 'uniform', start,
                      stage_config=dict(stage2_driver.STAGE, max_row_repeats=3))
            broken = stage_panel()
            broken['train'][0]['pool'] = 'unknown'
            with self.assertRaisesRegex(ValueError, 'pool or origin'):
                stage2_driver.validate_stage_rows(broken, 'uniform')
            duplicate = stage_panel()
            duplicate['train'][1]['token_record_sha256'] = duplicate['train'][0]['token_record_sha256']
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                stage2_driver.validate_stage_rows(duplicate, 'uniform')
            overlap = stage_panel()
            overlap['train'][0]['group'] = overlap['probe'][0]['group']
            with self.assertRaisesRegex(ValueError, 'isolation'):
                stage2_driver.validate_stage_rows(overlap, 'uniform')
            self.assertFalse((Path(tmp) / 'a2').exists())


if __name__ == '__main__':
    unittest.main()
