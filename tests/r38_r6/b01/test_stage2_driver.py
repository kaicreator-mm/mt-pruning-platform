import hashlib
import json
import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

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

    def test_segments_compose_into_the_uninterrupted_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            start = start_from(tmp)
            whole = stage(Path(tmp) / 'whole', stage_panel(), 'curriculum', start)
            self.assertEqual(whole['segment'], {'first_update': 1, 'last_update': 128,
                                                'stop_after': 128, 'complete_stage': True})
            self.assertIsNone(whole['resumed_from'])
            first = stage(Path(tmp) / 'first', stage_panel(), 'curriculum', start, stop_after=64)
            self.assertEqual(first['status'], 'DEVELOPMENT_TRAINING_SEGMENT_END')
            self.assertEqual([c['step'] for c in first['checkpoints']], [192])
            self.assertEqual(first['totals']['optimizer_steps'], 192)
            self.assertFalse((Path(tmp) / 'first/B01/256.pt').exists())
            path = Path(tmp) / 'first/B01/192.pt'
            resume = {'path': path, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                      'step': 192, 'arm': 'curriculum'}
            second = stage(Path(tmp) / 'second', stage_panel(), 'curriculum', start, resume=resume)
            self.assertEqual(second['status'], 'DEVELOPMENT_TRAINING_TERMINAL')
            self.assertEqual(second['segment'], {'first_update': 65, 'last_update': 128,
                                                 'stop_after': 128, 'complete_stage': True})
            self.assertEqual([c['step'] for c in second['checkpoints']], [256])
            self.assertEqual(second['probe']['before'], first['probe']['after'])
            self.assertEqual(second['probe']['r5_base'], whole['probe']['r5_base'])
            self.assertEqual(second['totals'], whole['totals'])
            self.assertEqual([s['step'] for s in second['steps']], list(range(193, 257)))
            # The composed stage is the uninterrupted one: same records, same final adapter.
            keys = ('learning_rate', 'train_loss', 'micro_losses', 'gradient_norm',
                    'adapter_change_norm', 'micro_samples', 'train_tokens')
            for one_shot, composed in zip(whole['steps'][64:], second['steps']):
                self.assertEqual({k: one_shot[k] for k in keys}, {k: composed[k] for k in keys})

            def final(run):
                return torch.load(Path(tmp) / run / 'B01/256.pt', map_location='cpu', weights_only=True)
            for name, value in final('whole')['adapter'].items():
                self.assertTrue(torch.equal(value, final('second')['adapter'][name]), name)
            self.assertEqual(whole['final_reload']['adapter_identity'],
                             second['final_reload']['adapter_identity'])

            # A segment continues only from a verified checkpoint of its own arm and stage.
            with self.assertRaisesRegex(RuntimeError, 'segment identity mismatch'):
                stage(Path(tmp) / 'other-arm', stage_panel(), 'uniform', start,
                      resume=dict(resume, arm='uniform'))
            with self.assertRaisesRegex(RuntimeError, 'hash drift'):
                stage(Path(tmp) / 'wrong-hash', stage_panel(), 'curriculum', start,
                      resume=dict(resume, sha256='0' * 64))
            # The start was written by the commit its training receipt names, which is not
            # the commit of this run; another name for it is refused.
            other = stage(Path(tmp) / 'other-commit', stage_panel(), 'curriculum',
                          dict(start, source_commit='c' * 40))
            self.assertEqual(other['totals']['optimizer_steps'], 256)
            with self.assertRaisesRegex(RuntimeError, 'stage start identity mismatch'):
                stage(Path(tmp) / 'wrong-commit', stage_panel(), 'curriculum',
                      dict(start, source_commit='e' * 40))
            # A stage checkpoint is not an R5 start.
            with self.assertRaisesRegex(RuntimeError, 'stage start identity mismatch'):
                stage(Path(tmp) / 'stage-as-start', stage_panel(), 'curriculum',
                      dict(start, path=path, sha256=resume['sha256'], step=192))
            for number, (bad, stop) in enumerate(((dict(resume, step=128), None),
                                                  (dict(resume, arm='uniform'), None),
                                                  (None, 65), (None, 192), (None, 0))):
                with self.assertRaises(ValueError):
                    stage(Path(tmp) / ('guard-%d' % number), stage_panel(), 'curriculum', start,
                          stop_after=stop, resume=bad)
            self.assertFalse((Path(tmp) / 'guard-0').exists())

    def test_the_start_accepts_the_frozen_identity_of_another_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            start = start_from(tmp)
            saved = torch.load(start['path'], map_location='cpu', weights_only=True)
            # The real identity pairs a weight checksum with storage entries of
            # (name, object id, data pointer, version); ids and pointers differ per process.
            saved['model_identity'] = ('b' * 64, (('emb', 1, 2, 0), ('head', 3, 4, 0)))
            moved = Path(tmp) / 'moved.pt'
            torch.save(saved, moved)

            def load(identity):
                return stage2_driver.load_start(
                    adapter(), moved, expected_sha256=hashlib.sha256(moved.read_bytes()).hexdigest(),
                    expected_step=128, stage1_config_sha256=b01_driver.digest(CONFIG),
                    stage1_dataset_sha256=MANIFEST, source_commit='c' * 40, model_identity=identity,
                    lr=0.0001, weight_decay=0.01)[0]

            fresh = load(('b' * 64, (('emb', 900, 800, 0), ('head', 700, 600, 0))))
            self.assertEqual(b01_driver._adapter_identity(fresh), saved['adapter_identity'])
            for other in (('b' * 64, (('emb', 900, 800, 0), ('head', 700, 600, 1))),  # version moved
                          ('c' * 64, (('emb', 900, 800, 0), ('head', 700, 600, 0))),  # other weights
                          ('b' * 64, (('head', 900, 800, 0), ('emb', 700, 600, 0))),  # other order
                          'frozen'):  # not the structured identity
                with self.assertRaisesRegex(RuntimeError, 'identity mismatch'):
                    load(other)

    def test_the_repeat_arm_is_the_r5_recipe_again_from_step_128(self):
        rows = make_rows()['train']
        # Pass n of the R5 list is the seeded reshuffle b01_driver.train_schedule draws;
        # steps 1-128 used passes 0-3, so rung 3 uses passes 4-7 and nothing else.
        self.assertEqual(stage2_driver.repeat_schedule(rows, steps=96, first=1),
                         b01_driver.train_schedule(rows)[len(rows):])
        schedule = stage2_driver.repeat_schedule(rows)
        self.assertEqual((len(schedule), len(rows) * 4), (512, 512))
        for number in range(4):
            self.assertEqual(schedule[number * len(rows):(number + 1) * len(rows)],
                             random.Random(42 + 4 + number).sample(rows, len(rows)))
        self.assertEqual(sorted(map(id, schedule)), sorted(list(map(id, rows)) * 4))  # same objects
        with tempfile.TemporaryDirectory() as tmp:
            start = start_from(tmp)
            panel = make_rows()  # R5 rows: no pool, no origin
            self.assertNotIn('pool', panel['train'][0])
            config = dict(stage2_driver.RUNG, initial_optimizer_steps=32)
            result = stage2_driver.run_stage(
                Path(tmp) / 'rung3', panel, adapter(), *binding()[:2], arm='repeat', start=start,
                guard=lambda: None, frozen_identity=binding()[2], expected_frozen=binding()[2](),
                eos=0, device='cpu', source_commit='c' * 40, dataset_manifest_sha256=MANIFEST,
                stage_config=config)
            self.assertEqual((result['status'], result['stage'], result['segment']['complete_stage']),
                             ('DEVELOPMENT_TRAINING_TERMINAL', 'R38_R5_B01_RUNG_3', True))
            self.assertEqual([c['step'] for c in result['checkpoints']], [160])
            self.assertEqual(result['totals']['optimizer_steps'], 160)
            self.assertEqual(set(result['schedule']['pools']), {'my-zh:repeat', 'zh-my:repeat'})
            self.assertAlmostEqual(max(s['learning_rate'] for s in result['steps']), 1e-4)
            self.assertTrue(all(m['pool'] == 'repeat' and m['origin'] == 'ALT_REFERENCE'
                                for s in result['steps'] for m in s['micro_samples']))
            # The stage arms still refuse rows without pools.
            with self.assertRaisesRegex(ValueError, 'pool or origin'):
                stage2_driver.validate_stage_rows(panel, 'uniform')
            with self.assertRaisesRegex(ValueError, 'whole passes'):
                stage2_driver.repeat_schedule(rows, steps=33)
            # The R5 sample list is a multiset: rung 3 takes it as it is, the stage arms do not.
            multiset = stage_panel()  # pooled rows, so that only the duplicate can be refused
            multiset['train'].append(dict(multiset['train'][0]))
            stage2_driver.validate_stage_rows(multiset, 'repeat')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                stage2_driver.validate_stage_rows(multiset, 'uniform')
            overlap = make_rows()
            overlap['train'].append(dict(overlap['train'][0], group=overlap['probe'][0]['group']))
            with self.assertRaisesRegex(ValueError, 'isolation'):
                stage2_driver.validate_stage_rows(overlap, 'repeat')

    def test_a_later_rung_starts_from_the_checkpoint_of_the_one_before(self):
        rows = make_rows()['train']
        with tempfile.TemporaryDirectory() as tmp:
            start = start_from(tmp)
            panel = make_rows()
            third = stage(Path(tmp) / 'rung3', panel, 'repeat', start,
                          stage_config=dict(stage2_driver.RUNG))
            self.assertEqual([c['step'] for c in third['checkpoints']], [160, 192, 224, 256])
            # The checkpoint of a rung carries the rung's arm and configuration. The next rung
            # starts from it as a start: a new cosine, the next passes, from its first update.
            later = Path(tmp) / 'rung3/B01/256.pt'
            saved = torch.load(later, map_location='cpu', weights_only=True)
            self.assertEqual((saved['stage_arm'], saved['stage_updates'], saved['step']), ('repeat', 128, 256))
            config = dict(stage2_driver.RUNG_LONG, initial_optimizer_steps=64)
            ladder_start = {'path': later, 'sha256': hashlib.sha256(later.read_bytes()).hexdigest(),
                            'step': 256, 'training_config_sha256': b01_driver.digest(stage2_driver.RUNG),
                            'dataset_manifest_sha256': 'd' * 64,  # what the rung wrote (see `stage`)
                            'source_commit': 'c' * 40, 'stage_arm': 'repeat'}
            fourth = stage(Path(tmp) / 'rung4', panel, 'repeat', ladder_start, stage_config=config)
            self.assertEqual(fourth['stage'], 'R38_R5_B01_RUNG_4')
            self.assertEqual(fourth['segment'], {'first_update': 1, 'last_update': 64,
                                                 'stop_after': 64, 'complete_stage': True})
            self.assertEqual([c['step'] for c in fourth['checkpoints']], [320])
            self.assertEqual([s['step'] for s in fourth['steps']], list(range(257, 321)))
            self.assertAlmostEqual(fourth['steps'][0]['learning_rate'], 1e-4 / 6)  # warmup again
            self.assertAlmostEqual(max(s['learning_rate'] for s in fourth['steps']), 1e-4)
            self.assertEqual(fourth['totals']['optimizer_steps'], 320)
            self.assertEqual(fourth['probe']['before'], third['probe']['after'])
            self.assertEqual(fourth['probe']['r5_base'], third['probe']['r5_base'])
            # Steps 1-256 used passes 0-7: the fourth rung goes on with passes 8 and 9.
            self.assertEqual(
                [m['token_record_sha256'] for s in fourth['steps'] for m in s['micro_samples']],
                [row['token_record_sha256'] for number in (8, 9)
                 for row in random.Random(42 + number).sample(rows, len(rows))])
            # Without the rung's arm the same checkpoint is not a start of the ladder.
            with self.assertRaisesRegex(RuntimeError, 'stage start identity mismatch'):
                stage(Path(tmp) / 'as-r5', panel, 'repeat', {k: v for k, v in ladder_start.items()
                                                             if k != 'stage_arm'}, stage_config=config)
            # Only the end of a rung starts the next one.
            for step in (160, 192, 224):
                with self.assertRaisesRegex(ValueError, 'no rung'):
                    stage2_driver.rung_config(step)


class ArmIdentityTests(unittest.TestCase):
    def test_names_follow_the_arm_and_the_checkpoint_it_starts_from(self):
        import stage2_worker
        self.assertEqual(stage2_worker.checkpoints('repeat', 128), (160, 192, 224, 256))
        self.assertEqual(stage2_worker.checkpoints('repeat', 256), (320, 384, 448, 512))
        self.assertEqual(stage2_worker.checkpoints('uniform', 128), (192, 256))
        self.assertEqual(stage2_worker.checkpoints('curriculum', 384), (448, 512))
        # Which rung wrote a checkpoint: the original chain before rung 3, then by its start.
        self.assertEqual([stage2_worker.rung_start_of(s) for s in (128, 160, 256, 320, 384, 512)],
                         [None, 128, 128, 256, 256, 256])
        # The controller names batches without importing torch; the numbers are the driver's.
        for start, (steps, interval) in stage2_worker.RUNG_STARTS.items():
            config = stage2_driver.rung_config(start)
            self.assertEqual((config['initial_optimizer_steps'], config['checkpoint_interval']),
                             (steps, interval))
        self.assertEqual(stage2_worker.train_batch('repeat', 128, 1), 'r38-r5-b01-rung3-v1')
        self.assertEqual(stage2_worker.train_batch('repeat', 256, 2), 'r38-r5-b01-rung4-v2')
        self.assertEqual(stage2_worker.train_batch('uniform', 128, 3), 'r38-r6-b01-a1-uniform-v3')
        self.assertEqual(stage2_worker.label('repeat', 128, 'train'), 'MT_PRUNING_R38_R5_B01_RUNG3_TRAIN')
        self.assertEqual(stage2_worker.label('repeat', 256, 'generate'), 'MT_PRUNING_R38_R5_B01_RUNG4_GENERATE')
        self.assertEqual(stage2_worker.label('uniform', 128, 'difficulty'), 'MT_PRUNING_R38_R6_B01_DIFFICULTY')
        generate = dict(phase='generate', arm='repeat', r5_step=256, step=320, version=1)
        self.assertEqual(stage2_worker.resolve_batch(SimpleNamespace(**generate)),
                         'r38-r5-b01-generate-v4-s320')
        self.assertEqual(stage2_worker.resolve_batch(SimpleNamespace(**dict(generate, arm='uniform', step=192))),
                         'r38-r6-b01-generate-v1-a1-s192')
        self.assertEqual(stage2_worker.resolve_batch(SimpleNamespace(**dict(generate, phase='train'))),
                         'r38-r5-b01-rung4-v1')


class ArmRowsTests(unittest.TestCase):
    def test_both_panels_hand_the_driver_the_roles_themselves(self):
        import b01_worker
        import stage2_worker
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def frozen(name, panel, status):
                """A panel directory as the two builders write it: rows under a `rows` key."""
                out = root / name
                out.mkdir()
                raw = json.dumps(panel).encode('utf-8')
                (out / 'panel.json').write_bytes(raw)
                (out / 'preflight.json').write_text(json.dumps({
                    'status': status, 'panel_sha256': hashlib.sha256(raw).hexdigest(),
                    'source_hashes': {}}), encoding='utf-8')
                return panel, hashlib.sha256(raw).hexdigest()
            r5, r5_sha = frozen('r38-r5-b01-panel-v1', {'layers': LAYERS, 'rows': make_rows()},
                                'B01_PANEL_PREFLIGHT_PASS')
            stage, stage_sha = frozen('r38-r6-b01-stage-panel-v1',
                                      {'rows': stage_panel(), 'stage': {}}, stage2_worker.PANEL_STATUS)
            old_root, old_panel = stage2_worker.ROOT, b01_worker.PANEL
            stage2_worker.ROOT, b01_worker.PANEL = root, root / 'r38-r5-b01-panel-v1'
            try:
                for arm, whole, bound in (('repeat', r5, r5_sha), ('uniform', stage, stage_sha),
                                          ('curriculum', stage, stage_sha)):
                    rows, preflight = stage2_worker.arm_rows(SimpleNamespace(arm=arm, panel_version=1))
                    self.assertEqual(preflight['panel_sha256'], bound)
                    # The driver's first check, on what the worker hands it; the whole panel
                    # is refused, which is what the first lease would have met.
                    stage2_driver.validate_stage_rows(rows, arm)
                    with self.assertRaisesRegex(ValueError, 'fixed roles'):
                        stage2_driver.validate_stage_rows(whole, arm)
            finally:
                stage2_worker.ROOT, b01_worker.PANEL = old_root, old_panel


class ResumeEvidenceTests(unittest.TestCase):
    def test_a_segment_resumes_only_from_an_ended_segment_with_a_verified_reload(self):
        import stage2_worker
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'r38-r6-b01-a2-curriculum-v1'
            (source / 'run' / 'B01').mkdir(parents=True)
            checkpoint = source / 'run' / 'B01' / '192.pt'
            checkpoint.write_bytes(b'checkpoint-bytes')
            record = {'status': 'VERIFIED', 'arm': 'B01', 'step': 192, 'checkpoint_path': '192.pt',
                      'checkpoint_sha256': stage2_worker.l02_worker.sha256_file(checkpoint),
                      'optimizer_state_verified': True, 'adapter_identity': 'a' * 64}
            chain = {'phase': 'train', 'arm': 'curriculum', 'status': 'CHAIN_TERMINAL',
                     'source_commit': 'c' * 40}

            def write():
                (source / 'run' / 'B01' / 'reload-192.json').write_text(json.dumps(record), encoding='utf-8')
                (root / (source.name + '.chain_receipt.json')).write_text(json.dumps(chain), encoding='utf-8')
            args = SimpleNamespace(arm='curriculum', batch='r38-r6-b01-a2-curriculum-v2',
                                   resume_from=source.name, resume_step=192, source_commit='c' * 40,
                                   r5_step=128)
            old, stage2_worker.ROOT = stage2_worker.ROOT, root
            try:
                write()
                found = stage2_worker.stage_resume(args)
                self.assertEqual((found['batch'], found['step'], found['chain_status']),
                                 (source.name, 192, 'CHAIN_TERMINAL'))
                chain['status'] = 'CHAIN_FAILED_NO_REPLAY'  # a lease or the host ended it
                write()
                self.assertEqual(stage2_worker.stage_resume(args)['chain_status'], 'CHAIN_FAILED_NO_REPLAY')
                chain['status'], base_record = 'CHAIN_TERMINAL', dict(record)
                valid = dict(chain)  # copies: every case restores both files from its own values
                no_segment, no_evidence = 'no ended segment', 'reload evidence'
                cases = [
                    (no_segment, dict(valid, status='CONTROLLER_RESERVED'), base_record, source.name, False),
                    (no_segment, dict(valid, arm='uniform'), base_record, source.name, False),
                    (no_segment, dict(valid, phase='generate'), base_record, source.name, False),
                    (no_segment, dict(valid, source_commit='d' * 40), base_record, source.name, False),
                    (no_segment, valid, base_record, 'r38-r6-b01-a1-uniform-v1', False),  # other arm
                    (no_segment, valid, base_record, args.batch, False),  # the segment itself
                    (no_evidence, valid, dict(base_record, checkpoint_sha256='0' * 64), source.name, False),
                    (no_evidence, valid, dict(base_record, optimizer_state_verified=False), source.name, False),
                    (no_evidence, valid, dict(base_record, checkpoint_path='256.pt'), source.name, False),
                    (no_segment, valid, base_record, source.name, True),  # no reload record
                ]
                for expected, chain_case, record_case, resume_from, remove in cases:
                    chain.clear(), chain.update(chain_case)
                    record.clear(), record.update(record_case)
                    write()
                    if remove:
                        (source / 'run' / 'B01' / 'reload-192.json').unlink()
                    with self.assertRaisesRegex(RuntimeError, expected):
                        stage2_worker.stage_resume(
                            SimpleNamespace(**dict(args.__dict__, resume_from=resume_from)))
            finally:
                stage2_worker.ROOT = old


if __name__ == '__main__':
    unittest.main()
