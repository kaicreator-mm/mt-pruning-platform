import hashlib
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r4/l02', 'scripts/r38_r5/b01', 'scripts/r38_r6/b01', 'scripts/r38_r6/b02',
           'tests/r38_r5/b01', 'tests/r38_r6/b01'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import torch

import b01_driver
import distill_driver
import stage2_driver
from adapter import MultiLayerOutputAdapter
from response_ce import response_ce
from response_kd import response_kd
from test_b01_driver import CONFIG, LAYERS, MANIFEST, binding, make_rows
from test_stage2_driver import stage_panel

ARM = 'toy'
SHORT = dict(stage2_driver.STAGE, initial_optimizer_steps=8, checkpoint_interval=4)
DIRECTIONS = ('my-zh', 'zh-my')


def adapter():
    return MultiLayerOutputAdapter(8, LAYERS, rank=2, alpha=4)


def teacher_twin(row):
    """The same prompt with another last target token, and a teacher distribution over the
    token and its neighbour at every position."""
    ids = list(row['ids'])
    ids[-1] = (ids[-1] + 1) % 16
    if ids[-1] == 0:                           # never the toy EOS
        ids[-1] = 2
    return dict(row, ids=ids, group='KD_' + row['group'], origin='K128_TEACHER_TOKENS',
                token_record_sha256=b01_driver.digest_ids(ids),
                teacher_ids=[[t, (t + 1) % 16] for t in ids[row['start']:]],
                teacher_probs=[[0.9, 0.1]] * (len(ids) - row['start']))


def kd_panel():
    """The toy stage panel with half of the sources of every direction taught by the teacher
    (their rows carry a distribution) and half by their reference."""
    panel = stage_panel()
    references = {row['token_record_sha256'] for row in panel['train']}
    rows, twins = [], set()
    for direction in DIRECTIONS:
        sources = [row for row in panel['train'] if row['direction'] == direction]
        for position, row in enumerate(sources):
            twin = teacher_twin(row) if position % 2 else None
            # A twin must not meet any other row's token record.
            if (twin is not None and twin['token_record_sha256'] not in references
                    and twin['token_record_sha256'] not in twins):
                rows.append(twin)                      # taught by the teacher
                twins.add(twin['token_record_sha256'])
            else:
                rows.append(dict(row, origin='ALT_REFERENCE'))   # taught by its reference
    return dict(panel, train=rows)


def terms_of(row):
    return [('distillation', 1.0)] if 'teacher_ids' in row else [('translation', 1.0)]


def schedule_of(panel, steps=8):
    """Every update: one reference sample and one teacher sample per direction."""
    schedule = []
    queues = {}
    for direction in DIRECTIONS:
        rows = [row for row in panel['train'] if row['direction'] == direction]
        queues[direction] = ([row for row in rows if 'teacher_ids' not in row],
                             [row for row in rows if 'teacher_ids' in row])
    for step in range(steps):
        samples = []
        for references, teachers in queues.values():
            for pool in (references, teachers):
                row = pool[step % len(pool)]
                samples.append((row, terms_of(row)))
        schedule.append(samples)
    return schedule


class DistillDriverTests(unittest.TestCase):
    """The B02 training loop on the toy model."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.panel = kd_panel()
        hidden, logits, frozen = binding()
        b01_driver.run(Path(cls.tmp.name) / 'r5', make_rows(), adapter(), hidden, logits,
                       guard=lambda: None, frozen_identity=frozen, expected_frozen=frozen(), eos=0,
                       device='cpu', source_commit='c' * 40, dataset_manifest_sha256=MANIFEST,
                       training_config=CONFIG)
        path = Path(cls.tmp.name) / 'r5' / 'B01' / '128.pt'
        cls.start = {'path': path, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'step': 128,
                     'training_config_sha256': b01_driver.digest(CONFIG), 'dataset_manifest_sha256': MANIFEST}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_arm(self, name, schedule, **extra):
        hidden, logits, frozen = binding()
        return distill_driver.run_distillation(
            Path(self.tmp.name) / name, self.panel, adapter(), hidden, logits, arm=ARM, schedule=schedule,
            start=self.start, guard=lambda: None, frozen_identity=frozen, expected_frozen=frozen(), eos=0,
            device='cpu', source_commit='c' * 40, dataset_manifest_sha256='d' * 64, config=SHORT, **extra)

    def test_an_arm_trains_both_terms_and_ends_with_verified_checkpoints(self):
        result = self.run_arm('kd', schedule_of(self.panel))
        self.assertEqual(result['status'], 'DEVELOPMENT_TRAINING_TERMINAL')
        self.assertEqual([(c['step'], c['reload_verified']) for c in result['checkpoints']],
                         [(132, True), (136, True)])
        self.assertEqual(result['totals']['optimizer_steps'], 136)
        for record in result['steps']:
            counts = Counter(term for sample in record['micro_samples'] for term in sample['terms'])
            self.assertEqual((counts['translation'], counts['distillation']), (2, 2))
            self.assertGreater(record['kd_loss'], 0.0)
            self.assertGreater(record['ce_loss'], 0.0)
            self.assertAlmostEqual(record['train_loss'], sum(record['micro_losses']) / 4, places=6)
        self.assertEqual(result['schedule']['term_sets'], {'distillation': 16, 'translation': 16})
        saved = torch.load(Path(self.tmp.name) / 'kd' / 'B01' / '136.pt', weights_only=True)
        # A checkpoint carries the arm and its update count, as a stage checkpoint does.
        self.assertEqual((saved['stage_arm'], saved['stage_updates']), (ARM, 8))

    def test_the_same_schedule_ends_in_the_same_adapter(self):
        first = self.run_arm('again-1', schedule_of(self.panel))
        second = self.run_arm('again-2', schedule_of(self.panel))
        self.assertEqual(first['checkpoints'][-1]['adapter_identity'],
                         second['checkpoints'][-1]['adapter_identity'])
        self.assertNotEqual(first['checkpoint_sha256'], second['checkpoint_sha256'])   # timings differ

    def test_the_schedule_is_checked_before_anything_runs(self):
        good = schedule_of(self.panel)
        with self.assertRaisesRegex(ValueError, 'updates of the stage'):
            distill_driver.validate_schedule(good[:-1], self.panel, SHORT)
        with self.assertRaisesRegex(ValueError, 'same number of samples'):
            distill_driver.validate_schedule(good[:-1] + [good[-1][:3]], self.panel, SHORT)
        uneven = [list(update) for update in good]
        uneven[0] = [uneven[0][0]] * 4                 # four samples of one row, so of one direction
        with self.assertRaisesRegex(ValueError, 'half of its samples'):
            distill_driver.validate_schedule(uneven, self.panel, SHORT)
        reference = next(row for row in self.panel['train'] if 'teacher_ids' not in row)
        updates = SHORT['initial_optimizer_steps']
        with self.assertRaisesRegex(ValueError, 'teacher distribution'):
            distill_driver.validate_schedule([[(reference, [('distillation', 1.0)])] * 4] * updates,
                                             self.panel, SHORT)
        with self.assertRaisesRegex(ValueError, 'coefficients'):
            distill_driver.validate_schedule([[(reference, [('translation', 0.5)])] * 4] * updates,
                                             self.panel, SHORT)
        with self.assertRaisesRegex(ValueError, 'not a training row'):
            distill_driver.validate_schedule([[(dict(reference), [('translation', 1.0)])] * 4] * updates,
                                             self.panel, SHORT)

    def test_a_mixed_sample_is_the_weighted_sum_of_its_terms(self):
        row = next(row for row in self.panel['train'] if 'teacher_ids' in row)
        tensors = distill_driver.tensors_of(row, torch.device('cpu'))
        hidden, logits, _ = binding()
        state = hidden(adapter(), tensors['ids'], True)
        loss, parts = distill_driver.sample_loss(row, tensors, [('translation', 0.25), ('distillation', 0.75)],
                                                 state, logits, temperature=1.0)
        ce = response_ce(state, tensors['ids'], row['start'], logits)
        kd = response_kd(state, tensors['ids'], row['start'], tensors['teacher_ids'],
                         tensors['teacher_probs'], logits)
        self.assertAlmostEqual(float(loss.detach()), float(0.25 * ce + 0.75 * kd), places=6)
        self.assertEqual(sorted(parts), ['distillation', 'translation'])


if __name__ == '__main__':
    unittest.main()
