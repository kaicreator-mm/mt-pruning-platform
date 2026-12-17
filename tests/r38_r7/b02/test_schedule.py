"""The B02 registration: budget, arms, data schedule and torch-free run entry."""
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r7', 'scripts/r38_r7/b02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import b02_analyze as analyze
import b02_schedule as schedule
import b02_worker as worker


def factory_rows():
    rows, number = [], 0
    for pool in schedule.POOLS:
        for direction in schedule.DIRECTIONS:
            for _ in range(50):
                rows.append({'sample_id': 'R7A01-%04d' % number, 'capability': pool, 'direction': direction,
                             'ids': [1, 2, 3], 'start': 2, 'response_ids': [4, 5],
                             'token_record_sha256': 't%d' % number})
                number += 1
    return rows


class ScheduleTests(unittest.TestCase):
    def test_budget_and_arms(self):
        for arm, spec in schedule.ARMS.items():
            self.assertEqual(spec['parameters'], schedule.BUDGET, arm)
            self.assertEqual(schedule.config(arm)['trainable_parameters'], 131072)
            self.assertEqual(schedule.config(arm)['scale'], 2.0)
        self.assertEqual((schedule.UPDATES, schedule.ACCUM, schedule.CHECKPOINTS), (64, 4, (32, 64)))
        with self.assertRaises(ValueError):
            schedule.config('F9')

    def test_plan_uses_each_row_once_with_balanced_updates(self):
        order = schedule.plan(factory_rows())
        self.assertEqual(len(order), 256)
        self.assertEqual(len({r['sample_id'] for r in order}), 256)
        updates = schedule.updates(order)
        self.assertEqual(len(updates), 64)
        for batch in updates:
            self.assertEqual(len(batch), 4)
            self.assertEqual(Counter(r['direction'] for r in batch), {'my-zh': 2, 'zh-my': 2})
            self.assertEqual(len({r['capability'] for r in batch}), 2)
        self.assertEqual([r['sample_id'] for r in order], [r['sample_id'] for r in schedule.plan(factory_rows())])

    def test_learning_rate(self):
        self.assertAlmostEqual(schedule.learning_rate(1), schedule.LR / 6)
        self.assertAlmostEqual(schedule.learning_rate(6), schedule.LR)
        self.assertLess(schedule.learning_rate(64), schedule.LR * 0.002)
        self.assertTrue(all(schedule.learning_rate(s) > 0 for s in range(1, 65)))

    def test_select_experts_by_mass_with_id_ties(self):
        mass = {'3': {'5': 10.0, '2': 10.0, '7': 3.0}, '8': {'0': 1.0}, '15': {'9': 2.0, '1': 2.0}, '31': {'4': 1.0}}
        self.assertEqual(schedule.select_experts(mass), {'3': [2, 5], '8': [0], '15': [1, 9], '31': [4]})

    def test_batch_names_and_arm_parsing(self):
        self.assertEqual(worker.resolve_batch(SimpleNamespace(phase='profile', version=2)), 'r38-r7-b02-profile-v2')
        self.assertEqual(worker.resolve_batch(SimpleNamespace(phase='train', arm='F3', version=1)),
                         'r38-r7-b02-train-f3-v1')
        self.assertEqual(worker.parse_arm('F4@32'), ('F4', 32))
        self.assertEqual(worker.parse_arm('F0'), ('F0', 0))
        with self.assertRaises(ValueError):
            worker.parse_arm('F3')
        with self.assertRaises(ValueError):
            worker.parse_arm('S0@8')

    def test_forwarding_round_trip(self):
        """The worker receives what the controller resolved: phase, version, arm and the batch."""
        control = worker.build_parser().parse_args(
            ['controller', '--source-commit', 'x', '--phase', 'train', '--arm', 'F3', '--version', '2',
             '--resume-version', '1', '--profile-version', '2', '--train-version', '2',
             '--deadline-minutes', '145', '--grouped', '--arms', 'F0'])
        control.batch = worker.resolve_batch(control)
        parsed = worker.build_parser().parse_args(['worker', '--source-commit', 'x'] + worker.forward(control))
        self.assertEqual((parsed.phase, parsed.version, parsed.arm, parsed.grouped, parsed.train_version),
                         ('train', 2, 'F3', True, 2))
        self.assertEqual((parsed.resume_version, parsed.deadline_minutes, parsed.profile_version), (1, 145, 2))
        self.assertEqual(worker.resolve_batch(parsed), control.batch)
        self.assertEqual(control.batch, 'r38-r7-b02-train-f3-v2')
        plain = worker.build_parser().parse_args(
            ['worker', '--source-commit', 'x'] + worker.forward(SimpleNamespace(**dict(
                {k: v for k, v in vars(control).items() if k not in ('batch',)},
                phase='generate', version=1, arm=None, arms=[], grouped=False))))
        self.assertEqual((plain.phase, plain.version, plain.arm, plain.arms, plain.grouped),
                         ('generate', 1, None, [], False))

    def test_modules_import_without_torch(self):
        for module in ('b02_worker', 'b02_analyze', 'b02_schedule', 'b02_driver'):
            code = 'import sys; sys.path[:0] = sys.argv[1:3]; import %s; print("torch" in sys.modules)' % module
            done = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(ROOT / 'scripts/r38_r7'),
                                   str(ROOT / 'scripts/r38_r7/b02')], capture_output=True, text=True)
            self.assertEqual((done.returncode, done.stdout.strip()), (0, 'False'), module + done.stderr)

    def test_analysis_pairs(self):
        self.assertEqual(analyze.PAIRS, {'F3': 'F0', 'F4': 'F0', 'F2': 'S0'})
        self.assertTrue(analyze.STATUS.endswith('SEE_SEMANTIC_REVIEW'))

    def test_each_arm_is_handed_to_its_own_path(self):
        """F2's attention adapter is one object on the plain path; the composite path of F3 and
        F4 takes (attention adapter, expert adapter)."""
        attention, expert = object(), object()
        self.assertIs(worker.argument('F2', attention), attention)
        self.assertIsNone(worker.argument('F2', None))
        self.assertEqual(worker.argument('F3', expert), (None, expert))
        self.assertEqual(worker.argument('F4', None), (None, None))

    def test_the_gate_reads_a_terminal_check_with_every_arm_equal(self):
        """Training and generation start only from a terminal check whose zero adapters all
        left the logits unchanged; a failed decoder check or one unequal arm keeps the gate."""
        import hashlib
        import json
        import tempfile
        module, former = worker.common.mw, worker.common.mw.ROOT
        try:
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                module.ROOT = root
                with self.assertRaises(FileNotFoundError):
                    worker.admitted_check(2)
                source = root / 'r38-r7-b02-check-v2'
                source.mkdir()

                def write(receipt):
                    path = source / 'worker_receipt.json'
                    path.write_text(json.dumps(receipt), encoding='utf-8')
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    (root / 'r38-r7-b02-check-v2.chain_receipt.json').write_text(
                        json.dumps({'status': 'CHAIN_TERMINAL', 'worker_receipt_sha256': digest}), encoding='utf-8')
                equal = {'F2': [True, True], 'F3': [True, True], 'F4': [True, True]}
                write({'status': 'KV_CACHE_DIVERGENCE_DO_NOT_USE', 'zero_adapter_equals_base': equal})
                with self.assertRaises(RuntimeError):
                    worker.admitted_check(2)
                # one unequal row of one arm keeps the gate, and so does a missing arm
                write({'status': worker.ZERO_STATUS,
                       'zero_adapter_equals_base': dict(equal, F3=[True, False])})
                with self.assertRaises(RuntimeError):
                    worker.admitted_check(2)
                write({'status': worker.ZERO_STATUS,
                       'zero_adapter_equals_base': {'F3': [True], 'F4': [True]}})
                with self.assertRaises(RuntimeError):
                    worker.admitted_check(2)
                # the receipt of check v3 of the first registration: every zero adapter equal,
                # and the composite path without the output norm recorded as not the plain path
                write({'status': worker.ZERO_STATUS, 'zero_adapter_equals_base': equal,
                       'composite_path_equals_plain_path': [False, False, False, False]})
                with self.assertRaisesRegex(RuntimeError, 'plain path'):
                    worker.admitted_check(2)
                write({'status': worker.ZERO_STATUS, 'zero_adapter_equals_base': equal})
                with self.assertRaisesRegex(RuntimeError, 'plain path'):
                    worker.admitted_check(2)
                write({'status': worker.ZERO_STATUS, 'zero_adapter_equals_base': equal,
                       'composite_path_equals_plain_path': [True, True, False, True]})
                with self.assertRaisesRegex(RuntimeError, 'plain path'):
                    worker.admitted_check(2)
                write({'status': worker.ZERO_STATUS, 'zero_adapter_equals_base': equal,
                       'composite_path_equals_plain_path': [True, True, True, True],
                       'cached_decoder_status': worker.CACHED_DECODER})
                self.assertEqual(worker.admitted_check(2)['cached_decoder_status'], worker.CACHED_DECODER)
        finally:
            module.ROOT = former


if __name__ == '__main__':
    unittest.main()
