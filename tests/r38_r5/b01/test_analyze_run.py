import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/r38_r5/b01'))

import analyze_run


def step_record(step):
    return {'step': step, 'train_loss': 1.0 - step / 1000}


class ChainAssemblyTests(unittest.TestCase):
    """A chain whose lease interrupted the first segment continues in a second batch from
    a verified checkpoint; the analysis must see one chain of steps 1..128."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = mock.patch.object(analyze_run, 'ROOT', Path(tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.first = self.segment('first', 1, 100, verified=(32, 64, 96), terminal=False)
        self.second = self.segment('second', 97, 128, verified=(128,), terminal=True,
                                   resumed_sha=hashlib.sha256(b'checkpoint-96').hexdigest())

    def segment(self, name, first, last, verified, terminal, resumed_sha=None):
        root = analyze_run.ROOT / name
        arm = root / 'run' / 'B01'
        arm.mkdir(parents=True)
        (root / 'run' / 'BASE').mkdir()
        for step in range(first, last + 1):
            (arm / ('%03d.result.json' % step)).write_text(json.dumps(step_record(step)))
        shas = {}
        for step in verified:
            (arm / ('%03d.pt' % step)).write_bytes(('checkpoint-%d' % step).encode())
            shas[step] = hashlib.sha256(('checkpoint-%d' % step).encode()).hexdigest()
            (arm / ('reload-%03d.json' % step)).write_text(json.dumps({
                'status': 'VERIFIED', 'step': step, 'checkpoint_path': '%03d.pt' % step,
                'checkpoint_sha256': shas[step], 'adapter_identity': 'a' * 64}))
        (arm / 'reload-128.json').write_text(json.dumps({  # saved but its reload never finished
            'status': 'VERIFIED', 'step': 128, 'checkpoint_path': '128.pt',
            'checkpoint_sha256': 'f' * 64, 'adapter_identity': 'a' * 64}))
        (root.with_name(name + '.chain_receipt.json')).write_text(json.dumps({
            'status': 'CHAIN_TERMINAL' if terminal else 'CHAIN_FAILED_NO_REPLAY'}))
        if terminal:
            (root / 'worker_receipt.json').write_text(json.dumps({
                'source_commit': 'c' * 40, 'start_step': first - 1,
                'checkpoints': [{'step': s, 'path': '%03d.pt' % s, 'sha256': shas[s],
                                 'adapter_identity': 'a' * 64, 'reload_verified': True} for s in verified],
                'resumed_from': {'batch': 'first', 'step': first - 1, 'sha256': resumed_sha}}))
        return root

    def test_segments_form_one_chain_and_a_continuation_replaces_redone_steps(self):
        segments, checkpoints, steps = analyze_run.assemble(['first', 'second'])
        self.assertEqual([c['step'] for c in checkpoints], [32, 64, 96, 128])
        self.assertEqual([c['segment'] for c in checkpoints], ['first', 'first', 'first', 'second'])
        self.assertEqual(sorted(steps), list(range(1, 129)))
        self.assertEqual(steps[100], step_record(100))
        self.assertEqual(steps[128], step_record(128))
        self.assertIsNone(segments[0]['receipt'])
        self.assertEqual(segments[1]['chain']['status'], 'CHAIN_TERMINAL')

    def test_single_terminal_segment_and_an_unfinished_file_are_ignored(self):
        segments, checkpoints, steps = analyze_run.assemble(['second'])
        self.assertEqual([c['step'] for c in checkpoints], [128])
        self.assertEqual(sorted(steps), list(range(97, 129)))
        self.assertNotIn(128, [c['step'] for c in analyze_run.segment('first')['checkpoints']])

    def test_segments_must_connect_through_a_verified_checkpoint(self):
        with self.assertRaisesRegex(ValueError, 'no worker receipt'):
            analyze_run.assemble(['second', 'first'])
        with self.assertRaisesRegex(ValueError, 'no worker receipt'):
            analyze_run.assemble(['first'])
        (self.second / 'worker_receipt.json').write_text(json.dumps({
            'source_commit': 'c' * 40, 'checkpoints': [], 'resumed_from': {'batch': 'first', 'step': 32}}))
        with self.assertRaisesRegex(ValueError, 'do not form one chain'):
            analyze_run.assemble(['first', 'second'])  # resumes at 32 but redoes step 97


class RungRuleTests(unittest.TestCase):
    """The selection fixed before rung 2, and the metric half of the rule for going to 512."""

    def setUp(self):
        import analyze_rung3
        self.rules = analyze_rung3
        self.gains = {'my-zh': {'mean_paired_delta': 1.97}, 'zh-my': {'mean_paired_delta': 1.70}}
        self.tie = {'complete_pair': True, 'delta': 4.0, 'first_difference': {'robust': False}}
        self.decisive = dict(self.tie, first_difference={'robust': True})
        self.incomplete = dict(self.decisive, complete_pair=False)
        self.loss = dict(self.decisive, delta=-1.0)

    def test_an_improved_pair_counts_only_on_a_decisive_complete_difference(self):
        # The 64-step rung: gains in both directions, but every difference at tie level.
        self.assertEqual(self.rules.paired_rules(self.gains, [self.tie] * 8), {
            'rule_1_delta_not_negative_in_both_directions_and_positive_mean': True,
            'rule_3_improved_pair_on_a_decisive_difference': False})
        name = 'rule_3_improved_pair_on_a_decisive_difference'
        self.assertTrue(self.rules.paired_rules(self.gains, [self.tie, self.decisive])[name])
        self.assertFalse(self.rules.paired_rules(self.gains, [self.incomplete, self.loss])[name])

    def test_a_loss_in_one_direction_fails_rule_1_whatever_the_mean(self):
        name = 'rule_1_delta_not_negative_in_both_directions_and_positive_mean'
        one_down = {'my-zh': {'mean_paired_delta': 3.0}, 'zh-my': {'mean_paired_delta': -0.5}}
        self.assertFalse(self.rules.paired_rules(one_down, [self.decisive])[name])
        no_complete_pair = {'my-zh': {'mean_paired_delta': None}, 'zh-my': {'mean_paired_delta': 1.0}}
        self.assertFalse(self.rules.paired_rules(no_complete_pair, [])[name])
        flat = {'my-zh': {'mean_paired_delta': 0.0}, 'zh-my': {'mean_paired_delta': 0.0}}
        self.assertFalse(self.rules.paired_rules(flat, [])[name])  # not negative, but not positive

    def test_the_512_gate_takes_a_flat_result_against_step_128_but_not_a_loss(self):
        key = 'paired_chrfpp_not_negative_in_both_directions'
        flat = {'my-zh': {'mean_paired_delta': 0.0}, 'zh-my': {'mean_paired_delta': 0.75}}
        self.assertEqual(self.rules.versus_rules(flat), {key: True})
        one_down = {'my-zh': {'mean_paired_delta': 3.0}, 'zh-my': {'mean_paired_delta': -0.5}}
        self.assertEqual(self.rules.versus_rules(one_down), {key: False})


if __name__ == '__main__':
    unittest.main()
