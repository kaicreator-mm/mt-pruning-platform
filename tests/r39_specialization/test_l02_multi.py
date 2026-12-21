"""R39-DENSE-R1 L02B: the Loop on the rows and the steps of the distillation arm of a teacher node
(scripts/r39_specialization/l02_loop/l02_multi.py). Synthetic; nothing is read from the data root."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'l02_loop',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'k02_distill',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'k01_teacher',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p01_baseline',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'f01_sft'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import k02_multi  # noqa: E402
import l02_common  # noqa: E402
import l02_multi  # noqa: E402
import r39_experience  # noqa: E402
from tests.r39_specialization.test_k02_distill import Tree  # noqa: E402
from tests.r39_specialization.test_k02_multi import building, setup  # noqa: E402

SHAPE = {'l01_receipt': {'file': 'receipt.json', 'sha256': 'a' * 64},
         'window': {'start': 2, 'size': 4, 'layers': 6, 'score': 1.0}, 'hidden_size': 16, 'layers': 6,
         'attention': {'heads': 4, 'key_value_heads': 2, 'head_dim': 4}}


class Multi(unittest.TestCase):
    def test_the_loop_and_its_control_take_the_rows_and_the_steps_of_the_teacher_arm(self):
        with Tree() as tree:
            file = setup(tree)
            with building(tree), patch.object(l02_multi, 'structure', lambda: dict(SHAPE)):
                k02, _ = k02_multi.build_plan('K02B', 'k128', file, tree.data)
                value, digest = l02_multi.build_plan('l02b', 'K02B', 'k128', tree.data)
            self.assertEqual(value['steps']['distill']['sha256'], k02['steps']['sha256_by_arm']['distill'])
            self.assertEqual((value['steps']['distill']['total'], value['steps']['distill']['epochs']), (10, 10))
            self.assertEqual(sorted(value['arms']), ['equal_compute_nonloop_distill', 'loop_distill'])
            self.assertEqual({arm: spec['group'] for arm, spec in value['arms'].items()}, dict.fromkeys(value['arms'], 'distill'))
            self.assertEqual(value['attempts'], [['loop_distill', 'equal_compute_nonloop_distill']])
            self.assertEqual((value['teacher']['teacher_node'], value['teacher']['teacher_plan']['file']), ('K02B', 'plan-k128.json'))
            self.assertEqual(value['teacher']['teacher_plan']['sha256'], common.sha256_file(common.RESULTS / 'K02B' / 'plan-k128.json'))
            self.assertEqual(value['teacher']['admitted_by']['node'], 'K01C')
            self.assertEqual(value['structure']['trainable_parameters'], {'equal_compute_nonloop_distill': 512, 'loop_distill': 512})
            self.assertEqual(value['data']['rows'], {'zh-my': 12, 'my-zh': 11})
            self.assertEqual(value['gate']['screen_64'], l02_common.GATE['screen_64'])
            self.assertEqual(digest, common.sha256_file(common.RESULTS / 'L02B' / 'plan-l02b.json'))
            with self.assertRaisesRegex(ValueError, 'not a teacher arm'):
                l02_multi.build_plan('x', 'K02D', 'refs', tree.data)
            common.write_new(common.RESULTS / 'K02B' / 'receipt.json', {
                'node': 'K02B', 'status': 'PASS', 'recorded_at': '2026-12-21T00:40:00Z',
                'comparison': {'distill_against_reference': {'zh-my': {'chrfpp_sentence_mean': {'difference': 0.2}}},
                               'not_weaker': {'holds': True}}})
            read = l02_multi.attribution(value, {}, None)
            self.assertEqual((read['teacher_node'], read['teacher_gain']['distill_against_reference'], read['ce_only_loop']),
                             ('K02B', {'zh-my': 0.2}, None))
            self.assertNotIn('loop_on_the_teacher_data_against_the_plain_1_8b_on_the_same_rows', read)

    def test_the_record_of_the_node_separates_the_gains(self):
        fake = {'name': 'run-x', 'status': 'COMPLETE_NEGATIVE', 'gate': {'base': {}, 'mechanical': {'screen_64': False}},
                'candidate_run': {'adapter': None, 'speed': {'wall_seconds': 1.0}}, 'semantic': {'read': False},
                'training': {'data': {'rows_trained_on': 23}, 'cal_readings': [{'selection_reading': 2.0}, {'selection_reading': 1.5}],
                             'state': {'files': {'loop.npz': 'a' * 64}}, 'actual_training_updates': 10, 'actual_training_tokens': 100,
                             'wall_seconds': 2.0}}
        receipt = {'node': 'L02B', 'status': 'COMPLETE_NEGATIVE', 'recorded_at': '2026-12-21T00:50:00Z', 'code_commit': 'c',
                   'title': 't', 'scope': 's', 'not_proven': ['x'], 'failures_and_resume_points': [],
                   'resources': {'lease_batches': []},
                   'plans': [{'file': 'plan-l02b.json', 'sha256': 'p', 'steps': {'distill': {'sha256': 'b' * 64}}}],
                   'structure': dict(SHAPE, trainable_parameters={'loop_distill': 512, 'equal_compute_nonloop_distill': 512}),
                   'teacher': {'teacher_node': 'K02B', 'teacher_plan': {'file': 'plan-k128.json'}, 'common': {'file': 'selection-x.json'},
                               'model': 'the K128', 'interim_without_gemini': True},
                   'attempts': [{'loop': 'loop_distill', 'control': 'equal_compute_nonloop_distill', 'status': 'COMPLETE_NEGATIVE',
                                 'passed': False, 'not_weaker': {'complete': False, 'holds': False}, 'relation_errors': None,
                                 'distillation_against_control': {'zh-my': {'rows': 96, 'chrfpp_sentence_mean': {'difference': 0.4}}}}],
                   'attribution': {'teacher_node': 'K02B', 'teacher_gain': {'status': 'COMPLETE_NEGATIVE',
                                                                           'distill_against_reference': {'zh-my': -0.1}, 'not_weaker': {'holds': False}},
                                   'ce_only_loop': None},
                   'arms': {'loop_distill': dict(fake), 'equal_compute_nonloop_distill': dict(fake)}}
        record = r39_experience.l02b_training(receipt, [])
        keys = sorted(r39_experience.routed('K01', 'x')({'work': 'w', 'code_commit': 'c', 'condition': 'c', 'dependencies': {},
                                                        'detail': 'd', 'failed_on': 'K01', 'acceptance': 'a', 'scope': 's',
                                                        'recorded_at': '2026-12-20T00:00:00Z'}, []))
        self.assertEqual(sorted(record), keys)
        self.assertIn('+0.400', record['positive_findings'][0])
        self.assertIn('-0.100', record['positive_findings'][2])
        self.assertIn('interim', record['historical_basis'])
        self.assertTrue(r39_experience.emit(record).startswith('experiment_id:'))


if __name__ == '__main__':
    unittest.main()
