"""R39-DENSE-R1: every experience record holds its seventeen fields and is written from the receipts."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import r39_experience as experience  # noqa: E402


class Records(unittest.TestCase):
    def test_seventeen_fields_and_a_scope(self):
        self.assertEqual(len(experience.FIELDS), 17)
        self.assertEqual(experience.missing({'scope': 'x'}), list(experience.FIELDS))
        self.assertEqual(experience.missing(dict.fromkeys(experience.FIELDS, 0)), ['scope'])
        self.assertEqual(experience.missing(dict(dict.fromkeys(experience.FIELDS, 'v'), scope='s')), [])

    def test_the_emitted_record_is_one_quoted_scalar_per_line(self):
        record = dict(dict.fromkeys(experience.FIELDS, 'a "quoted" value\nwith a line break and 缅甸语'), scope='s')
        record['actual_training_updates'] = 3
        record['positive_findings'] = ['one', 'two']
        lines = experience.emit(record).splitlines()
        self.assertEqual([l.split(':')[0] for l in lines[:1]], ['experiment_id'])
        self.assertEqual([l for l in lines if l.startswith('  - ')], ['  - "one"', '  - "two"'])
        self.assertIn('actual_training_updates: 3', lines)
        for line in lines:
            if line.endswith(':') or line.startswith('  - '):
                continue
            field, scalar = line.split(': ', 1)
            value = json.loads(scalar)
            self.assertTrue(isinstance(value, (str, int)))
        with self.assertRaises(ValueError):
            experience.emit({'experiment_id': 'x'})

    def test_every_finished_node_yields_a_complete_record_from_its_receipt(self):
        tmp = tempfile.TemporaryDirectory()
        original = common.RESULTS
        common.RESULTS = Path(tmp.name)
        try:
            finished = [node for node in experience.RECORDS if (original / node / 'receipt.json').is_file()]
            self.assertTrue({'R00', 'D01', 'D02', 'D03', 'P02'} <= set(finished))
            for node in finished:                      # the receipts of the round, and a registered plan where a node has one
                (common.RESULTS / node).mkdir()
                (common.RESULTS / node / 'receipt.json').write_bytes((original / node / 'receipt.json').read_bytes())
                if (original / node / 'plan.json').is_file():
                    (common.RESULTS / node / 'plan.json').write_bytes((original / node / 'plan.json').read_bytes())
            for node in finished:                      # a builder waits for the receipt of its node
                record, path, digest = experience.write(node)
                self.assertEqual(experience.missing(record), [])
                self.assertEqual(common.sha256_file(path), digest)
                self.assertEqual(path.parent, common.RESULTS / node / 'experience')
                with self.assertRaises(FileExistsError):
                    experience.write(node)
        finally:
            common.RESULTS = original
        tmp.cleanup()

    def test_a_route_taken_against_names_the_day_of_its_receipt_and_never_the_record_of_the_round(self):
        """The nodes the route writes (X01, Q01, Q02, Z01 and a node skipped by route) end the id of their record
        with the day of the receipt: the first round keeps 20261220, a resume writes beside it."""
        def skipped(recorded):
            receipt = {'work': 'w', 'code_commit': 'c', 'condition': 'c', 'dependencies': {}, 'detail': 'd', 'failed_on': 'K01',
                       'acceptance': 'a', 'scope': 's', 'recorded_at': recorded}
            return experience.routed('L02B', 'x')(receipt, [])['experiment_id']
        self.assertEqual(skipped('2026-12-20T18:45:19Z'), 'r39-r1-l02b-skipped-20261220')
        self.assertEqual(skipped('2026-12-21T09:33:22Z'), 'r39-r1-l02b-skipped-20261221')
        for node, builder, slug in (('X01', experience.x01, 'selection'), ('Q01', experience.q01, 'independent'),
                                    ('Z01', experience.z01, 'closing')):
            receipt = json.loads((common.RESULTS / node / 'receipt.json').read_text(encoding='utf-8'))   # the round
            self.assertEqual(builder(receipt, [])['experiment_id'], 'r39-r1-%s-%s-20261220' % (node.lower(), slug))
            self.assertEqual(builder(dict(receipt, recorded_at='2026-12-21T10:00:00Z'), [])['experiment_id'],
                             'r39-r1-%s-%s-20261221' % (node.lower(), slug))

    @staticmethod
    def candidate(status, screen=True, read=True):
        """An arm as f01_node.candidate writes it, with the fields the records of K02 and L02 read."""
        counts = {d: {'rows': 32, 'base': {'correct': 20, 'minor': 8, 'major': 4}, 'candidate': {'correct': 24, 'minor': 5, 'major': 3},
                      'new_major': 1, 'repaired': 5, 'broken': 1, 'net_repairs': 4} for d in common.DIRECTIONS}
        mechanical = status != 'COMPLETE_NEGATIVE' or screen
        return {'name': 'run-x', 'status': status, 'screen_passed': screen,
                'gate': {'mechanical': {'screen_64': mechanical, 'full_dev192': mechanical}},
                'semantic': {'read': read, 'sets': {'screen': counts, 'all': counts} if read else None},
                'training': {'arm': 'x', 'recipe': {'lora': {'r': 16, 'lora_alpha': 32, 'lora_dropout': 0.0}}, 'trainable_parameters': 6815744,
                             'data': {'rows_trained_on': 182}, 'training_quality': {'loss_first_step': 3.0, 'loss_mean_last_10': 2.0},
                             'cal_readings': [{'selection_reading': 1.3}, {'selection_reading': 1.1}],
                             'selected': {'path': '/v100/training/x/candidate'}, 'checks': {'a': True},
                             'actual_training_updates': 110, 'actual_training_tokens': 100000, 'wall_seconds': 200.0},
                'candidate_run': {'speed': {'wall_seconds': 600.0, 'peak_allocated_mib': 8000},
                                  'adapter': {'files': {'adapter_config.json': 'a' * 64, 'README.md': 'b' * 64}}}}

    def comparison(self, lower=False):
        against = {d: {'rows': 96, 'chrfpp_sentence_mean': {'difference': -0.5 if lower else 0.5}, 'rows_with_another_text': 80}
                   for d in common.DIRECTIONS}
        weak = {'chrfpp_not_lower_in_each_direction': not lower,
                'rows_turned_major_against_the_base': {'distill': 1, 'reference': 1, 'complete': True},
                'no_more_rows_turned_major': True, 'complete': True, 'holds': not lower}
        return against, weak

    def test_the_distillation_and_the_loop_training_record_their_receipts(self):
        teacher = {'k01_receipt': {'file': 'receipt-resume-waves01-04.json', 'sha256': 'c' * 64},
                   'sets': [{'file': '/v100/set.json', 'sha256': 's' * 64}],
                   'per_direction': {'zh-my': {'accepted': 84, 'candidates': 121, 'acceptance_rate': 0.6942, 'standing': 'weaker_than_reference'},
                                    'my-zh': {'accepted': 92, 'candidates': 112, 'acceptance_rate': 0.8214, 'standing': 'weaker_than_reference'}},
                   'meaning': 'sequence distillation with hard targets'}
        against, weak = self.comparison()
        k02 = {'status': 'PASS', 'code_commit': 'd' * 40, 'teacher': teacher,
               'arms': {'distill': self.candidate('PASS'), 'reference': self.candidate('PASS')},
               'comparison': {'distill_against_reference': against, 'not_weaker': weak}, 'same_steps_in_both_arms': True,
               'code_against_the_plan': {'changed': []}, 'resources': {'lease_batches': [{'batch': 'b', 'max_minutes': 150}]},
               'failures_and_resume_points': [], 'not_proven': ['x'], 'scope': 'S'}
        record = experience.k02(k02, [])
        self.assertEqual(experience.missing(record), [])
        self.assertEqual((record['actual_training_updates'], record['actual_training_tokens']), (220, 200000))
        self.assertIn('not a failure', record['root_cause'])
        self.assertEqual(record['experiment_id'], 'r39-r1-k02-sequence-distillation-20261221')
        weaker = dict(k02, status='COMPLETE_NEGATIVE')
        weaker['comparison'] = {'distill_against_reference': self.comparison(True)[0], 'not_weaker': self.comparison(True)[1]}
        self.assertIn('weaker than its same-source control', experience.k02(weaker, [])['root_cause'])
        failed = dict(k02, status='COMPLETE_NEGATIVE')
        failed['arms'] = dict(k02['arms'], distill=self.candidate('COMPLETE_NEGATIVE', screen=False))
        self.assertIn('failed the mechanical step', experience.k02(failed, [])['root_cause'])
        blocked = dict(k02, status='BLOCKED', arms=dict(k02['arms'], distill=self.candidate('BLOCKED', read=False)))
        self.assertEqual(experience.missing(experience.k02(blocked, [])), [])
        l02 = {'status': 'PASS', 'code_commit': 'd' * 40, 'teacher': None,
               'structure': {'l01_receipt': {'file': 'receipt.json', 'sha256': 'e' * 64},
                             'window': {'start': 30, 'size': 2, 'layers': [30, 31]},
                             'trainable_parameters': {'off': 6815744, 'direct': 8388608, 'equal_compute_nonloop': 8388608, 'loop': 8388608}},
               'plans': [{'file': 'plan-ce-v2.json', 'sha256': 'f' * 64, 'registered_after': None,
                          'arms': ['direct', 'equal_compute_nonloop', 'loop', 'off'], 'steps': {'ce': {'total': 110}}}],
               'code_against_the_plans': [{'plan': 'ce-v2', 'changed': []}],
               'arms': {arm: self.candidate('PASS') for arm in ('direct', 'equal_compute_nonloop', 'loop', 'off')},
               'attempts': [{'loop': 'loop', 'control': 'equal_compute_nonloop', 'status': 'PASS', 'passed': True,
                             'gate': {'mechanical': {'screen_64': True, 'full_dev192': True}, 'steps': {}},
                             'not_weaker': weak, 'distillation_against_control': against,
                             'relation_errors': {'repaired': 2, 'broken': 0, 'net': 2}}],
               'resources': {'lease_batches': [{'batch': 'b', 'max_minutes': 150}]},
               'failures_and_resume_points': [], 'not_proven': ['x'], 'scope': 'S'}
        record = experience.l02(l02, [])
        self.assertEqual(experience.missing(record), [])
        self.assertEqual((record['actual_training_updates'], record['actual_training_tokens']), (440, 400000))
        self.assertIn('loop arm loop passed the frozen gate', record['root_cause'])
        negative = dict(l02, status='COMPLETE_NEGATIVE')
        negative['attempts'] = [dict(l02['attempts'][0], status='COMPLETE_NEGATIVE', passed=False, relation_errors={'repaired': 0, 'broken': 1, 'net': -1})]
        self.assertIn('net relation repairs -1', experience.l02(negative, [])['root_cause'])
        unread = dict(l02, status='BLOCKED', attempts=[dict(l02['attempts'][0], status='BLOCKED', passed=False, relation_errors=None)])
        self.assertEqual(experience.missing(experience.l02(unread, [])), [])


if __name__ == '__main__':
    unittest.main()
