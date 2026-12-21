"""R39-DENSE-R1 K01E: the teachers compared over their common sources and the selection of the registered rule
(scripts/r39_specialization/k01_teacher/k01e_node.py). Synthetic teachers and sets; nothing is read from the data
root and nothing is written into the real tree."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'k01_teacher',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import k01_pack  # noqa: E402
import k01c_generate  # noqa: E402
import k01e_node  # noqa: E402
from tests.r39_specialization.test_k01_pack import admit, rows  # noqa: E402


def pack():
    return [{'source_id': 'R-%d' % n, 'direction': common.DIRECTIONS[n % 2], 'label': 'A' if n < 4 else 'B', 'pilot': n < 2,
             'source': 'x' * (10 + 5 * n), 'source_sha256': common.sha('x' * (10 + 5 * n))} for n in range(8)]


def row(source_id, direction, decision, standing, **extra):
    return dict({'id': source_id, 'direction': direction, 'decision': decision, 'reasons': [] if decision == 'ACCEPT' else ['semantic:meaning'],
                 'standing': standing, 'failed_checks': [] if decision == 'ACCEPT' else ['meaning'], 'finish': 'eos', 'capped': False,
                 'chrfpp_against_reference': 30.0 + len(source_id), 'text': 't' * (int(source_id[2:]) + 1), 'teacher': 'x',
                 'candidates_directory': '/x'}, **extra)


class Comparison(unittest.TestCase):
    def setUp(self):
        self.pack = pack()
        gemini = {r['source_id']: row(r['source_id'], r['direction'], 'ACCEPT', 'teacher_better' if r['source_id'] == 'R-0' else 'equal') for r in self.pack[:6]}
        k128 = {r['source_id']: row(r['source_id'], r['direction'], 'ACCEPT' if r['source_id'] != 'R-3' else 'REJECT', 'equal') for r in self.pack}
        seven = {r['source_id']: row(r['source_id'], r['direction'], 'ACCEPT', 'teacher_better' if r['source_id'] in ('R-0', 'R-2') else 'teacher_worse')
                 for r in self.pack}
        self.teachers = {'gemini': gemini, 'k128': k128, 'hy-mt3-7b': seven}
        self.tokens = {name: {i: len(r['text']) for i, r in rows_.items()} for name, rows_ in self.teachers.items()}

    def test_the_common_sources_the_readings_and_the_selection_follow_the_rule(self):
        with patch.object(k01e_node, 'reference_rates', return_value={'zh-my': {'units': 10, 'accepted': 9, 'rate': 0.9},
                                                                      'my-zh': {'units': 10, 'accepted': 9, 'rate': 0.9}}):
            value = k01e_node.compare(self.pack, self.teachers, self.tokens)
        self.assertEqual(value['common_rows'], 5)                                 # R-3 is rejected by k128, R-6 and R-7 by gemini
        self.assertEqual([s['id'] for s in value['selection']], ['R-0', 'R-1', 'R-2', 'R-4', 'R-5'])
        self.assertEqual(value['coverage_of_the_pack'], 0.625)
        # R-0: gemini and the 7B both stand teacher_better; gemini has the higher acceptance (6/6 against 8/8: equal), then fewer tokens
        chosen = {s['id']: s['teacher'] for s in value['selection']}
        self.assertEqual(chosen, {'R-0': 'gemini', 'R-1': 'reference', 'R-2': 'hy-mt3-7b', 'R-4': 'reference', 'R-5': 'reference'})
        self.assertIn('over hy-mt3-7b', next(s for s in value['selection'] if s['id'] == 'R-0')['reason'])
        self.assertEqual(value['selected_by_teacher'], {'reference': 3, 'gemini': 1, 'hy-mt3-7b': 1})
        # zh-my: gemini scores R-0 better and R-4 equal (+1), the 7B R-0 and R-2 better against R-4 worse (+1): equal acceptance, the order decides;
        # my-zh: nobody stands above the reference
        self.assertEqual(value['best_teacher'], {'zh-my': 'gemini', 'my-zh': 'reference'})
        gemini = value['teachers']['gemini']
        self.assertEqual((gemini['zh-my']['candidates'], gemini['zh-my']['accepted'], gemini['zh-my']['common']), (3, 3, 3))
        self.assertEqual((gemini['my-zh']['candidates'], gemini['my-zh']['common'], gemini['my-zh']['standing']), (3, 2, {'equal': 2}))
        self.assertEqual(value['teachers']['k128']['my-zh']['rejected_by_check'], {'meaning': 1})
        self.assertFalse(any(value['kept_out_of_the_selection'].values()))
        self.assertEqual(value['selection_bias']['label'], {'A': {'pack': 4, 'common': 3}, 'B': {'pack': 4, 'common': 2}})
        self.assertEqual(value['selection_bias']['source_length_quartiles']['common'][0], 10)

    def test_a_teacher_under_two_thirds_of_the_reference_is_kept_out_of_the_selection_of_its_direction(self):
        rates = {'zh-my': {'units': 10, 'accepted': 9, 'rate': 0.9}, 'my-zh': {'units': 10, 'accepted': 9, 'rate': 0.9}}
        weak = {i: dict(r, decision='REJECT', standing='teacher_worse') for i, r in self.teachers['gemini'].items()}
        weak['R-0'] = dict(weak['R-0'], decision='ACCEPT', standing='teacher_better')
        teachers = dict(self.teachers, gemini=weak)
        tokens = {name: {i: 1 for i in rows_} for name, rows_ in teachers.items()}
        with patch.object(k01e_node, 'reference_rates', return_value=rates):
            value = k01e_node.compare(self.pack, teachers, tokens)
        self.assertEqual(value['common_rows'], 1)                                 # R-0 stays a common source; it is only kept out of the choice
        self.assertEqual(value['selection'][0]['teacher'], 'hy-mt3-7b')           # the 7B stands teacher_better there and is not kept out
        self.assertEqual(value['kept_out_of_the_selection']['gemini'], ['zh-my', 'my-zh'])
        self.assertTrue(value['teachers']['gemini']['zh-my']['kept_out_of_the_selection'])
        self.assertEqual(value['best_teacher'], {'zh-my': 'hy-mt3-7b', 'my-zh': 'reference'})
        self.assertEqual(value['status'] if 'status' in value else 'no common rows', 'no common rows')

    def test_one_teacher_alone_against_the_reference_keeps_every_row_it_qualified_on(self):
        with patch.object(k01e_node, 'reference_rates', return_value=None):
            value = k01e_node.compare(self.pack, {'gemini': self.teachers['gemini']}, {'gemini': self.tokens['gemini']})
        self.assertEqual((value['common_rows'], sorted(value['teachers'])), (6, ['gemini']))     # no other teacher narrows the rows
        self.assertEqual([s['id'] for s in value['selection'] if s['teacher'] == 'gemini'], ['R-0'])
        self.assertEqual(value['selected_by_teacher'], {'reference': 5, 'gemini': 1})
        self.assertEqual(value['best_teacher'], {'zh-my': 'gemini', 'my-zh': 'reference'})

    def test_a_supplementary_comparison_writes_a_receipt_that_never_becomes_the_receipt_of_k01e(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rule = root / 'rule.json'
            common.write_new(rule, {'node': 'K01E', 'version': 'v1', 'registered_at': 'registered before the first candidate was read'})
            directory = root / 'candidates'
            directory.mkdir()
            common.write_new(directory / (common.sha('R-1') + '.json'), {'id': 'R-1', 'text': 'a translation', 'text_sha256': common.text_sha('a translation'),
                                                                          'finish': 'eos', 'status': 'CANDIDATE_ONLY'})
            verdict = {'key': common.sha('R-1')[:12], 'decision': 'ACCEPT', 'reviewer': 'r', 'evidence': 'e', 'standing': 'equal',
                       'checks': dict.fromkeys(k01e_node.CHECKS, True)}
            common.write_new(root / 'a.json', [verdict])
            common.write_new(root / 'b.json', [verdict])
            common.write_new(root / 'set.json', {'status': 'BOUND', 'verdict_files': [str(root / 'a.json'), str(root / 'b.json')], 'adjudication_file': None,
                                                 'candidates_directory': str(directory),
                                                 'rows': [{'id': 'R-1', 'key': common.sha('R-1')[:12], 'direction': 'my-zh', 'decision': 'ACCEPT', 'reasons': [],
                                                           'text_sha256': common.text_sha('a translation'), 'verdicts': 2, 'adjudicated': False}]})
            with patch.object(common, 'RESULTS', root / 'results'), patch.object(k01c_generate, 'pack_rows', return_value=(self.pack, 'f' * 64)):
                beside, _ = k01e_node.build(root, rule, {'gemini': [root / 'set.json']}, 'alone', counter=lambda text: 3, primary=False)
                self.assertEqual((beside['status'], beside['primary'], beside['teachers_compared'], beside['readings']['common_rows']), ('PASS', False, ['gemini'], 1))
                self.assertEqual(common.current_receipt('K01E'), (None, None, None))
                self.assertTrue((root / 'results' / 'K01E' / 'selection-alone.json').is_file())
                primary, _ = k01e_node.build(root, rule, {'gemini': [root / 'set.json']}, 'every', counter=lambda text: 3)
                self.assertNotIn('primary', primary)
                self.assertEqual(common.current_receipt('K01E')[0]['selection']['file'], 'selection-every.json')

    def test_the_standing_and_the_reading_of_a_bound_set(self):
        self.assertEqual(k01e_node.standing_of([{'standing': 'teacher_better'}, {'standing': 'teacher_better'}], 'ACCEPT'), 'teacher_better')
        self.assertEqual(k01e_node.standing_of([{'standing': 'teacher_better'}, {'standing': 'equal'}], 'ACCEPT'), 'equal')
        self.assertEqual(k01e_node.standing_of([{'standing': 'teacher_worse'}], 'ACCEPT'), 'teacher_worse')
        self.assertEqual(k01e_node.standing_of([{'standing': 'teacher_better'}], 'REJECT'), 'teacher_worse')
        self.assertEqual(k01e_node.standing_of([], 'ACCEPT'), 'equal')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / 'candidates'
            directory.mkdir()
            common.write_new(directory / (common.sha('R-1') + '.json'), {'id': 'R-1', 'text': 'a translation', 'text_sha256': common.text_sha('a translation'),
                                                                          'finish': 'eos', 'status': 'CANDIDATE_ONLY'})
            verdict = lambda standing, decision='ACCEPT': {'key': common.sha('R-1')[:12], 'decision': decision, 'reviewer': 'r', 'evidence': 'e',  # noqa: E731
                                                           'standing': standing, 'checks': dict.fromkeys(k01e_node.CHECKS, True)}
            common.write_new(root / 'a.json', [verdict('teacher_better')])
            common.write_new(root / 'b.json', [verdict('teacher_better')])
            bound = {'status': 'BOUND', 'verdict_files': [str(root / 'a.json'), str(root / 'b.json')], 'adjudication_file': None,
                     'candidates_directory': str(directory),
                     'rows': [{'id': 'R-1', 'key': common.sha('R-1')[:12], 'direction': 'my-zh', 'decision': 'ACCEPT', 'reasons': [],
                               'text_sha256': common.text_sha('a translation'), 'chrfpp_against_reference': 31.0, 'verdicts': 2, 'adjudicated': False}]}
            common.write_new(root / 'set.json', bound)
            read, _ = k01e_node.read_teacher('gemini', root / 'set.json')
            self.assertEqual((read['R-1']['standing'], read['R-1']['teacher'], read['R-1']['capped']), ('teacher_better', 'gemini', False))
            self.assertEqual(read['R-1']['set_sha256'], common.sha256_file(root / 'set.json'))
            # several bound sets for one teacher: every row once, a row twice stops the reading
            other = root / 'candidates2'
            other.mkdir()
            common.write_new(other / (common.sha('R-2') + '.json'), {'id': 'R-2', 'text': 'another translation', 'text_sha256': common.text_sha('another translation'),
                                                                     'finish': 'budget', 'status': 'CANDIDATE_ONLY'})
            common.write_new(root / 'c.json', [dict(verdict('teacher_worse'), key=common.sha('R-2')[:12])])
            common.write_new(root / 'd.json', [dict(verdict('teacher_worse'), key=common.sha('R-2')[:12])])
            common.write_new(root / 'set3.json', dict(bound, verdict_files=[str(root / 'c.json'), str(root / 'd.json')],
                                                       candidates_directory=str(other),
                                                       rows=[dict(bound['rows'][0], id='R-2', key=common.sha('R-2')[:12], text_sha256=common.text_sha('another translation'))]))
            both, bounds = k01e_node.read_teacher('gemini', [root / 'set.json', root / 'set3.json'])
            self.assertEqual((sorted(both), len(bounds)), (['R-1', 'R-2'], 2))
            self.assertEqual((both['R-2']['standing'], both['R-2']['capped'], both['R-2']['set_sha256']),
                             ('teacher_worse', True, common.sha256_file(root / 'set3.json')))
            common.write_new(root / 'set4.json', dict(bound, verdict_files=[str(root / 'a.json'), str(root / 'b.json')]))
            with self.assertRaisesRegex(RuntimeError, 'two sets'):
                k01e_node.read_teacher('gemini', [root / 'set.json', root / 'set4.json'])
            bound['status'] = 'DISPUTES_LEFT'
            common.write_new(root / 'set2.json', bound)
            with self.assertRaisesRegex(RuntimeError, 'not bound'):
                k01e_node.read_teacher('gemini', root / 'set2.json')


if __name__ == '__main__':
    unittest.main()
