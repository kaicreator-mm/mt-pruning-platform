"""R39-DENSE-R1: teacher candidates, their sheet and the teacher set (k01_teacher/k01_review.py) on synthetic rows."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization', HERE.parents[1] / 'scripts' / 'r38_r4' / 'l02',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'k01_teacher', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import admission  # noqa: E402
import common  # noqa: E402
import k01_review  # noqa: E402
from test_review import verdict  # noqa: E402

SOURCE = '今天天气很好。'
REFERENCE = 'ယနေ့ရာသီဥတုက ကောင်းပါတယ်။'
GOOD = 'ယနေ့ရာသီဥတုက အလွန်ကောင်းပါတယ်။'


class Rerun(unittest.TestCase):
    def test_a_stored_candidate_without_its_text_is_old_or_damaged_not_a_key_error(self):
        import rerun
        good = {'id': 'A', 'plan_sha256': 'p', 'text': 'x', 'text_sha256': common.text_sha('x'), 'status': 'CANDIDATE_ONLY'}
        self.assertTrue(rerun.intact(good, 'A', 'p'))
        for bad in ({k: v for k, v in good.items() if k != 'text'}, dict(good, text=None), dict(good, text_sha256='0' * 64),
                    dict(good, id='B'), dict(good, plan_sha256='q'), None, 'x'):
            self.assertFalse(rerun.intact(bad, 'A', 'p'), bad)


class TeacherSet(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data = self.root / 'data'
        (self.data / 'd03-v2').mkdir(parents=True)
        self.candidates = self.root / 'K01'
        self.candidates.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def generate(self, texts, finishes=None, directory=None, grouped=False):
        """A generation directory over zh-my rows, as rerun.py leaves it; grouped: two rows a unit, as the loop rows."""
        directory = directory or self.candidates
        directory.mkdir(exist_ok=True)
        rows = [dict(id='r%d' % n, kind='pair', role='fit', state='IN_DATASET', direction='zh-my', track='FT',
                     family='f%d' % n, group='g%d' % n, source=SOURCE + '第%d句' % n, target=REFERENCE)
                for n in range(1, len(texts) + 1)]
        path = self.data / 'd03-v2' / 'rows.jsonl'
        path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
        plan = {'node': 'K01', 'original_model': 'hy-mt3-7b', 'review_sha256': 'abc',
                'inputs': {'rows.jsonl': {'sha256': common.sha256_file(path)}},
                'units': [admission.identity(rows[n:n + 2], 'loop') for n in range(0, len(rows), 2)] if grouped
                else [admission.identity([row], 'teacher_source') for row in rows]}
        pin = common.write_new(directory / 'plan.json', plan)
        for row, text, finish in zip(rows, texts, finishes or ['eos'] * len(texts)):
            common.write_new(directory / (common.sha(row['id']) + '.json'),
                             {'id': row['id'], 'plan_sha256': pin, 'text': text, 'text_sha256': common.text_sha(text),
                              'finish': finish, 'tokens': 9, 'cap': 40, 'status': 'CANDIDATE_ONLY'})
        return plan, pin

    def test_a_sheet_shows_the_three_texts_and_the_set_keeps_every_reason(self):
        self.generate([GOOD, GOOD, SOURCE + '第3句', GOOD], ['eos', 'budget', 'eos', 'eos'])
        made = k01_review.sheet(self.candidates, self.data, self.root / 'kd', per_sheet=3)
        self.assertEqual([s['units'] for s in made['sheets']], [3, 1])
        self.assertEqual(made['not_generated_yet'], [])
        text = (self.root / 'kd-01.txt').read_text(encoding='utf-8')
        self.assertEqual((text.count('  SOURCE: '), text.count('  REF   : '), text.count('  TEACH : ')), (3, 3, 3))
        self.assertIn('[000] teacher | zh-my | FT | key ' + k01_review.key_of('r1'), text)
        self.assertIn('notes: truncated_at_the_budget', text)
        self.assertIn('notes: copy_of_the_source, not_in_the_target_script', text)
        units = k01_review.load_units([self.root / 'kd-01.units.json', self.root / 'kd-02.units.json'])
        keys = [unit['key'] for unit in units]
        self.assertEqual(keys, [k01_review.key_of('r%d' % n) for n in (1, 2, 3, 4)])
        a = [verdict(k, reviewer='reader-a') for k in keys]                     # reader a accepts all four
        b = [verdict(keys[0], reviewer='reader-b'), verdict(keys[1], reviewer='reader-b'),
             verdict(keys[2], 'REJECT', ('naturalness',), reviewer='reader-b', evidence='the Chinese text is back'),
             verdict(keys[3], 'REJECT', ('entities',), reviewer='reader-b', evidence='another day is named')]
        common.write_new(self.root / 'a.json', a)
        common.write_new(self.root / 'b.json', b)
        value, _ = k01_review.bind(self.candidates, self.data, [self.root / 'kd-01.units.json', self.root / 'kd-02.units.json'],
                                   [self.root / 'a.json', self.root / 'b.json'], None, self.root / 'set.json')
        self.assertEqual((value['status'], value['accepted'], value['rejected'], value['undecided']), ('DISPUTES_LEFT', 1, 2, 1))
        self.assertEqual(value['disputes_left'], [keys[3]])
        by = {entry['key']: entry for entry in value['rows']}
        self.assertEqual((by[keys[0]]['decision'], by[keys[0]]['reviewers']), ('ACCEPT', 'reader-a; reader-b'))
        self.assertEqual(by[keys[1]]['reasons'], ['truncated_at_the_budget'])    # a reading does not lift a reason
        self.assertEqual((by[keys[1]]['decision'], by[keys[1]]['verdicts']), ('REJECT', 2))
        self.assertEqual(by[keys[2]]['reasons'], ['copy_of_the_source', 'not_in_the_target_script'])
        self.assertEqual(by[keys[3]]['decision'], None)
        self.assertTrue(all(isinstance(entry['chrfpp_against_reference'], float) for entry in value['rows']))
        self.assertNotIn(SOURCE, json.dumps(value['rows'], ensure_ascii=False))    # the set holds ids, reasons and numbers
        direction = value['by_direction']['zh-my']
        self.assertEqual((direction['candidates'], direction['accepted'], direction['acceptance_rate']), (4, 1, 0.25))
        self.assertEqual(direction['rejection_reasons'], {'copy_of_the_source': 1, 'not_in_the_target_script': 1,
                                                          'truncated_at_the_budget': 1})
        self.assertFalse(value['training_admitted'])
        common.write_new(self.root / 'adj.json', [verdict(keys[3], reviewer='adjudicator', evidence='read again: the day is kept')])
        final, _ = k01_review.bind(self.candidates, self.data, [self.root / 'kd-01.units.json', self.root / 'kd-02.units.json'],
                                   [self.root / 'a.json', self.root / 'b.json'], self.root / 'adj.json', self.root / 'final.json')
        self.assertEqual((final['status'], final['accepted'], final['disputes_left']), ('BOUND', 2, []))
        closed = {entry['key']: entry for entry in final['rows']}
        self.assertEqual((closed[keys[3]]['decision'], closed[keys[3]]['adjudicated']), ('ACCEPT', True))
        with self.assertRaises(FileExistsError):                                 # a set is written once
            k01_review.bind(self.candidates, self.data, [self.root / 'kd-01.units.json'], [], None, self.root / 'final.json')

    def test_a_loop_group_puts_both_of_its_candidates_on_the_sheets_and_into_the_set(self):
        self.generate([GOOD, GOOD, GOOD, GOOD], grouped=True)
        made = k01_review.sheet(self.candidates, self.data, self.root / 'kd', per_sheet=3)
        self.assertEqual([s['units'] for s in made['sheets']], [3, 1])              # four candidates, not two
        keys = [k01_review.key_of('r%d' % n) for n in (1, 2, 3, 4)]
        self.assertEqual([u['key'] for u in k01_review.load_units([self.root / 'kd-01.units.json', self.root / 'kd-02.units.json'])],
                         keys)
        common.write_new(self.root / 'a.json', [verdict(k, reviewer='reader-a') for k in keys])
        common.write_new(self.root / 'b.json', [verdict(k, reviewer='reader-b') for k in keys])
        value, _ = k01_review.bind(self.candidates, self.data, [self.root / 'kd-01.units.json', self.root / 'kd-02.units.json'],
                                   [self.root / 'a.json', self.root / 'b.json'], None, self.root / 'set.json')
        self.assertEqual((value['units'], value['accepted'], [entry['key'] for entry in value['rows']]), (4, 4, keys))

    def test_a_damaged_candidate_or_a_sheet_of_another_plan_stops_the_binding(self):
        plan, pin = self.generate([GOOD, GOOD])
        k01_review.sheet(self.candidates, self.data, self.root / 'kd', per_sheet=1)
        (self.candidates / (common.sha('r1') + '.json')).write_text(json.dumps({'id': 'r1', 'plan_sha256': pin, 'text': 'changed',
                                                                              'text_sha256': common.text_sha(GOOD),
                                                                              'finish': 'eos', 'tokens': 1, 'cap': 2,
                                                                              'status': 'CANDIDATE_ONLY'}))
        with self.assertRaisesRegex(RuntimeError, 'not what its file says'):
            k01_review.candidates(self.candidates)
        other = self.root / 'K01b'
        self.generate([GOOD, GOOD], directory=other)
        k01_review.sheet(other, self.data, self.root / 'kd2', per_sheet=1)
        side = common.read_json(self.root / 'kd2-01.units.json')
        side['plan_sha256'] = 'another'
        (self.root / 'kd2-01.units.json').write_text(json.dumps(side))
        with self.assertRaisesRegex(RuntimeError, 'another plan'):
            k01_review.bind(other, self.data, [self.root / 'kd2-01.units.json'], [], None, self.root / 'x.json')


if __name__ == '__main__':
    unittest.main()
