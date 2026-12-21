"""R39-DENSE-R1: review sheets and the binding of verdicts (scripts/r39_specialization/review.py) on synthetic rows."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import admission  # noqa: E402
import common  # noqa: E402
import review  # noqa: E402


def row(n, direction='zh-my', track='FT', **values):
    return dict(dict(id='r%03d' % n, kind='pair', role='fit', state='IN_DATASET', direction=direction, track=track,
                     family='F%03d' % n, group='G%03d' % n, source='source %d %s' % (n, direction),
                     target='target %d' % n), **values)


def sources():
    """Eight teacher sources a direction: FT five, B2 two, B6 one."""
    rows = []
    for direction in ('zh-my', 'my-zh'):
        for track, n in (('FT', 5), ('B2', 2), ('B6', 1)):
            for _ in range(n):
                rows.append(row(len(rows), direction, track))
    return rows


def loops():
    rows = []
    for direction in ('zh-my', 'my-zh'):
        for n in range(3):
            for variant in ('A', 'B'):
                rows.append(row(len(rows), direction, 'L', family='L%s%d' % (direction, n), group='L%s%d' % (direction, n),
                                variant_id=variant, source='source %d %s' % (len(rows), variant)))
    return rows


def verdict(key, decision='ACCEPT', failed=(), reviewer='reviewer-a', evidence='compared meaning, one number and the roles'):
    checks = dict.fromkeys(admission.required('teacher_source'), True)
    return {'key': key, 'decision': decision, 'reviewer': reviewer, 'evidence': evidence,
            'checks': dict(checks, **{name: False for name in failed})}


class Places(unittest.TestCase):
    def test_places_follow_the_tracks_and_keep_a_place_for_a_small_one(self):
        self.assertEqual(review.shared({'FT': 1303, 'B2': 105, 'B6': 53}, 32), {'FT': 29, 'B2': 2, 'B6': 1})
        self.assertEqual(review.shared({'FT': 1303, 'B2': 105, 'B6': 53}, 3), {'FT': 1, 'B2': 1, 'B6': 1})
        self.assertEqual(sum(review.shared({'a': 7, 'b': 3, 'c': 1}, 37).values()), 37)
        with self.assertRaises(RuntimeError):
            review.shared({'a': 1, 'b': 1, 'c': 1}, 2)


class SheetAndBind(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def queue(self, rows, purpose):
        with mock.patch.object(admission, 'snapshot', return_value=(rows, 'abc')):
            return admission.prepare('data', self.root / 'queue')['purposes'][purpose]

    def test_a_sheet_spreads_over_the_tracks_and_leaves_out_what_a_manifest_holds(self):
        rows = sources()
        self.queue(rows, 'teacher_source')
        with mock.patch.object(admission, 'snapshot', return_value=(rows, 'abc')):
            first = review.sheet('teacher_source', self.root / 'queue', 'data', self.root / 'one', 4, [])
            second = review.sheet('teacher_source', self.root / 'queue', 'data', self.root / 'two', 4,
                                   [self.root / 'one.units.json'])            # a sheet already drawn is left out too
        self.assertEqual(first['units'], 8)
        self.assertEqual(first['strata'], {'my-zh/B2': 1, 'my-zh/B6': 1, 'my-zh/FT': 2, 'zh-my/B2': 1, 'zh-my/B6': 1, 'zh-my/FT': 2})
        self.assertEqual(second['units'], 8)
        one = common.read_json(self.root / 'one.units.json')['units']
        two = common.read_json(self.root / 'two.units.json')['units']
        self.assertFalse({u['unit_sha256'] for u in one} & {u['unit_sha256'] for u in two})
        text = (self.root / 'one.txt').read_text(encoding='utf-8')
        self.assertEqual((text.count('  SOURCE: '), text.count('  REF   : '), text.count('key ')), (8, 8, 8))
        self.assertIn('[000] teacher_source |', text)
        first = common.read_json(self.root / 'one.units.json')['units'][0]['members'][0]['id']
        self.assertIn('SOURCE: ' + {r['id']: r['source'] for r in rows}[first], text.split('=' * 100)[1])
        with mock.patch.object(admission, 'snapshot', return_value=(rows, 'abc')):
            with self.assertRaisesRegex(RuntimeError, 'insufficient unreviewed'):
                review.sheet('teacher_source', self.root / 'queue', 'data', self.root / 'three', 9,
                             [self.root / 'one.units.json', self.root / 'two.units.json'])

    def test_verdicts_are_bound_as_they_are_and_a_dispute_needs_an_adjudication(self):
        rows = sources()
        self.queue(rows, 'teacher_source')
        with mock.patch.object(admission, 'snapshot', return_value=(rows, 'abc')):
            review.sheet('teacher_source', self.root / 'queue', 'data', self.root / 'one', 3, [])
        units = common.read_json(self.root / 'one.units.json')['units']
        keys = [review.short(u) for u in units]
        a = [verdict(keys[0]), verdict(keys[1], 'REJECT', ('numbers_units',), evidence='5 km against 5 m'),
             verdict(keys[2], 'ACCEPT', ('entities',)), verdict(keys[3]),
             verdict(keys[4], 'REJECT', ('completeness',), evidence='the last clause is dropped'), verdict(keys[5])]
        b = [verdict(keys[0], reviewer='reviewer-b'),
             verdict(keys[1], 'REJECT', ('naturalness',), reviewer='reviewer-b', evidence='a garbled clause'),
             verdict(keys[3], 'REJECT', ('naturalness',), reviewer='reviewer-b', evidence='reads stiff to me'),
             verdict(keys[5], reviewer='reviewer-b')]
        common.write_new(self.root / 'a.json', a)
        common.write_new(self.root / 'b.json', b)
        with mock.patch.object(admission, 'snapshot', return_value=(rows, 'abc')):
            result = review.bind('teacher_source', self.root / 'queue', 'data', self.root / 'one.units.json',
                                 [self.root / 'a.json', self.root / 'b.json'], None, self.root / 'reviewed.json')
        self.assertEqual((result['units'], result['accepted'], result['rejected'], result['disputes_left']),
                         (6, 2, 3, [keys[3]]))
        self.assertEqual(result['admitted_rows'], 2)
        manifest = common.read_json(self.root / 'reviewed.json')
        by = {review.short(r['unit']): r for r in manifest['reviews']}
        self.assertEqual(by[keys[0]]['reviewer'], 'reviewer-a; reviewer-b')
        self.assertEqual(by[keys[1]]['decision'], 'REJECT')
        self.assertEqual((by[keys[1]]['checks']['numbers_units'], by[keys[1]]['checks']['naturalness']), (False, False))
        self.assertEqual(by[keys[1]]['evidence'], '5 km against 5 m | a garbled clause')
        self.assertEqual(by[keys[2]]['decision'], 'REJECT')              # an acceptance without every check is none
        self.assertEqual(by[keys[2]]['reviewer'], 'reviewer-a')
        self.assertNotIn(keys[3], by)                                    # one accepted, one rejected: left to a third reader
        self.assertEqual(manifest['snapshot_sha256'], 'abc')
        self.assertEqual([r['unit'] for r in manifest['reviews']][0], units[0])   # the unit as the queue holds it
        common.write_new(self.root / 'adj.json', [verdict(keys[3], reviewer='adjudicator', evidence='read again: stiff but faithful')])
        with mock.patch.object(admission, 'snapshot', return_value=(rows, 'abc')):
            final = review.bind('teacher_source', self.root / 'queue', 'data', self.root / 'one.units.json',
                                [self.root / 'a.json', self.root / 'b.json'], self.root / 'adj.json', self.root / 'final.json')
        self.assertEqual((final['accepted'], final['rejected'], final['disputes_left']), (3, 3, []))
        closed = {review.short(r['unit']): r for r in common.read_json(self.root / 'final.json')['reviews']}
        self.assertEqual((closed[keys[3]]['decision'], closed[keys[3]]['adjudicated']), ('ACCEPT', True))
        self.assertTrue(all(closed[keys[3]]['checks'].values()))
        self.assertIn('adjudicator', closed[keys[3]]['reviewer'])

    def test_a_verdict_outside_the_sheet_or_without_evidence_stops_the_binding(self):
        rows = sources()
        self.queue(rows, 'teacher_source')
        with mock.patch.object(admission, 'snapshot', return_value=(rows, 'abc')):
            review.sheet('teacher_source', self.root / 'queue', 'data', self.root / 'one', 3, [])
        common.write_new(self.root / 'v.json', [verdict('000000000000')])
        with mock.patch.object(admission, 'snapshot', return_value=(rows, 'abc')):
            with self.assertRaisesRegex(RuntimeError, 'outside the sheet'):
                review.bind('teacher_source', self.root / 'queue', 'data', self.root / 'one.units.json', [self.root / 'v.json'],
                            None, self.root / 'x.json')
        bad = verdict(review.short(common.read_json(self.root / 'one.units.json')['units'][0]), evidence=' ')
        common.write_new(self.root / 'w.json', [bad])
        with self.assertRaisesRegex(RuntimeError, 'no evidence'):
            review.verdicts(self.root / 'w.json')

    def test_a_loop_sheet_shows_both_variants_and_the_pair_is_one_unit(self):
        rows = loops()
        self.queue(rows, 'loop')
        with mock.patch.object(admission, 'snapshot', return_value=(rows, 'abc')):
            made = review.sheet('loop', self.root / 'queue', 'data', self.root / 'one', 2, [])
        text = (self.root / 'one.txt').read_text(encoding='utf-8')
        self.assertEqual(made['units'], 4)
        self.assertEqual((text.count('VARIANT 1 SOURCE'), text.count('VARIANT 2 SOURCE')), (4, 4))
        self.assertIn('judge the pair as a whole', text)


if __name__ == '__main__':
    unittest.main()
