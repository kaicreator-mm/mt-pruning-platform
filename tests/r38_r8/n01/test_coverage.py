"""R38-R8 N01: token ranges, template removal, the three key families, selection, the unrelated
control, the gate, the bootstrap and the two phases. The alignment needs numpy; the segmenter
of the tests is a toy (whitespace units, one token per unit)."""
import argparse
import hashlib
import importlib.util
import json
import re
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r6_1', 'scripts/r38_r7', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01',
           'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

spec = importlib.util.spec_from_file_location('_r8_n01_coverage', str(ROOT / 'scripts/r38_r8/n01/coverage.py'))
n01 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(n01)


class Toy:
    """Whitespace units, one model token per unit whose id is the unit, a fixed template."""

    def units(self, text):
        return tuple(text.split())

    def tokens(self, text):
        return [(i, i + 1, unit) for i, unit in enumerate(self.units(text))]

    def template(self, direction):
        return 'TL note only output'


def match(target, units=1, collision=False, support=3):
    return {'target_candidates': [list(target)], 'units': units, 'collision': collision, 'ambiguity': 0.0,
            'dominance': 1.0, 'support': support}


def record(key, family, matched, unrelated, source_units):
    return {'key': key, 'family': family, 'source_units': source_units, 'matched': matched, 'unrelated': unrelated}


def side(candidates, hits, covered=0):
    return {'candidate_count': candidates, 'target_occurrences': hits, 'source_units_covered': covered,
            'ambiguous': 0, 'weak': 0, 'collision_candidates': 0, 'collision_hits': 0, 'clean_hits': hits,
            'support': 3 * candidates}


def toy_rows(group, pairs):
    """Both directions of every pair; a family per pair, named after its group."""
    rows = []
    for number, (source, target) in enumerate(pairs):
        for direction in n01.DIRECTIONS:
            rows.append({'token_record_sha256': '%s-%s-%02d' % (group, direction, number), 'direction': direction,
                         'source': source, 'target': target, 'semantic_family_id': '%s%d' % (group, number)})
    return rows


class Words:
    """A tokenizer stand-in: every word and every run of spaces is one token, with its offsets."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        spans = [(m.start(), m.end()) for m in re.finditer(r'\s+|\S+', text)]
        return {'offset_mapping': spans, 'input_ids': list(range(len(spans)))}


class HelperTests(unittest.TestCase):
    def test_the_unit_range_of_every_token(self):
        spans = [('a', 0, 1), ('b', 1, 2), ('c', 2, 3)]
        self.assertEqual(n01.token_ranges(spans, [(0, 2), (2, 2), (2, 3), (3, 4), (0, 1), (1, 3)]),
                         [(0, 2), None, (2, 3), None, (0, 1), (1, 3)])

    def test_the_pinned_segmenter_maps_tokens_to_units(self):
        pinned = n01.Pinned.__new__(n01.Pinned)
        pinned.tokenizer, pinned._tokens = Words(), {}
        self.assertEqual(pinned.tokens('ab cd'), [(0, 1, 0), (1, 2, 2)])
        self.assertEqual(pinned.tokens('ab cd  ef'), [(0, 1, 0), (1, 2, 2), (2, 3, 4)])
        self.assertEqual(pinned.units('ab cd'), ('ab', 'cd'))

    def test_the_template_pieces(self):
        hits = n01.template_hits(Toy(), 'my-zh')
        self.assertEqual(hits['units'], {'TL', 'note', 'only', 'output'})
        self.assertIn(('note', 'only'), hits['phrase'])
        self.assertNotIn(('only',), hits['phrase'])
        self.assertIn(('output',), hits['token'])
        template = n01.is_template
        self.assertTrue(template('grapheme', ('note',), ('X1',), hits))
        self.assertTrue(template('phrase', ('note', 'only'), ('X1', 'X2'), hits))
        self.assertTrue(template('token', ('TL',), ('X1',), hits))
        self.assertTrue(template('grapheme', ('a',), ('only',), hits), 'a sense that is a template piece')
        self.assertFalse(template('grapheme', ('red',), ('X1',), hits))
        self.assertFalse(template('phrase', ('red', 'car'), ('X1', 'X2'), hits))
        self.assertFalse(template('token', ('red',), ('X1',), hits))

    def test_a_key_holds_its_dominant_sense(self):
        reverse = Counter()
        for _ in range(3):
            reverse[('X1',)] += 1
        item = n01.entry(('red',), {('X1',): 3, ('X9',): 1}, defaultdict(Counter, {('X1',): reverse}), 6)
        self.assertEqual((item['support'], item['aligned_total'], item['dominance']), (3, 4, 0.75))
        self.assertEqual((item['source_coverage'], item['alternatives'], item['collision']), (0.5, [1], False))
        self.assertEqual(item['ambiguity'], 0.0)
        ties = defaultdict(Counter, {('X1',): Counter({('red',): 3}), ('X9',): Counter({('red',): 3})})
        tie = n01.entry(('red',), {('X9',): 3, ('X1',): 3}, ties, 3)
        self.assertEqual((tie['target_candidates'], tie['alternatives'], tie['collision']), ([['X1']], [3], True))
        self.assertEqual((tie['dominance'], tie['ambiguity']), (0.5, 0.0))

    def test_selection_is_longest_first_and_never_reads_the_target(self):
        toy = Toy()
        table = {('a',): match(('X1',)), ('a', 'b'): match(('X1', 'X2'), units=2), ('c',): match(('X3',))}
        self.assertEqual([(m['start'], m['length'], m['units']) for m in n01.select('token', 'a b c', table, toy)],
                         [(0, 2, 2), (2, 1, 1)])
        phrase = {('a', 'b'): dict(match(('X1', 'X2'), units=2), source_pattern=['a', 'b'])}
        self.assertEqual([(m['start'], m['length']) for m in n01.select('phrase', 'a b c', phrase, toy)],
                         [(0, 2)])
        single = {('a',): dict(match(('X1',)), source_pattern=['a']),
                  ('c',): dict(match(('X3',)), source_pattern=['c'])}
        self.assertEqual([(m['start'], m['length']) for m in n01.select('grapheme', 'a b c', single, toy)],
                         [(0, 1), (2, 1)])

    def test_the_reading_against_the_unrelated_source(self):
        toy = Toy()
        table = {('red',): dict(match(('X1',)), source_pattern=['red'], ambiguity=0.0, dominance=1.0),
                 ('car',): dict(match(('X2',)), source_pattern=['car'], ambiguity=0.0, dominance=1.0)}
        rows = [r for r in toy_rows('r', [('red car', 'X1 X2'), ('zzz', 'Q1'), ('red ' + 'w ' * 29, 'Q2')])
                if r['direction'] == 'my-zh']
        control = {r['token_record_sha256']: 'blue car' for r in rows}
        summary = n01.summarize(n01.reading(rows, table, 'grapheme', toy, control), with_keys=True)
        self.assertEqual(summary['matched']['candidates'], 3)
        self.assertAlmostEqual(summary['matched']['occurrence_rate'], 2 / 3)
        self.assertAlmostEqual(summary['unrelated']['occurrence_rate'], 1 / 3)
        self.assertAlmostEqual(summary['advantage'], 1 / 3)
        self.assertEqual(summary['zero_trigger'], {'rows': 1, 'keys': ['r-my-zh-01']})
        self.assertEqual(summary['insufficient_coverage'], {'rows': 1, 'keys': ['r-my-zh-02']})
        self.assertLess(summary['matched']['source_coverage'], 1.0, 'the long row lowers the pooled coverage')
        self.assertEqual(summary['matched']['ambiguous_matches'], 0)

    def test_the_gate_and_the_frozen_point(self):
        good = {'matched': {'sentences_with_candidates': 8, 'candidates': 20, 'occurrence_rate': 0.3,
                            'source_coverage': 0.05}, 'advantage': 0.1}
        self.assertEqual(n01.failed(good), [])
        bad = {'matched': {'sentences_with_candidates': 7, 'candidates': 20, 'occurrence_rate': 0.2,
                           'source_coverage': 0.5}, 'advantage': 0.05}
        self.assertEqual(n01.failed(bad), ['sentences', 'occurrence', 'advantage'])
        point = lambda support, dominance, advantage, miss: {
            'support': support, 'dominance': dominance, 'entries': 10, 'sha256': '%d' % support,
            'summary': {'advantage': advantage, 'matched': {'occurrence_rate': advantage, 'unrelated': None,
                                                            'sentences_with_candidates': 9, 'candidates': 30,
                                                            'source_coverage': 0.5},
                        'unrelated': {'occurrence_rate': 0.0}, 'zero_trigger': {'rows': 0}},
            'failed': miss}  # noqa: E731
        points = [point(3, 0.6, 0.4, []), point(5, 0.8, 0.2, []), point(8, 0.95, 0.5, ['occurrence'])]
        best, closed = n01.choose(points)
        self.assertEqual((best['support'], closed), (3, False))
        tie = [point(3, 0.6, 0.2, []), point(5, 0.8, 0.2, []), point(8, 0.6, 0.2, [])]
        self.assertEqual(n01.choose(tie)[0]['dominance'], 0.8)
        self.assertEqual(n01.choose(tie[1:])[0]['support'], 5)
        best, closed = n01.choose([p for p in points if p['failed']])
        self.assertEqual((closed, best['support']), (True, 8))

    def test_the_unrelated_source_is_another_family_in_hash_order(self):
        rows = [{'token_record_sha256': 'k2', 'semantic_family_id': 'A', 'source': 's2'},
                {'token_record_sha256': 'k1', 'semantic_family_id': 'A', 'source': 's1'},
                {'token_record_sha256': 'k3', 'semantic_family_id': 'B', 'source': 's3'}]
        self.assertEqual(n01.controls(rows), {'k1': 's3', 'k2': 's3', 'k3': 's1'})

    def test_the_family_bootstrap(self):
        rows = [record('a', 'F1', side(2, 1), side(2, 0), 4), record('b', 'F2', side(2, 1), side(2, 0), 4)]
        self.assertEqual(n01.interval(rows), {'lower': 0.5, 'upper': 0.5})
        mixed = [record('a', 'F1', side(2, 2), side(2, 0), 4), record('b', 'F2', side(2, 0), side(2, 0), 4)]
        bounds = n01.interval(mixed)
        self.assertEqual((bounds['lower'], bounds['upper']), (0.0, 1.0))

    def test_the_raw_table_is_canonical(self):
        first = {('b',): n01.entry(('b',), {('Y',): 3}, defaultdict(Counter), 3),
                 ('a',): n01.entry(('a',), {('X',): 3}, defaultdict(Counter), 3)}
        second = {key: first[key] for key in sorted(first, reverse=True)}
        data = n01.table_bytes(first)
        self.assertEqual(data, n01.table_bytes(second))
        self.assertEqual(hashlib.sha256(data).hexdigest(), hashlib.sha256(n01.table_bytes(second)).hexdigest())
        self.assertEqual(json.loads(data)[0]['key'], ['a'], 'a tuple key travels as a list')
        self.assertEqual(n01.table_name('my-zh', 'token', 5, 0.8, 0.1), 'my-zh-token-5-80-010.json')


class AttributeTests(unittest.TestCase):
    def test_every_attribute_of_a_known_module_resolves(self):
        """The V100 path needs the tokenizer and numpy; a module attribute that does not exist is
        still caught here."""
        import capture
        import dataset_factory
        sys.path.insert(0, str(ROOT / 'tests/r38_r8'))
        import splits as split_module
        import test_static_names
        known = {'r8_common': n01.r8_common, 'gm': n01.gm, 'capture': capture, 'dataset_factory': dataset_factory,
                 'split_module': split_module}
        source = Path(n01.__file__).read_text(encoding='utf-8')
        self.assertEqual(test_static_names.attribute_errors(source, known), [])


class IndexTests(unittest.TestCase):
    """The extraction and the two phases with the toy segmenter."""

    def test_the_three_families_of_a_small_world(self):
        fit = [r for r in toy_rows('fit', [('red car', 'X1 X2')] * 3 + [('blue car', 'X3 X2')] * 3
                                   + [('red bus', 'X1 X4')] * 3 + [('blue bus', 'X3 X4')] * 3)
               if r['direction'] == 'my-zh']
        index = n01.extract_all(fit, Toy())
        self.assertEqual(index['counts']['grapheme'][('car',)], {('X2',): 6})
        self.assertEqual(index['counts']['grapheme'][('red',)], {('X1',): 6})
        self.assertEqual(index['occurrences']['grapheme'][('car',)], 6)
        self.assertEqual(index['counts']['phrase'][('red', 'car')], {('X1', 'X2'): 3})
        self.assertEqual(index['counts']['token'][('red', 'car')], {('X1', 'X2'): 3})
        self.assertEqual(index['counts']['token'][('blue',)], {('X3',): 6})
        self.assertNotIn(('zz',), index['counts']['token'], 'a key that never occurs is no entry')
        entries = n01.entries_of(index, 'grapheme')
        self.assertEqual((entries[('car',)]['support'], entries[('car',)]['dominance'],
                          entries[('car',)]['source_coverage'], entries[('car',)]['collision']), (6, 1.0, 1.0, False))
        hits = n01.template_hits(Toy(), 'my-zh')
        self.assertEqual(len(n01.table_of(entries, 'grapheme', 3, 0.6, 0.25, hits)), 4)
        self.assertEqual(len(n01.table_of(entries, 'grapheme', 8, 0.6, 0.25, hits)), 0)
        phrase = n01.entries_of(index, 'phrase')
        self.assertEqual(sorted(n01.table_of(phrase, 'phrase', 3, 0.6, 0.25, hits)), [('blue', 'bus'), ('blue', 'car'),
                                                                              ('red', 'bus'), ('red', 'car')])
        self.assertEqual(n01.table_of(phrase, 'phrase', 5, 0.6, 0.25, hits), {})
        token = n01.entries_of(index, 'token')
        self.assertEqual(token[('red', 'car')]['target_candidates'], [['X1', 'X2']])
        self.assertEqual(len(n01.table_of(token, 'token', 3, 0.6, 0.25, hits)), 8, 'four units, four bigrams')

    def test_both_phases_on_the_toy_world(self):
        world = [('red car', 'X1 X2')] * 3 + [('blue car', 'X3 X2')] * 3 + [('red bus', 'X1 X4')] * 3 \
            + [('blue bus', 'X3 X4')] * 3
        seen = [('red car', 'X1 X2'), ('blue car', 'X3 X2'), ('red bus', 'X1 X4'), ('blue bus', 'X3 X4')] * 3
        groups = {'fit': toy_rows('fit', world), 'cal': toy_rows('cal', world),
                  'dev_probe': toy_rows('dev', seen)}
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            common = dict(output=str(base), raw=str(base / 'raw'), code_commit='c' * 7)
            report = n01.fit_phase(argparse.Namespace(**common), groups, {'train_sha256': 'toy',
                                                                          'tokenizer_sha256': 't' * 64}, 'd' * 64, Toy())
            self.assertEqual(report['cal']['my-zh']['grapheme']['closed_on_cal'], False)
            self.assertEqual(report['cal']['my-zh']['grapheme']['chosen']['entries'], 4)
            self.assertEqual(len(list((base / 'raw').iterdir())), len(n01.DIRECTIONS) * len(n01.KEY_TYPES)
                             * len(n01.SUPPORTS) * len(n01.DOMINANCES) * len(n01.OCCURRENCES))
            self.assertNotIn('X1', json.dumps(report), 'no raw phrase is published')
            digest = hashlib.sha256((base / 'fit.json').read_bytes()).hexdigest()
            result = n01.probe_phase(argparse.Namespace(**common, fit=digest), groups, {}, 'd' * 64, Toy())
            self.assertEqual(result['status'], 'N01_RETRIEVAL_GAIN_VERIFIED')
            self.assertEqual(result['open_directions'], list(n01.DIRECTIONS))
            self.assertTrue(all(c['ok'] for c in result['checks']), result['checks'])
            verdicts = {k: [result['cells'][d][k]['verdict'] for d in n01.DIRECTIONS] for k in n01.KEY_TYPES}
            self.assertEqual(verdicts['grapheme'], [n01.VERIFIED] * 2)
            self.assertEqual(verdicts['token'], [n01.VERIFIED] * 2, 'the token family holds a real sense')
            self.assertEqual(verdicts['phrase'], [n01.CLOSED] * 2, 'twelve candidates are below the gate of twenty')
            self.assertEqual(result['cells']['my-zh']['token']['matched']['occurrence_rate'], 1.0)
            cell = result['cells']['my-zh']['grapheme']
            self.assertEqual((cell['verdict'], cell['zero_trigger']['rows'], cell['insufficient_coverage']['rows']),
                             (n01.VERIFIED, 0, 0))
            self.assertEqual((cell['support'], cell['dominance'], cell['occurrence']), (5, 0.95, 0.25),
                             'ties among passing points go to the higher dominance, then the higher support')
            self.assertEqual((cell['template_control']['candidates_before_removal'],
                              cell['template_control']['candidates_after_removal']), (0, 0))
            self.assertAlmostEqual(cell['advantage'], 0.75)
            self.assertGreater(cell['interval']['lower'], 0.0)
            self.assertEqual(cell['sentences'], 12)
            self.assertTrue(cell['frozen_table_reproduced'])
            written = json.loads((base / 'coverage.json').read_text(encoding='utf-8'))
            self.assertEqual(written['status'], 'N01_RETRIEVAL_GAIN_VERIFIED')
            text = (base / 'experience' / (n01.EXPERIMENT + '.yaml')).read_text(encoding='utf-8')
            self.assertEqual([line.split(':')[0] for line in text.splitlines() if not line.startswith('  ')],
                             list(n01.r8_common.EXPERIENCE_FIELDS))
            with self.assertRaises(FileExistsError):
                n01.probe_phase(argparse.Namespace(**common, fit=digest), groups, {}, 'd' * 64, Toy())
            with self.assertRaises(FileExistsError):
                n01.fit_phase(argparse.Namespace(**common), groups, {}, 'd' * 64, Toy())
            reworded = n01.reword_phase(argparse.Namespace(output=str(base), code_commit='r' * 7))
            self.assertEqual(reworded['status'], 'N01_RETRIEVAL_GAIN_VERIFIED')
            self.assertEqual(len(reworded['reworded']['from_sha256']), 64, 'the replaced text keeps its hash')
            self.assertEqual(reworded['positive_findings'][0], 'every frozen table was rebuilt from the fit rows '
                             'and matched its committed hash')
            self.assertTrue(all('closed on cal' in text for text in reworded['negative_findings']
                                if ' phrase ' in text), 'a closed cell is never named as a gain')

    def test_a_weak_family_is_closed_on_cal(self):
        world = [('red car', 'X1 X2')] * 3
        noise = [('zz %d' % n, 'Q%d' % n) for n in range(9)]
        groups = {'fit': toy_rows('fit', world + [('blue car', 'X3 X2')] * 3), 'cal': toy_rows('cal', noise),
                  'dev_probe': toy_rows('dev', [('red car', 'X1 X2')] * 9)}
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            common = dict(output=str(base), raw=str(base / 'raw'), code_commit='c' * 7)
            report = n01.fit_phase(argparse.Namespace(**common), groups, {'train_sha256': 'toy'}, 'd' * 64, Toy())
            self.assertTrue(report['cal']['my-zh']['grapheme']['closed_on_cal'])
            self.assertIn('sentences', report['cal']['my-zh']['grapheme']['chosen']['failed'])
            digest = hashlib.sha256((base / 'fit.json').read_bytes()).hexdigest()
            result = n01.probe_phase(argparse.Namespace(**common, fit=digest), groups, {}, 'd' * 64, Toy())
            cell = result['cells']['my-zh']['grapheme']
            self.assertEqual(cell['verdict'], n01.CLOSED, 'a closed family stays closed on dev_probe')
            self.assertEqual(result['status'], 'N01_NO_RETRIEVAL_GAIN')
            self.assertEqual(result['open_directions'], [])
            self.assertTrue(all(v['failed'] for v in result['cells']['my-zh'].values()))
            self.assertIn('no key family is open after cal', result['next_action'])
            self.assertNotIn('1.000', ' '.join(result['positive_findings']))


if __name__ == '__main__':
    unittest.main()
