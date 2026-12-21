"""R39-DENSE-R1 E01: the coverage reading of the memory index (scripts/r39_specialization/e01_memory/). The reading of
R8 N01 is loaded beside the modules of this round; no tokenizer and no model are needed here."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization', HERE.parents[1] / 'scripts' / 'r39_specialization' / 'e01_memory'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import e01_coverage  # noqa: E402

ROW = dict(kind='pair', role='fit', direction='zh-my', source='a b', target='x y', family='f1', id='r1')


class Fake:
    """A segment of space separated units: one model token per unit, an empty template."""

    def units(self, text):
        return tuple(text.split())

    def tokens(self, text):
        return [(n, n + 1, word) for n, word in enumerate(text.split())]

    def template(self, direction):
        return ''


def pair(key, family, source, target):
    return {'token_record_sha256': key * 64, 'semantic_family_id': family, 'direction': 'zh-my', 'source': source, 'target': target}


class Index(unittest.TestCase):
    def test_the_pairs_of_the_index_tracks_by_role_and_the_disambiguation_pairs_apart(self):
        rows = [ROW, dict(ROW, track='B3', id='r2', family='f2', source='a c', target='x z'),
                dict(ROW, track='E2', id='r3', role='cal'), dict(ROW, track='L', id='r4'),
                dict(ROW, track='E1', id='r5', kind='doc', target=None), dict(ROW, track='B6', id='r6', role='dev_probe')]
        for row in rows:
            row.setdefault('track', 'B1')
        split, digest, apart = e01_coverage.groups(rows)
        self.assertEqual({group: len(found) for group, found in split.items()}, {'fit': 1, 'cal': 1, 'dev_probe': 1})
        self.assertEqual(split['fit'][0]['token_record_sha256'], common.sha(b'B1|r1'))
        self.assertEqual((split['fit'][0]['semantic_family_id'], split['cal'][0]['track'], split['dev_probe'][0]['track']), ('f1', 'E2', 'B6'))
        self.assertEqual([r['track'] for r in apart], ['B3'])
        self.assertEqual((len(digest), e01_coverage.groups(list(reversed(rows)))[1]), (64, digest))

    def test_shuffled_memory_keeps_the_keys_and_moves_every_sense(self):
        table = {(str(n),): {'target_candidates': [[str(n)]], 'support': 5} for n in range(9)}
        shuffled = e01_coverage.shuffled(table, 3)
        self.assertEqual(sorted(shuffled), sorted(table))
        self.assertEqual(all(shuffled[key]['target_candidates'] != table[key]['target_candidates'] for key in table), True)
        self.assertEqual(sorted(v['target_candidates'][0][0] for v in shuffled.values()), sorted(k[0] for k in table))
        self.assertEqual(e01_coverage.shuffled(table, 3), shuffled)
        self.assertTrue(all(item['support'] == 5 for item in shuffled.values()))

    def test_the_disambiguation_pairs_count_keys_with_a_second_sense_apart(self):
        table = {('bank',): {'target_candidates': [['ngwe']], 'support': 9, 'dominance': 0.6, 'collision': True, 'ambiguity': 0.4},
                ('river',): {'target_candidates': [['myit']], 'support': 9, 'dominance': 0.9, 'collision': False, 'ambiguity': 0.1}}
        pairs = [pair('a', 'f1', 'river bank', 'myit ngwe'), pair('b', 'f2', 'bank', 'ngwe'), pair('c', 'f3', 'bank road', 'lam')]
        read = e01_coverage.conflict(pairs, table, 'token', Fake())
        self.assertEqual((read['pairs'], read['candidates'], read['collision_candidates'], read['target_occurrences'], read['collision_hits']),
                         (3, 4, 3, 3, 2))
        self.assertAlmostEqual(read['collision_share'], 0.75)
        self.assertAlmostEqual(read['collision_occurrence_rate'], 2 / 3)
        self.assertEqual(read['clean_occurrence_rate'], 1.0)
        self.assertEqual(e01_coverage.conflict(pairs[:1], {('x',): table[('bank',)]}, 'token', Fake())['occurrence_rate'], None)

    def test_the_r8_reading_is_loaded_with_its_own_gates_and_this_round_keeps_its_common(self):
        module = e01_coverage.r8()
        self.assertEqual(module.GATE['coverage'], 0.05)
        self.assertEqual(sorted(module.KEY_TYPES), ['grapheme', 'phrase', 'token'])
        self.assertEqual(sys.modules['common'], common)
        self.assertEqual(e01_coverage.VERDICT[module.VERIFIED], 'E01_GAIN_VERIFIED')


def cell(verdict, coverage=0.2, rate=0.5, unrelated=0.2, shuffled=0.2):
    side = {'source_coverage': coverage, 'occurrence_rate': rate, 'sentences_with_candidates': 20, 'ambiguous_matches': 1,
            'collision_candidates': 2, 'clean_occurrence_rate': 0.6, 'collision_occurrence_rate': 0.3}
    return {'verdict': verdict, 'entries': 40, 'failed': [], 'support': 3, 'dominance': 0.6, 'occurrence': 0.1, 'matched': side,
            'unrelated': {'occurrence_rate': unrelated}, 'shuffled_memory': {'matched': {'occurrence_rate': shuffled}},
            'advantage': rate - unrelated, 'interval': {'lower': 0.1, 'upper': 0.5}, 'insufficient_coverage': {'rows': 3},
            'zero_trigger': {'rows': 1}}


class Receipt(unittest.TestCase):
    def write_and_run(self, fit, record):
        with tempfile.TemporaryDirectory() as tmp:
            original = common.RESULTS
            common.RESULTS = Path(tmp)
            try:
                common.write_new(common.RESULTS / 'E01' / 'fit.json', fit)
                common.write_new(common.RESULTS / 'E01' / 'coverage.json', record)
                return e01_coverage.run()
            finally:
                common.RESULTS = original

    def test_the_node_passes_when_a_cell_is_verified(self):
        fit = {'registration': {'gate': {'coverage': 0.05}}, 'code_commit': 'a' * 40, 'written_at_utc': 'x',
               'tokenizer': {'tokenizer_json_sha256': 'c' * 64}, 'raw_dir': '/tmp/e01-raw', 'rows_sha256': 'd' * 64,
               'directions': {d: {'fit_rows': 10, 'cal_rows': 5, 'families': {'token': {'extracted_keys': 3, 'keys_with_support': 2,
                                                                                         'template_keys_removed': 1, 'collision_keys': 1,
                                                                                         'chosen': {}, 'closed_on_cal': False}}}
                              for d in common.DIRECTIONS}}
        record = {'verified': ['zh-my token'], 'open_directions': ['zh-my'], 'released_to_training': True, 'fit_sha256': 'b' * 64,
                  'dev_probe_rows': {'zh-my': 9, 'my-zh': 9}, 'conflict_rejection': {'zh-my': {'token': {}}},
                  'cells': {'zh-my': {'token': cell('E01_GAIN_VERIFIED')}, 'my-zh': {'token': cell('E01_NO_GAIN_ON_DEV_PROBE')}},
                  'checks': [{'name': 'committed_registration', 'ok': True, 'detail': ''}], 'checks_failed': []}
        value, digest = self.write_and_run(fit, record)
        self.assertEqual((value['status'], value['open_directions'], value['closed_directions'], value['released_to_training']),
                         ('PASS', ['zh-my'], ['my-zh'], True))
        self.assertEqual(value['cells']['zh-my']['token']['source_coverage'], 0.2)
        self.assertEqual((value['index']['fit']['committed_before_the_reading'], value['index']['rows']['zh-my']), (False, {'fit': 10, 'cal': 5, 'dev_probe': 9}))
        self.assertEqual(len(digest), 64)
        self.assertEqual(value['open_directions_read_from'], 'the verified cells, as coverage.json lists them')
        self.assertEqual(json.loads(json.dumps(value))['verified'], ['zh-my token'])
        self.assertEqual((value['index']['tokenizer']['tokenizer_json_sha256'], value['index']['raw_dir']), ('c' * 64, '/tmp/e01-raw'))
        self.assertEqual(value['conflict_rejection_reading'], ['zh-my token: no match on the 0 pairs'])
        self.assertEqual(e01_coverage.conflict_reading({'my-zh': {'token': {'pairs': 4, 'candidates': 10, 'collision_candidates': 6,
                                                                          'collision_occurrence_rate': 0.5, 'clean_occurrence_rate': 0.25}}}),
                         ['my-zh token: 6 of the 10 matches are keys with a second sense; they hit 0.500, the others 0.250'])

    def test_the_directions_come_from_the_cells_when_the_reading_file_lists_the_cells_as_directions(self):
        # the first probe wrote the names of the cells under open_directions; the reading is not repeated for that
        record = {'verified': ['zh-my token'], 'open_directions': ['zh-my token'], 'released_to_training': True,
                  'fit_sha256': 'b' * 64, 'dev_probe_rows': {'zh-my': 9, 'my-zh': 9},
                  'conflict_rejection': {'zh-my': {'token': {}}},
                  'cells': {'zh-my': {'token': cell('E01_GAIN_VERIFIED')}, 'my-zh': {'token': cell('E01_NO_GAIN_ON_DEV_PROBE')}},
                  'checks': [], 'checks_failed': []}
        fit = {'registration': {'gate': {}}, 'code_commit': 'a' * 40, 'written_at_utc': 'x',
               'tokenizer': {'tokenizer_json_sha256': 'c' * 64}, 'raw_dir': '/tmp/e01-raw', 'rows_sha256': 'd' * 64,
               'directions': {d: {'fit_rows': 1, 'cal_rows': 1, 'families': {}} for d in common.DIRECTIONS}}
        value, _ = self.write_and_run(fit, record)
        self.assertEqual((value['status'], value['open_directions'], value['closed_directions']), ('PASS', ['zh-my'], ['my-zh']))
        self.assertTrue(value['open_directions_read_from'].startswith('the verified cells; coverage.json was written by a first probe'))
        self.assertEqual(e01_coverage.directions_of(['my-zh phrase', 'zh-my token', 'zh-my phrase']), ['my-zh', 'zh-my'])


if __name__ == '__main__':
    unittest.main()
