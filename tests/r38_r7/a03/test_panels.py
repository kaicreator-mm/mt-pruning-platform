"""The R7 development panels: a pure, frozen selection over the authored labels."""
import copy
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r7', 'scripts/r38_r7/a03'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import panels
import textutil


class PanelSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.labels = panels.load_labels()
        cls.rows = panels.select(cls.labels)

    def test_modules_import_without_torch(self):
        for module in ('panels', 'textutil', 'build_panels'):
            code = 'import sys; sys.path[:0] = sys.argv[1:3]; import %s; print("torch" in sys.modules)' % module
            done = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(ROOT / 'scripts/r38_r7'),
                                   str(ROOT / 'scripts/r38_r7/a03')], capture_output=True, text=True)
            self.assertEqual((done.returncode, done.stdout.strip()), (0, 'False'), done.stderr)

    def test_labels_are_the_384_labelled_candidates(self):
        self.assertEqual(len(self.labels), 384)
        self.assertEqual(Counter(r['reference_quality'] for r in self.labels),
                         {'adequate': 349, 'questionable': 33, 'wrong': 2})
        self.assertEqual(Counter(r['direction'] for r in self.labels), {'my-zh': 192, 'zh-my': 192})
        self.assertEqual(len({r['group'] for r in self.labels}), 384)
        self.assertTrue(all(r['primary_capability'] in r['capabilities'] for r in self.labels))

    def test_sizes_and_screen(self):
        rows = self.rows
        self.assertEqual(len(rows), 192)
        self.assertEqual(Counter(r['panel'] for r in rows), panels.PANELS)
        for panel, size in panels.PANELS.items():
            for direction in panels.DIRECTIONS:
                subset = [r for r in rows if r['panel'] == panel and r['direction'] == direction]
                self.assertEqual(len(subset), size // 2)
                self.assertEqual([r['index'] for r in subset], list(range(size // 2)))
                self.assertEqual([r['source_sha256'] for r in subset],
                                 sorted(r['source_sha256'] for r in subset))
                self.assertEqual([r['screen'] for r in subset],
                                 [i < 8 for i in range(size // 2)])
        self.assertEqual(sum(r['screen'] for r in rows), 64)
        self.assertEqual(Counter(r['direction'] for r in rows), {'my-zh': 96, 'zh-my': 96})

    def test_only_adequate_references_and_unique_rows(self):
        self.assertTrue(all(r['reference_quality'] == 'adequate' and not r['train_allowed']
                            for r in self.rows))
        for key in ('row', 'group', 'family', 'source_sha256'):
            self.assertEqual(len({r[key] for r in self.rows}), 192, key)

    def test_panel_membership(self):
        for panel, members in (('DEV_KNOWLEDGE', panels.KNOWLEDGE), ('DEV_COMPUTATION', panels.COMPUTATION)):
            self.assertTrue(all(r['primary_capability'] in members
                                for r in self.rows if r['panel'] == panel))
        retention = [r for r in self.rows if r['panel'] == 'DEV_RETENTION']
        self.assertTrue(all(r['difficulty'] == 1 for r in retention))

    def test_long_context_takes_the_longest_sources(self):
        chosen = {(r['direction'], r['row']) for r in self.rows}
        for direction in panels.DIRECTIONS:
            longest = min(r['source_chars'] for r in self.rows
                          if r['panel'] == 'DEV_LONG_CONTEXT' and r['direction'] == direction)
            others = [r for r in self.rows if r['direction'] == direction
                      and r['panel'] != 'DEV_LONG_CONTEXT']
            self.assertLessEqual(max(r['source_chars'] for r in others), longest)

    def test_retention_takes_the_easiest_remaining_rows(self):
        for direction in panels.DIRECTIONS:
            taken = {r['row'] for r in self.rows if r['direction'] == direction}
            hardest = max(panels.retention_tier(r) for r in self.rows
                          if r['panel'] == 'DEV_RETENTION' and r['direction'] == direction)
            left = [r for r in self.labels if r['direction'] == direction
                    and r['reference_quality'] == 'adequate' and r['row'] not in taken]
            self.assertTrue(left)
            self.assertLessEqual(hardest, min(panels.retention_tier(r) for r in left))

    def test_an_excluded_candidate_is_replaced_and_sizes_hold(self):
        victim = next(r for r in self.rows if r['panel'] == 'DEV_KNOWLEDGE')
        rows = panels.select(self.labels, excluded=[victim['row']])
        self.assertNotIn(victim['row'], {r['row'] for r in rows})
        self.assertEqual(Counter(r['panel'] for r in rows), panels.PANELS)

    def test_a_shared_family_keeps_the_lower_source_hash(self):
        labels = copy.deepcopy(self.labels)
        pair = sorted((r for r in labels if r['reference_quality'] == 'adequate'
                       and r['direction'] == 'zh-my' and r['primary_capability'] == 'terminology'),
                      key=panels.by_hash)[:2]
        pair[1]['family'] = pair[0]['family']
        rows = panels.select(labels)
        self.assertIn(pair[0]['row'], {r['row'] for r in rows})
        self.assertNotIn(pair[1]['row'], {r['row'] for r in rows})

    def test_apportion_largest_remainder(self):
        self.assertEqual(panels.apportion({'a': 5, 'b': 3, 'c': 2}, 7), {'a': 4, 'b': 2, 'c': 1})
        self.assertEqual(panels.apportion({'b': 1, 'a': 1}, 1), {'a': 1, 'b': 0})
        self.assertEqual(panels.apportion({'a': 2, 'b': 2}, 4), {'a': 2, 'b': 2})
        with self.assertRaises(ValueError):
            panels.apportion({'a': 1}, 2)

    def test_summary_and_manifest_carry_no_text(self):
        built = [dict(r, ids=[1, 2, 3], start=3, source_span=(0, 1), source='x', reference='y',
                      response_ids=[4, 5], reference_tokens=2, generation_cap=50,
                      token_record_sha256=textutil.sha(textutil.canon([1, 2, 3])),
                      prompt_token_sha256=textutil.sha(textutil.canon([1, 2, 3]))) for r in self.rows]
        panels.validate(built)
        summary = panels.summarize(built)
        self.assertEqual((summary['rows'], summary['screen_rows'], summary['families']), (192, 64, 192))
        record = panels.manifest(built, {'panel_batch': 'b', 'panel_sha256': 's', 'summary': summary,
                                         'isolation': {}, 'exposure': {}})
        self.assertEqual(sorted(record['rows'][0]), sorted(panels.LABEL_KEYS + (
            'panel', 'index', 'screen', 'token_record_sha256', 'prompt_tokens', 'source_span')))
        with self.assertRaises(ValueError):
            panels.validate([dict(built[0], reference_quality='wrong')] + built[1:])
        with self.assertRaises(ValueError):
            panels.validate(built[:-1])


if __name__ == '__main__':
    unittest.main()
