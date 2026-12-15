import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r6/b02', 'scripts/r38_r6/b01'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import torch

import kd_rows
import stage_rows

EOS = stage_rows.EOS


def source(prompt, reference, group='ALT_ARTICLE:1'):
    ids = prompt + reference
    return {'ids': ids, 'start': len(prompt), 'direction': 'my-zh', 'group': group,
            'token_record_sha256': stage_rows.digest_ids(ids)}


def cache_entry(tokens, probs):
    return {'tokens': torch.tensor(tokens), 'ids': torch.tensor([[t, 900, 901] for t in tokens]),
            'probs': torch.tensor(probs, dtype=torch.float32)}


class KdRowsTests(unittest.TestCase):
    """Distillation rows built from the teacher-probability cache."""

    def setUp(self):
        self.differing = source([1, 2, 3], [10, 11, 12])        # the teacher says something else
        self.equal = source([1, 2, 4], [10, 13, EOS])           # the teacher says the reference
        self.uncached = source([1, 2, 5], [14, 15])             # no cache entry
        self.sources = {r['token_record_sha256']: r for r in (self.differing, self.equal, self.uncached)}
        teacher_ids = [1, 2, 3, 20, 21, EOS]
        self.stage = [
            dict(self.differing, pool='persistent_errors', origin='ALT_REFERENCE'),
            dict(self.equal, pool='retention', origin='ALT_REFERENCE'),
            dict(self.uncached, pool='normal_translation', origin='ALT_REFERENCE'),
            {'ids': teacher_ids, 'start': 3, 'direction': 'my-zh', 'group': 'KD_ALT_ARTICLE:1',
             'token_record_sha256': stage_rows.digest_ids(teacher_ids), 'pool': 'persistent_errors',
             'origin': 'K128_TEACHER_TOKENS', 'source_record_sha256': self.differing['token_record_sha256']}]
        self.cache = {
            self.differing['token_record_sha256']: cache_entry(
                [20, 21, EOS], [[0.6, 0.3, 0.1], [0.5, 0.3, 0.2], [0.9, 0.06, 0.04]]),
            self.equal['token_record_sha256']: cache_entry(
                [10, 13, EOS], [[0.7, 0.2, 0.1], [0.34, 0.33, 0.33], [1.0, 0.0, 0.0]])}

    def test_a_row_carries_the_teacher_tokens_and_distribution_and_the_pool_of_its_source(self):
        rows = kd_rows.kd_rows(self.sources, self.cache, self.stage)
        self.assertEqual(len(rows), 2)                           # the source without a cache entry is skipped
        first = rows[0]
        self.assertEqual((first['ids'], first['start'], first['direction']), ([1, 2, 3, 20, 21, EOS], 3, 'my-zh'))
        # The identity rule of the stage's teacher-token rows: the row meets the stage panel's by hash.
        self.assertEqual(first['token_record_sha256'], self.stage[3]['token_record_sha256'])
        self.assertEqual((first['pool'], first['origin'], first['group']),
                         ('persistent_errors', 'K128_TEACHER_TOKENS', 'KD_ALT_ARTICLE:1'))
        self.assertEqual(first['teacher_ids'], [[20, 900, 901], [21, 900, 901], [EOS, 900, 901]])
        self.assertEqual([round(p, 6) for p in first['teacher_probs'][0]], [0.6, 0.3, 0.1])
        self.assertEqual(first['shared_prefix_with_reference'], 0)
        # The teacher that says the reference: the row is the reference row plus the distribution.
        second = rows[1]
        self.assertEqual(second['ids'], self.equal['ids'])
        self.assertEqual(second['token_record_sha256'], self.equal['token_record_sha256'])
        self.assertEqual((second['pool'], second['shared_prefix_with_reference']), ('retention', 3))

    def test_the_distillation_row_takes_the_pool_of_the_teacher_token_row(self):
        """In the middle band a source's reference row is `normal_translation` while its
        teacher-token row is `teacher_corrections`; the row keeps the teacher row's pool."""
        self.stage[0] = dict(self.differing, pool='normal_translation', origin='ALT_REFERENCE')
        self.stage[3] = dict(self.stage[3], pool='teacher_corrections')
        rows = kd_rows.kd_rows(self.sources, self.cache, self.stage)
        self.assertEqual((rows[0]['pool'], rows[1]['pool']), ('teacher_corrections', 'retention'))

    def test_two_teacher_token_rows_of_one_source_in_different_pools_are_refused(self):
        self.stage.append(dict(self.stage[3], pool='normal_translation',
                               token_record_sha256='0' * 64))
        with self.assertRaisesRegex(ValueError, 'two teacher-token rows'):
            kd_rows.kd_rows(self.sources, self.cache, self.stage)

    def test_the_positions_with_a_listed_distribution_are_carried_with_the_row(self):
        entry = dict(self.cache[self.differing['token_record_sha256']], measured=torch.tensor([1, 0, 1]))
        row = kd_rows.kd_rows(self.sources, dict(self.cache, **{self.differing['token_record_sha256']: entry}),
                              self.stage)[0]
        self.assertEqual((row['teacher_measured'], [sum(r['teacher_measured']) for r in kd_rows.kd_rows(
            self.sources, self.cache, self.stage)]), ([1, 0, 1], [3, 3]))   # a cache without the flag: every position

    def test_an_incomplete_distribution_is_refused(self):
        good = cache_entry([20, 21, EOS], [[0.6, 0.3, 0.1], [0.5, 0.3, 0.2], [0.9, 0.06, 0.04]])
        key = self.differing['token_record_sha256']
        cases = {
            'not renormalized': dict(good, probs=torch.tensor([[0.5, 0.3, 0.1], [0.5, 0.3, 0.2], [0.9, 0.06, 0.04]])),
            'a negative mass': dict(good, probs=torch.tensor([[0.8, 0.3, -0.1], [0.5, 0.3, 0.2], [0.9, 0.06, 0.04]])),
            'a position without candidates': dict(good, probs=torch.tensor([[0.6, 0.3, 0.1], [0.5, 0.3, 0.2]])),
            'no EOS at the end': dict(good, tokens=torch.tensor([20, 21, 22])),
            'fewer candidates than positions': dict(good, ids=torch.tensor([[20, 900, 901], [21, 900, 901]])),
            'tokens of another length': dict(good, tokens=torch.tensor([20, 21])),
            'a flag list of another length': dict(good, measured=torch.tensor([1, 0])),
        }
        for name, entry in cases.items():
            cache = dict(self.cache)
            cache[key] = entry
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'complete distribution'):
                kd_rows.kd_rows(self.sources, cache, self.stage)
        with self.assertRaisesRegex(ValueError, 'complete distribution'):    # a source the panel does not know
            kd_rows.kd_rows(self.sources, self.cache, self.stage[1:3])


if __name__ == '__main__':
    unittest.main()
