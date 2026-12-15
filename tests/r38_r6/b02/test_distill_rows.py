import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r6/b02', 'scripts/r38_r6/b01'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import torch

import distill_rows
import stage_rows

EOS = stage_rows.EOS
# A prompt [1, k, 4, 5] decodes to "translate `" + the text of token k + "`<think></think>".
TEXT = {1: 'translate `', 4: '`', 5: '<think></think>', 11: 'plain words', 12: 'room 42',
        14: 'a big ၅', 15: 'nothing', 16: 'calm water'}
DECODE = lambda ids: ''.join(TEXT[t] for t in ids)  # noqa: E731
TRANSLATION, DISTILLATION = (('translation', 1.0),), (('distillation', 1.0),)
BOTH = (('distillation', 0.5), ('translation', 0.5))


def source(key, direction, last):
    ids = [1, key, 4, 5, last, EOS]          # the prompt of four tokens, then the target
    return {'ids': ids, 'start': 4, 'direction': direction, 'group': 'G%d' % key,
            'token_record_sha256': stage_rows.digest_ids(ids)}


def teacher_row(row, tokens, pool):
    ids = row['ids'][:row['start']] + tokens
    return dict(row, ids=ids, group='KD_' + row['group'], origin='K128_TEACHER_TOKENS',
                token_record_sha256=stage_rows.digest_ids(ids), pool=pool,
                source_record_sha256=row['token_record_sha256'])


def entry(tokens):
    return {'tokens': torch.tensor(tokens), 'ids': torch.tensor([[t, 999] for t in tokens]),
            'probs': torch.tensor([[0.9, 0.1]] * len(tokens), dtype=torch.float32)}


def fixture():
    """Five sources: A differs from the teacher and has no digit; B agrees with it; C differs
    and has a digit; D agrees and has a digit; E has no complete teacher output."""
    a, b, c = source(11, 'my-zh', 21), source(15, 'my-zh', 22), source(12, 'my-zh', 23)
    d, e = source(14, 'zh-my', 24), source(16, 'zh-my', 25)
    teacher_a, teacher_c = teacher_row(a, [31, 32, EOS], 'teacher_corrections'), teacher_row(c, [33, 34, EOS], 'persistent_errors')
    stage = ([dict(row, pool='retention', origin='ALT_REFERENCE') for row in (b, e, d)]
             + [dict(a, pool='teacher_corrections', origin='ALT_REFERENCE'),
                dict(c, pool='persistent_errors', origin='ALT_REFERENCE'), teacher_a, teacher_c])
    cache = {a['token_record_sha256']: entry([31, 32, EOS]), c['token_record_sha256']: entry([33, 34, EOS]),
             b['token_record_sha256']: entry([22, EOS]), d['token_record_sha256']: entry([24, EOS])}
    r5_panel = {'rows': {'train': [a, b, c, d, e], 'probe': [], 'generation': []}, 'layers': (3, 11, 23, 37)}
    return r5_panel, stage, cache, (a, b, c, d, e), (teacher_a, teacher_c)


class BuildTests(unittest.TestCase):
    def test_the_rows_are_those_of_the_stage_panel_with_the_teacher_attached(self):
        r5_panel, stage, cache, (a, b, c, d, e), (teacher_a, teacher_c) = fixture()
        panel = distill_rows.build(r5_panel, stage, cache, DECODE)
        rows = panel['rows']['train']
        by_hash = {row['token_record_sha256']: row for row in rows}
        self.assertEqual(len(rows), 7)                         # five reference rows, two teacher rows
        # A teacher that says the reference: the reference row carries its distribution.
        self.assertEqual(by_hash[b['token_record_sha256']]['teacher_ids'], [[22, 999], [EOS, 999]])
        self.assertEqual([round(p, 6) for p in by_hash[d['token_record_sha256']]['teacher_probs'][0]], [0.9, 0.1])
        self.assertEqual(by_hash[d['token_record_sha256']]['teacher_measured'], [1, 1])
        self.assertEqual({k: panel['b02'][k] for k in ('positions', 'positions_with_a_distribution')}, (10, 10))
        self.assertNotIn('teacher_ids', by_hash[e['token_record_sha256']])
        self.assertEqual((by_hash[teacher_a['token_record_sha256']]['pool'],
                          by_hash[teacher_c['token_record_sha256']]['origin']), ('teacher_corrections', 'K128_TEACHER_TOKENS'))
        self.assertEqual([by_hash[row['token_record_sha256']]['source_has_digit'] for row in (a, b, c, d, e)],
                         [False, False, True, True, False])
        self.assertEqual({k: panel['b02'][k] for k in ('sources', 'reference_rows', 'sources_where_the_teacher_agrees',
                                                      'distillation_rows', 'sources_with_a_digit',
                                                      'sources_without_a_complete_teacher_output')},
                         {'sources': 5, 'reference_rows': 5, 'sources_where_the_teacher_agrees': 2,
                          'distillation_rows': 2, 'sources_with_a_digit': 2,
                          'sources_without_a_complete_teacher_output': 1})
        self.assertEqual((panel['rows']['probe'], panel['rows']['generation'], panel['layers']), ([], [], (3, 11, 23, 37)))

    def test_teacher_tokens_that_differ_from_the_stage_panel_are_refused(self):
        r5_panel, stage, cache, (a, _, _, _, _), _ = fixture()
        cache[a['token_record_sha256']] = entry([35, 36, EOS])
        with self.assertRaisesRegex(ValueError, 'differ from the teacher-token rows'):
            distill_rows.build(r5_panel, stage, cache, DECODE)


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        r5_panel, stage, cache, (self.a, self.b, self.c, self.d, self.e), (self.teacher_a, self.teacher_c) = fixture()
        panel = distill_rows.build(r5_panel, stage, cache, DECODE)
        self.rows = panel['rows']['train']
        self.h = {name: row['token_record_sha256'] for name, row in
                  (('a', self.a), ('b', self.b), ('c', self.c), ('d', self.d), ('e', self.e),
                   ('ta', self.teacher_a), ('tc', self.teacher_c))}

    def samples(self, arm):
        updates = distill_rows.schedule(self.rows, arm, steps=16)
        self.assertEqual(len(updates), 16)
        for update in updates:
            self.assertEqual(len(update), 4)
            self.assertEqual(Counter(row['direction'] for row, _ in update), {'my-zh': 2, 'zh-my': 2})
        name_of = {digest: name for name, digest in self.h.items()}
        return Counter((name_of[row['token_record_sha256']], tuple(sorted(terms)))
                       for update in updates for row, terms in update)

    def test_the_reference_arm_trains_every_source_on_its_reference(self):
        samples = self.samples('reference')
        self.assertEqual(set(samples), {(name, TRANSLATION) for name in ('a', 'b', 'c', 'd', 'e')})
        self.assertEqual(sorted(samples.values()), [10, 11, 11, 16, 16])   # 32 draws per direction

    def test_the_teacher_arm_distils_every_source_with_a_complete_teacher_output(self):
        samples = self.samples('teacher')
        self.assertEqual(set(samples), {(name, DISTILLATION) for name in ('ta', 'tc', 'b', 'd')})
        self.assertEqual(samples['d', DISTILLATION], 32)                # E is not drawn: D takes the direction
        # 32 my-zh draws over three sources: about eleven each, on the teacher's tokens or on the
        # reference the teacher agrees with.
        self.assertEqual(sum(samples[name, DISTILLATION] for name in ('ta', 'tc', 'b')), 32)
        self.assertTrue(all(samples[name, DISTILLATION] in (10, 11) for name in ('ta', 'tc', 'b')))

    def test_the_selected_arm_takes_the_reference_where_the_source_has_a_digit(self):
        samples = self.samples('selected')
        # C has a digit, so its teacher row is never drawn; A has none, so its reference is not.
        self.assertEqual(set(samples), {('ta', DISTILLATION), ('b', DISTILLATION), ('d', DISTILLATION),
                                        ('c', TRANSLATION), ('e', TRANSLATION)})
        self.assertEqual((samples['e', TRANSLATION], samples['d', DISTILLATION]), (16, 16))
        self.assertIn(samples['c', TRANSLATION], (10, 11))                # 32 draws over three sources
        self.assertEqual(samples['c', TRANSLATION] + samples['ta', DISTILLATION] + samples['b', DISTILLATION], 32)

    def test_the_mixed_arm_uses_both_teachers(self):
        samples = self.samples('mixed')
        self.assertEqual(set(samples), {('b', BOTH), ('d', BOTH), ('a', TRANSLATION), ('ta', DISTILLATION),
                                        ('c', TRANSLATION), ('tc', DISTILLATION), ('e', TRANSLATION)})
        self.assertEqual(samples['d', BOTH], 16)
        self.assertIn(samples['b', BOTH], (10, 11))
        # A source where the teachers differ: translation and distillation on alternate draws.
        for reference, teacher in (('a', 'ta'), ('c', 'tc')):
            draws = samples[reference, TRANSLATION] + samples[teacher, DISTILLATION]
            self.assertEqual((samples[reference, TRANSLATION], samples[teacher, DISTILLATION]),
                             ((draws + 1) // 2, draws // 2))

    def test_schedules_are_seeded_and_summarized(self):
        first = distill_rows.schedule(self.rows, 'selected', steps=16)
        self.assertEqual(first, distill_rows.schedule(self.rows, 'selected', steps=16))
        summary = distill_rows.summary(first)
        self.assertEqual((summary['updates'], summary['samples']), (16, 64))
        # A's draws sit on its teacher row; every other sample sits on a reference row.
        teacher_rows = summary['origins']['K128_TEACHER_TOKENS']
        self.assertIn(teacher_rows, (10, 11))
        self.assertEqual(summary['origins']['ALT_REFERENCE'], 64 - teacher_rows)
        translation = summary['term_sets']['translation']
        self.assertIn(translation, (26, 27))                             # C's draws and E's sixteen
        self.assertEqual(summary['term_sets']['distillation'], 64 - translation)
        self.assertEqual(summary['digit_sources'], translation)          # the digit sources C and D
        with self.assertRaises(ValueError):
            distill_rows.schedule(self.rows, 'uniform', steps=16)


class DigitTests(unittest.TestCase):
    def test_only_a_digit_inside_the_backticks_counts(self):
        self.assertTrue(distill_rows.source_has_digit('translate `room 42`<think></think>'))
        self.assertTrue(distill_rows.source_has_digit('x `a big ၅` <think></think>'))
        self.assertFalse(distill_rows.source_has_digit('x `plain words` <think></think>'))
        self.assertFalse(distill_rows.source_has_digit('effort 2 `words`'))          # outside the backticks
        self.assertTrue(distill_rows.source_has_digit('words 42'))                   # no backticks at all


if __name__ == '__main__':
    unittest.main()
