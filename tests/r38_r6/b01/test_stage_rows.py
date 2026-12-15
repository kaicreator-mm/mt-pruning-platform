import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/r38_r6/b01'))

import stage_rows

DIRECTIONS = ('my-zh', 'zh-my')
EOS = stage_rows.EOS


def panel():
    """Ten sources per direction, the first one repeated (the R5 panel repeats rows)."""
    train = []
    for index in range(20):
        row = {'ids': [120000, 100 + index, 200 + index, 300 + index, EOS], 'start': 3,
               'direction': DIRECTIONS[index % 2], 'group': 'ALT_ARTICLE:%d' % index,
               'token_record_sha256': 'ref-%02d' % index}
        train.append(row)
        if index == 0:
            train.append(dict(row))
    return {'rows': {'train': train, 'probe': [], 'generation': []}, 'layers': [3, 8]}


def teacher(records):
    """index -> teacher token list, or 'length' for a capped output, or None for no output."""
    out = []
    for index, tokens in enumerate(records):
        if tokens is None:
            continue
        finish = 'eos' if tokens != 'length' else 'length'
        out.append({'kind': 'train', 'token_record_sha256': 'ref-%02d' % index,
                    'direction': DIRECTIONS[index % 2], 'prompt_tokens': 3,
                    'text': 't%d' % index, 'text_sha256': stage_rows.text_sha256('t%d' % index),
                    'finish': finish,
                    'tokens': tokens if finish == 'eos' else [9] * 640})
    return out


class StageRowTests(unittest.TestCase):
    def test_teacher_token_rows_skip_incomplete_and_identical_outputs(self):
        rows, skipped = stage_rows.teacher_token_rows(
            stage_rows.unique_sources(panel()['rows']['train']),
            teacher([[400, 500], [301, EOS], 'length', None, [303] * 600] + [[7, 8]] * 15))
        by_source = {r['source_record_sha256']: r for r in rows}
        self.assertEqual(set(by_source), {'ref-00'} | {'ref-%02d' % i for i in range(5, 20)})
        first = by_source['ref-00']
        # prompt + teacher tokens + EOS; the reference's own tokens end with EOS already.
        self.assertEqual(first['ids'], [120000, 100, 200, 400, 500, EOS])
        self.assertEqual((first['start'], first['origin'], first['group'], first['direction']),
                         (3, 'K128_TEACHER_TOKENS', 'KD_ALT_ARTICLE:0', 'my-zh'))
        self.assertEqual(first['token_record_sha256'], stage_rows.digest_ids(first['ids']))
        self.assertEqual(skipped, {'no_teacher_output': 1, 'truncated': 1, 'same_as_reference': 1,
                                   'too_long': 1})
        self.assertNotIn('ref-01', by_source)  # teacher tokens equal the reference tokens

    def test_a_teacher_record_for_another_prompt_is_refused(self):
        records = teacher([[400, 500]] + [[7, 8]] * 19)
        records[0]['prompt_tokens'] = 4
        with self.assertRaisesRegex(ValueError, 'does not match'):
            stage_rows.teacher_token_rows(stage_rows.unique_sources(panel()['rows']['train']), records)

    def test_pools_follow_the_reference_difficulty_rank_per_direction(self):
        sources = stage_rows.unique_sources(panel()['rows']['train'])
        reference = stage_rows.reference_rows(sources)
        self.assertEqual(len(reference), 20)  # the repeated source counts once
        teacher_rows, _ = stage_rows.teacher_token_rows(sources, teacher([[400 + i, 500 + i]
                                                                         for i in range(20)]))
        # my-zh: even indices, hardness decreasing with the index; zh-my: odd indices, increasing.
        # The probe's NLL is already per token, and the hardest rows here are the longest:
        # dividing by the token count again would turn the ranking upside down.
        difficulty = {'ref-%02d' % i: {'nll': (20 - i) if i % 2 == 0 else i,
                                       'tokens': (20 - i) ** 2 if i % 2 == 0 else (i + 1) ** 2}
                      for i in range(20)}
        pools = stage_rows.assign_pools(reference, teacher_rows, difficulty)
        pool_of = {r['token_record_sha256']: r['pool'] for r in reference}
        self.assertEqual(pool_of['ref-00'], 'persistent_errors')  # hardest my-zh (2 of 10)
        self.assertEqual(pool_of['ref-02'], 'persistent_errors')
        self.assertEqual(pool_of['ref-04'], 'normal_translation')
        self.assertEqual(pool_of['ref-18'], 'retention')         # easiest my-zh (2 of 10)
        self.assertEqual(pool_of['ref-19'], 'persistent_errors')  # hardest zh-my
        self.assertEqual(pool_of['ref-01'], 'retention')
        teacher_pool = {r['source_record_sha256']: r['pool'] for r in teacher_rows}
        self.assertEqual(teacher_pool['ref-00'], 'persistent_errors')   # follows its source
        self.assertEqual(teacher_pool['ref-04'], 'teacher_corrections')
        self.assertEqual(teacher_pool['ref-18'], 'retention')
        self.assertEqual(pools, {'my-zh:persistent_errors': 4, 'my-zh:teacher_corrections': 6,
                                 'my-zh:normal_translation': 6, 'my-zh:retention': 4,
                                 'zh-my:persistent_errors': 4, 'zh-my:teacher_corrections': 6,
                                 'zh-my:normal_translation': 6, 'zh-my:retention': 4})
        with self.assertRaisesRegex(ValueError, 'difficulty missing'):
            stage_rows.assign_pools(reference, teacher_rows, {})


if __name__ == '__main__':
    unittest.main()
