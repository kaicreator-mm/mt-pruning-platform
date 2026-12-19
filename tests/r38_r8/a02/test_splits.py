"""R38-R8 A02: the split of the dataset on a toy that has the shape of the real one.

600 rows in 300 pairs and two directions, some pairs of one family, some near duplicates and
some shared prefixes; 256 captured rows with the R7 roles. Standard library only.
"""
import hashlib
import importlib
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r8/a02', 'scripts/r38_r7', 'scripts/r38_r7/a01', '.'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import splits  # noqa: E402

PAIRS, DIRECTIONS = 300, ('my-zh', 'zh-my')


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


WORDS = ('春风', '夏雨', '秋叶', '冬雪', '山川', '河流', '湖泊', '森林', '城市', '村庄', '学校', '医院', '车站', '机场',
         '市场', '公园', '图书馆', '博物馆', '餐厅', '剧院', '音乐', '绘画', '文学', '历史', '科学', '数学', '物理', '化学',
         '医生', '教师', '学生', '工人', '农民', '渔民', '司机', '厨师', '作家', '歌手', '演员', '舞者')
MY_WORDS = tuple('w%02d' % k for k in range(40))


def sentence(i, table, lead):
    """Eight words chosen by a hash of (pair, position): two pairs hardly ever share enough
    trigrams to be near duplicates."""
    return lead % i + ' '.join(table[int(hashlib.blake2b(('%d:%d' % (i, k)).encode(), digest_size=2).hexdigest(), 16) % len(table)]
                               for k in range(8))


def toy():
    """The dataset rows and the capture positions of the toy: distinct sentences, some pairs of
    one family, thirty near duplicates and fifteen pairs with a shared prefix."""
    rows = []
    for i in range(PAIRS):
        source, target = sentence(i, WORDS, '%d句：'), sentence(i, MY_WORDS, '%d：')
        if 100 <= i < 130:                       # near duplicates of the first thirty, one word changed
            source = sentence(i - 100, WORDS, '%d句：').replace(WORDS[0], WORDS[5], 1)
        if 200 <= i < 215:                       # a shared substantive prefix with another pair
            source = '共同的前缀内容：' + source
        for direction in DIRECTIONS:
            first, second = direction.split('-')
            text, reference = (target, source) if first == 'my' else (source, target)
            rows.append({'sample_id': 'R7A01-pool-%04d' % i, 'semantic_family_id': 'ALT:article%d' % (i // 2),
                         'direction': direction, 'capability': 'pool%d' % (i % 6), 'source': text, 'target': reference,
                         'response_ids': list(range(5 + i % 7)), 'token_record_sha256': sha('%s-%d' % (direction, i))})
    captured = list(range(128))                               # 128 pairs, both directions
    meta = {'rows': [{'row': sha('%s-%d' % (d, i)), 'direction': d, 'pool': 'pool%d' % (i % 6),
                      'positions': list(range(8)), 'predicts_response': [False] * 4 + [True] * 4}
                     for i in captured for d in DIRECTIONS]}
    return rows, meta


def aligned_roles():
    """Roles that agree with the families: the first 64 captured pairs are R7 fit, the next 64
    R7 validation, so that a family never mixes the roles unless a test makes it."""
    return {sha('%s-%d' % (d, i)): ('fit' if i < 64 else 'validation') for i in range(128) for d in DIRECTIONS}


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.meta = toy()
        cls.roles = aligned_roles()
        cls.split = splits.build(cls.rows, cls.meta, cls.roles)      # about three seconds; built once

    def test_the_roles_alternate_by_row_hash_inside_a_direction(self):
        roles = splits.r7_roles(self.meta)
        for direction in DIRECTIONS:
            members = sorted(sha('%s-%d' % (direction, i)) for i in range(128))
            self.assertEqual([roles[m] for m in members[:6]], ['fit', 'validation'] * 3)
        self.assertEqual(Counter(roles.values()), {'fit': 128, 'validation': 128})

    def test_the_split_is_a_partition_that_keeps_every_link_whole(self):
        split = self.split
        self.assertEqual(len(split['rows']), 600)
        groups = Counter(row['group'] for row in split['rows'].values())
        self.assertEqual(sum(groups.values()), 600)
        self.assertEqual(set(groups) <= set(splits.GROUPS), True)
        self.assertEqual(dict(split['violations']), {})                # no link crosses groups
        self.assertLessEqual(groups['dev_probe'] // 2, splits.DEV_PROBE_PAIRS)
        self.assertLessEqual(groups['cal'] // 2, splits.CAL_PAIRS)
        for pair in {row['sample_id'] for row in self.rows}:
            self.assertEqual(len({split['rows'][r['token_record_sha256']]['group'] for r in self.rows
                                  if r['sample_id'] == pair}), 1)

    def test_near_duplicates_and_shared_prefixes_share_a_group(self):
        split = self.split
        for i in range(100, 130):                                    # the near duplicates
            self.assertEqual(split['rows'][sha('my-zh-%d' % i)]['component'],
                             split['rows'][sha('my-zh-%d' % (i - 100))]['component'])
        for i in range(201, 215):                                    # the shared prefixes
            self.assertEqual(split['rows'][sha('zh-my-%d' % i)]['component'],
                             split['rows'][sha('zh-my-200')]['component'])
        self.assertGreaterEqual(split['links']['near_duplicate'], 30)
        self.assertGreaterEqual(split['links']['shared_prefix'], 14)

    def test_an_r7_fit_row_never_lands_in_dev_probe(self):
        split = self.split
        for key, row in split['rows'].items():
            if row['r7_split'] == 'fit':
                self.assertIn(row['group'], ('fit', 'cal'), key)
        self.assertNotIn('r7_fit_row_in_dev_probe', split['violations'])

    def test_a_component_that_holds_both_roles_goes_to_cal(self):
        # one R7 validation pair joins the family of an R7 fit pair: the component cannot be
        # dev_probe, its validation rows are demoted and it is placed in cal
        rows = [dict(row) for row in self.rows]
        for row in rows:
            if row['sample_id'].endswith('%04d' % 64):
                row['semantic_family_id'] = 'ALT:article15'          # the family of the fit pairs 30 and 31
        components, _, _, _ = splits.link(rows)
        merged = [c for c in components if any(r['sample_id'].endswith('%04d' % 64) for r in c)][0]
        facts = splits.component_facts(merged, 0, self.roles)
        self.assertEqual((facts['r7_fit_rows'], facts['r7_validation_rows'], facts['demoted']), (4, 2, 2))
        groups = splits.assign([facts])
        self.assertEqual(groups, {0: 'cal'})

    def test_every_eligible_captured_validation_pair_reaches_dev_probe(self):
        groups = self.split['groups'] if 'groups' in self.split else splits.summarize(self.split, self.rows)
        self.assertEqual(groups['dev_probe']['captured_r7_fit_rows'], 0)
        # validation pairs 100 to 127 are near duplicates of fit pairs and are demoted; the other 36
        self.assertEqual(groups['dev_probe']['captured_r7_validation_rows'], 72)
        self.assertEqual(groups['fit']['captured_r7_fit_rows'] + groups['cal']['captured_r7_fit_rows'], 128)

    def test_the_dataset_must_have_the_registered_shape(self):
        with self.assertRaises(ValueError):
            splits.build(self.rows[:-1], self.meta, self.roles)
        twice = self.rows + [dict(self.rows[0])]
        with self.assertRaises(ValueError):
            splits.build(twice, self.meta, self.roles)
        meta = dict(self.meta, rows=self.meta['rows'] + [{'row': 'not-a-row', 'direction': 'my-zh', 'pool': 'x',
                                                           'positions': [0], 'predicts_response': [False]}])
        with self.assertRaises(ValueError):
            splits.build(self.rows, meta, self.roles)

    def test_the_digest_binds_the_assignment(self):
        split = splits.build(self.rows, self.meta, self.roles)
        first = splits.digest(split)
        again = splits.build(self.rows, self.meta, self.roles)
        self.assertEqual(splits.digest(again), first)
        key = next(iter(again['rows']))
        again['rows'][key]['group'] = 'fit' if again['rows'][key]['group'] != 'fit' else 'cal'
        self.assertNotEqual(splits.digest(again), first)

    def test_the_template_is_stripped_before_a_text_is_compared(self):
        try:
            from mtpruning.corpus import build_prompt
        except ImportError:
            self.skipTest('the mtpruning package is not in this tree')
        for first, second in (('zh', 'my'), ('my', 'zh')):
            prompt, _ = build_prompt(first, second, '被包裹的句子 contents 123')
            self.assertEqual(splits.strip_template(prompt), '被包裹的句子 contents 123')
        with self.assertRaises(ValueError):
            splits.strip_template('not a prompt')

    def test_the_document_summarizes_the_groups(self):
        split = splits.build(self.rows, self.meta, self.roles)
        manifest = {'train_sha256': 't' * 64}
        document = splits.document(split, self.rows, manifest, self.meta, 'p' * 64)
        json.dumps(document, allow_nan=False)
        self.assertEqual(sum(g['rows'] for g in document['groups'].values()), 600)
        self.assertEqual(sum(g['captured_rows'] for g in document['groups'].values()), 256)
        self.assertEqual(document['components']['count'], len(split['components']))
        self.assertEqual(sum(int(k) * v for k, v in document['components']['pairs_histogram'].items()), 300)
        self.assertEqual(document['groups']['dev_probe']['captured_r7_validation_rows'], 72)
        self.assertEqual(document['groups']['dev_probe']['captured_r7_fit_rows'], 0)


if __name__ == '__main__':
    unittest.main()
