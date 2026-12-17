"""The R7 Dataset Factory: torch-free rules of the six capability pools."""
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r7', 'scripts/r38_r7/a01'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import dataset_factory as factory
import textutil


def item(index, article, **changes):
    features = {'negation': 0, 'role': 0, 'entity': 0, 'number': 0, 'rare': 0, 'chars': 50}
    features.update(changes)
    return {'id': 'SNT.%s.%d' % (article, index), 'article': article, 'features': features}


class DatasetFactoryTests(unittest.TestCase):
    def test_module_imports_without_torch(self):
        code = 'import sys; sys.path[:0] = sys.argv[1:3]; import dataset_factory; print("torch" in sys.modules)'
        done = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(ROOT / 'scripts/r38_r7'),
                               str(ROOT / 'scripts/r38_r7/a01')], capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, 'False'), done.stderr)

    def test_cue_patterns(self):
        yes = factory.NEGATION.findall('\u4e0d\u53bb \u6ca1\u6709 \u5426\u5b9a \u522b\u53bb \u672a\u77e5')
        self.assertEqual(len(yes), 5)
        self.assertEqual(factory.NEGATION.findall('\u975e\u5e38 \u522b\u4eba \u5206\u522b'), [])
        self.assertEqual(len(factory.ROLE.findall('\u95ee\u4ed6 \u6bd4\u4ed6\u9ad8 \u7ed9\u4f60')), 3)
        self.assertEqual(factory.ROLE.findall('\u95ee\u9898 \u6bd4\u5982'), [])
        self.assertEqual(len(factory.ENTITY.findall('\u533b\u9662 \u5927\u5b66 \u5317\u4eac\u5e02')), 3)
        self.assertEqual(len(factory.UNIT.findall('\u4e09\u5e74 \u516c\u91cc')), 3)
        self.assertEqual(factory.words('\u1019\u101f\u102d\u102f\u1000\u3002', factory.MY_NEGATION), 1)

    def test_numerals_and_quality(self):
        self.assertEqual(factory.numerals('\u1041\u1042 \u548c 7'), ['12', '7'])
        self.assertEqual(factory.quality('\u4eca\u5929\u5929\u6c14\u5f88\u51b7\u3002',
                                         '\u1001\u1031\u1014\u1031\u102c\u1038\u1016\u102d\u1014\u200b'), [])
        self.assertIn('digits_differ', factory.quality('7 \u70b9', '\u1043 \u1000\u1031\u1014\u1031\u102c\u1038'))
        self.assertIn('length', factory.quality('\u77ed', '\u1001\u1031\u1014\u1031\u102c\u1038\u1016\u102d\u1014\u200b'))
        self.assertIn('script', factory.quality('abcdef', '\u1001\u1031\u1014\u1031\u102c\u1038\u1016\u102d\u1014\u200b'))

    def test_features_and_admission(self):
        f = factory.features('\u4e0d\u53bb\u533b\u9662 3 \u516c\u91cc', 'NY times \u1019\u101f\u102d\u102f\u1000', 2)
        self.assertEqual((f['negation'], f['entity'], f['number'], f['rare']), (2, 5, 2, 2))
        self.assertTrue(factory.admits('negation_roles', item(1, 'a', negation=1)))
        self.assertFalse(factory.admits('negation_roles', item(1, 'a')))
        self.assertFalse(factory.admits('general_retention', item(1, 'a', number=1)))
        self.assertTrue(factory.admits('general_retention', item(1, 'a', role=2)))
        self.assertTrue(factory.admits('long_sentence', item(1, 'a', chars=120)))
        self.assertFalse(factory.admits('long_sentence', item(1, 'a', chars=119)))

    def test_select_pools_quota_article_cap_and_ties(self):
        items = [item(10 * a + i, 'A%d' % a, negation=1 + (i == 2)) for a in range(40) for i in range(3)]
        items += [item(1000 + i, 'B%d' % i, number=3) for i in range(55)]
        items += [item(2000 + i, 'C%d' % i, chars=200) for i in range(10)]
        items += [item(3000 + i, 'D%d' % i) for i in range(8)]
        items += [item(4000 + i, 'E%d' % i, entity=2) for i in range(5)]
        items += [item(5000 + i, 'F%d' % i, rare=2) for i in range(5)]
        chosen = factory.select(items, 50)
        self.assertEqual({p: len(v) for p, v in chosen.items()},
                         {'rare_word_loanword': 5, 'entity_poi': 5, 'number_time_unit': 50,
                          'negation_roles': 50, 'long_sentence': 10, 'general_retention': 8})
        negation = chosen['negation_roles']
        self.assertTrue(all(c['features']['negation'] == 2 for c in negation[:40]))
        self.assertEqual([c['id'] for c in negation[40:]], sorted(c['id'] for c in negation[40:]))
        self.assertLessEqual(max(Counter(c['article'] for c in negation).values()), factory.PER_ARTICLE)
        ids = [c['id'] for v in chosen.values() for c in v]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(chosen, factory.select(list(reversed(items)), 50))

    def test_near_duplicate_of_evaluation(self):
        evaluation = [('G1', 'abcdefghijklmnop', 'qwertzuiopasdfgh')]
        hashes = {textutil.sha(t) for t in ('zzzzzzzzzzzzzzzz',)}
        index = textutil.NearDuplicates([(g, textutil.normalize(t)) for g, s, r in evaluation
                                         for t in (s, r)])
        self.assertTrue(factory.near_evaluation('abcdefghijklmnopx', 'x', hashes, index))
        self.assertTrue(factory.near_evaluation('Abcdefghijklmnop, ', 'x', hashes, index))
        self.assertTrue(factory.near_evaluation('QWERTZUIOPASDFGH.', 'x', hashes, index))
        self.assertTrue(factory.near_evaluation('zzzzzzzzzzzzzzzz', 'x', hashes, index))
        self.assertFalse(factory.near_evaluation('hello there friend', 'nothing alike', hashes, index))

    def test_used_ids_union_the_fit_rows_and_normalize_their_ids(self):
        contract = {'rows': [{'source_corpus': 'ALT', 'source_id': 'ALT:SNT.1.1'},
                             {'source_corpus': 'ALT', 'source_id': 'ALT:t:SNT.2.3'},
                             {'source_corpus': 'ALT', 'source_id': 'ALT:SNT.4.5-2'},
                             {'source_corpus': 'OmniL2L', 'source_id': 'OMNIL2L:4'}]}
        self.assertEqual(factory.base_id('ALT:t:SNT.1022735.2026-6'), 'SNT.1022735.2026')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'ids.txt'
            path.write_text('"alt_id":"SNT.1.1"' + chr(10) + 'SNT.9.9' + chr(10) + 'done' + chr(10),
                             encoding='utf-8')
            ids, report = factory.used_alt_ids(path, contract)
            self.assertEqual(ids, {'SNT.1.1', 'SNT.9.9', 'SNT.2.3', 'SNT.4.5'})
            self.assertEqual(report, {'scanned': 2, 'fit_rows': 3, 'fit_rows_named_in_scan': 1})
            path.write_text('SNT.9.9' + chr(10), encoding='utf-8')
            self.assertEqual(factory.used_alt_ids(path, contract)[0],
                             {'SNT.1.1', 'SNT.9.9', 'SNT.2.3', 'SNT.4.5'})

    def test_known_index_covers_evaluation_and_used_training_rows(self):
        zh = {'SNT.1.1': 'abcdefghijklmnop', 'SNT.2.2': 'zzzzzzzzzzzzzzzz'}
        my = {'SNT.1.1': 'qwertzuiopasdfgh', 'SNT.2.2': 'hello there friend'}
        index = factory.known_index([('G', 'yyyxyxyxyxyxyxyx', 'pppppppppppppppp')], zh, my, {'SNT.1.1'})
        self.assertEqual(len(index.sizes), 2)       # one evaluation group and one used sentence
        self.assertEqual(len(index.exact), 4)       # two texts each
        hashes = factory.contract_hashes({'rows': [{'source_normalized_sha256': 'a', 'target_normalized_sha256': 'b'}]})
        self.assertEqual(hashes, {'a', 'b'})
        self.assertTrue(factory.near_evaluation('abcdefghijklmnopx', 'x', hashes, index))
        self.assertTrue(factory.near_evaluation('qwertzuiopasdfgh.', 'x', hashes, index))
        self.assertFalse(factory.near_evaluation('zzzzzzzzzzzzzzzz', 'x', hashes, index))
        self.assertFalse(factory.near_evaluation('hello there friend', 'x', hashes, index))

    def test_a_protected_contract_row_is_not_read(self):
        with self.assertRaises(RuntimeError):
            factory.evaluation_index({'rows': [{'protected': True}]}, [], [], [])

    def test_rare_tokens_need_content(self):
        tokens = ['\u2581abc', '\u2581', '.', '\u2581xy']
        self.assertEqual(factory.token_rare(tokens, Counter({t: 1 for t in tokens} | {'\u2581xy': 5})),
                         ['\u2581abc'])


if __name__ == '__main__':
    unittest.main()
