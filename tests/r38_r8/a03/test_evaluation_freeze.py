"""R38-R8 A03: the protocol freeze against the in-tree R7 records and on toy rows.

The historical baselines and the independent candidates are read from files the repository
carries; the isolation of development from training texts is checked on toy rows because the
real panels and dataset stay on the V100. Standard library only.
"""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r7', 'scripts/r38_r7/a03'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import r8_common  # noqa: E402

spec = importlib.util.spec_from_file_location('_r8_evaluation_freeze',
                                              str(ROOT / 'scripts/r38_r8/a03/evaluation_freeze.py'))
freeze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(freeze)

PANEL_SHA = '9fe3ca0e0f3f4ea874bd3058023f9597d157ab1ba8cbba7788a56352f8a0091a'
STRATEGIES = ('D04', 'N02', 'L01', 'L02', 'B02', 'X01', 'Q01', 'Q02')


def tree(name):
    return json.loads((freeze.R7 / 'a03' / name).read_bytes())


class HistoricalBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checks = freeze.Checks()
        cls.result = freeze.historical(PANEL_SHA, cls.checks)

    def classes(self, arm):
        return {d: {c: n for c, n in self.result['arms'][arm]['classes_on_screen'][d].items() if c in freeze.CLASSES}
                for d in freeze.DIRECTIONS}

    def test_the_four_arms_bind_without_a_failure(self):
        self.assertEqual(self.checks.failed(), [])
        self.assertEqual(sorted(self.result['arms']), ['S0', 'S1', 'T0', 'T1'])
        for arm in freeze.ARMS:
            self.assertEqual(self.result['arms'][arm]['status'], 'CHAIN_TERMINAL')
            self.assertEqual(self.result['arms'][arm]['runtime'], freeze.RUNTIMES[arm])
            self.assertEqual(len(self.result['arms'][arm]['marks_sha256']), 64)

    def test_the_classes_of_the_screening_rows_are_counted_by_direction(self):
        for arm in ('S0', 'T0'):                                  # every output of these two has a line
            self.assertEqual(sum(sum(d.values()) for d in self.classes(arm).values()), 64)
            self.assertTrue(all(sum(d.values()) == 32 for d in self.classes(arm).values()), self.classes(arm))
        total = {arm: {c: sum(d.get(c, 0) for d in self.classes(arm).values()) for c in freeze.CLASSES}
                 for arm in ('S0', 'T0')}
        self.assertEqual(total['S0'], {'correct': 46, 'minor': 14, 'major': 4})
        self.assertEqual(total['T0'], {'correct': 58, 'minor': 6, 'major': 0})

    def test_inherited_marks_are_counted_not_judged(self):
        inherited = {arm: self.result['arms'][arm]['outputs_inheriting_a_mark'] for arm in freeze.ARMS}
        self.assertEqual(inherited, {'S0': 0, 'S1': 20, 'T0': 0, 'T1': 12})

    def test_every_pair_carries_both_directions_and_the_panels(self):
        self.assertEqual(sorted(self.result['paired_chrfpp']), sorted(freeze.PAIRS))
        for name in freeze.PAIRS:
            self.assertEqual(sorted(self.result['paired_chrfpp'][name]['all']), sorted(freeze.DIRECTIONS))
            self.assertEqual(len(self.result['paired_chrfpp'][name]['by_panel_direction']), 8)
            self.assertEqual(sorted(self.result['class_transitions'][name]['all']), sorted(freeze.DIRECTIONS))
        self.assertFalse(self.result['complete_panel'])
        self.assertEqual(self.result['rows_never_generated_in_r7'], 128)

    def test_another_panel_or_a_drifted_record_is_refused(self):
        checks = freeze.Checks()
        freeze.historical('0' * 64, checks)
        self.assertEqual(checks.failed(), ['historical_baselines_bound'])
        self.assertEqual(freeze.Checks().add('x', 1, 'one'), True)
        self.assertEqual(freeze.Checks().failed(), [])


class MarksTests(unittest.TestCase):
    def test_each_line_is_counted_by_the_direction_of_its_row_key(self):
        text = '# a comment line\n' \
               'abc123 S0 correct kept : faithful\n' \
               'abc123 S0 minor lost : a wrong word\n' \
               'def456 S1 correct kept awkward : stiff\n' \
               'abc123 S0 garbled kept : not a class\n' \
               'zzz999 S9 correct kept : not a row\n'
        classes, unparsed = freeze.classes_from_marks(text, {'abc123': 'my-zh', 'def456': 'zh-my'})
        self.assertEqual(classes['my-zh'], {'correct': 1, 'minor': 1, 'facts_lost': 1})
        self.assertEqual(classes['zh-my'], {'correct': 1, 'facts_lost': 0, 'fluency_awkward': 1})
        self.assertEqual(unparsed, {'garbled': 1, 'unknown key': 1})


class IndependentSetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.labels = tree('manifest-v1.json')['rows'], tree('labels-v1.json')['rows']

    def test_the_candidates_outside_the_panels_are_counted_not_read(self):
        checks = freeze.Checks()
        pool = freeze.independent(self.manifest, self.labels, checks)['candidate_pool']
        self.assertEqual(checks.failed(), [])
        self.assertEqual((pool['adequate'], pool['adequate_not_in_panels'],
                          pool['in_families_outside_the_panels']), (349, 157, 156))
        self.assertEqual(pool['rows_by_direction'], {'my-zh': 80, 'zh-my': 76})
        self.assertEqual(pool['families'], 156)

    def test_only_adequate_candidates_outside_the_panel_families_count(self):
        checks = freeze.Checks()
        everything = [{'source_sha256': r['source_sha256'], 'direction': r['direction'], 'family': r['family']}
                      for r in self.labels]
        pool = freeze.independent(everything, self.labels, checks)['candidate_pool']
        self.assertEqual((pool['adequate_not_in_panels'], pool['in_families_outside_the_panels']), (0, 0))
        self.assertEqual(freeze.independent([], self.labels, freeze.Checks())['candidate_pool']
                         ['adequate_not_in_panels'], 349)

    def test_a_panel_row_that_is_not_a_labelled_candidate_is_refused(self):
        checks = freeze.Checks()
        freeze.independent([{'source_sha256': 'f' * 40, 'direction': 'my-zh', 'family': 'x'}], self.labels, checks)
        self.assertEqual(checks.failed(), ['independent_set_recorded'])


class IsolationTests(unittest.TestCase):
    """Development against training texts on toy rows."""

    LONG = '春风夏雨秋叶冬雪山川河流森林城市村庄学校医院车站机场市场公园图书馆博物馆餐厅剧院音乐'

    def rows(self, targets):
        panel = [{'panel': 'DEV_T', 'token_record_sha256': 'p%d' % i, 'source': source, 'reference': 'ref %d' % i}
                 for i, source in enumerate((self.LONG, '医院的图书馆在车站旁边的市场里面'))]
        dataset = [{'token_record_sha256': 't%d' % i, 'source': 'prompt %d' % i, 'target': target}
                   for i, target in enumerate(targets)]
        split = {'rows': {row['token_record_sha256']: {'group': ('fit', 'cal', 'dev_probe')[i % 3]}
                          for i, row in enumerate(dataset)}}
        return panel, dataset, split

    def test_an_exact_and_a_near_duplicate_are_found_and_a_distinct_text_is_not(self):
        near = self.LONG.replace('冬', '湖', 1)
        panel, dataset, split = self.rows([self.LONG, near, '完全不同的另一句话内容'])
        checks = freeze.Checks()
        result = freeze.isolation(dataset, panel, split, checks)
        self.assertEqual(result['hits'], {'exact:fit': 1, 'near:cal': 1})
        self.assertEqual(result['examples'][0][:2], ['t0', 'dev:DEV_T:p0'])
        self.assertEqual(checks.failed(), ['development_vs_training'])

    def test_the_development_side_is_indexed_once(self):
        panel, dataset, split = self.rows(['prompt 0', 'prompt 1'])
        checks = freeze.Checks()
        result = freeze.isolation(dataset, panel, split, checks)
        self.assertEqual((result['hits'], result['training_rows'], result['development_rows']), ({}, 2, 2))
        self.assertEqual(checks.failed(), [])

    def test_the_rule_is_that_of_r7(self):
        self.assertEqual(freeze.textutil.NEAR_DUPLICATE_JACCARD, 0.80)
        panel, dataset, split = self.rows(['x'])
        self.assertIn('0.80', freeze.isolation(dataset, panel, split, freeze.Checks())['rule'])


class DevelopmentTests(unittest.TestCase):
    """The panel facts and the decoding text on toy rows."""

    @staticmethod
    def rows():
        rows = [{'token_record_sha256': '%064d' % (i + 1), 'panel': 'DEV_T', 'direction': 'my-zh', 'index': i,
                 'screen': i < 8, 'train_allowed': False, 'reference_quality': 'adequate', 'semantic_family': 'f%d' % i,
                 'reference_tokens': 10 + i, 'generation_cap': min(384, max(64, 10 + i + 48)), 'start': 20 + i,
                 'source': 'source %d' % i, 'reference': 'reference %d' % i} for i in range(8)]
        manifest = [{'token_record_sha256': r['token_record_sha256'], 'family': r['semantic_family'],
                     'screen': r['screen'], 'pool_role': 'fresh', 'difficulty': 2, 'prompt_tokens': 20}
                    for r in rows]
        preflight = {'panel_sha256': PANEL_SHA, 'panel_batch': 'b', 'labels_sha256': 'l', 'csv_sha256': 'c',
                     'status': 'R38_R7_A03_PANEL_PASS', 'source_commit': 's', 'isolation': {}, 'exposure': {}}
        return rows, manifest, preflight

    def call(self, rows, manifest, preflight):
        checks = freeze.Checks()
        return freeze.development({'rows': rows}, preflight, {'rows': manifest, 'panel_sha256': PANEL_SHA},
                                  'p' * 64, checks), checks

    def test_the_cap_text_and_the_context_bound_follow_the_rule(self):
        result, checks = self.call(*self.rows())
        self.assertEqual(checks.failed(), ['panel_identity'])                      # eight toy rows, not 192
        self.assertEqual(result['decoding']['generation_cap'],
                         'min(384, max(64, reference tokens + 48)) per row, as the panels were built')
        self.assertEqual(result['decoding']['max_prompt_plus_cap'], 27 + 65)      # the longest prompt and its cap
        self.assertIn('p' * 64, result['decoding']['native'])
        self.assertEqual(result['screen_64']['pool_role'], {'fresh': 8})

    def test_a_row_with_another_cap_or_a_trainable_row_is_refused(self):
        rows, manifest, preflight = self.rows()
        rows[3]['generation_cap'] = 65
        rows[5]['train_allowed'] = True
        _, checks = self.call(rows, manifest, preflight)
        for name in ('generation_cap_rule', 'panel_rows_not_trainable'):
            self.assertIn(name, checks.failed())


class ProtocolTests(unittest.TestCase):
    def test_every_strategy_has_a_control_and_the_gates_are_bound(self):
        self.assertTrue(set(STRATEGIES) <= set(freeze.CONTROLS), sorted(freeze.CONTROLS))
        for name, controls in freeze.CONTROLS.items():
            if name != 'rule':
                self.assertTrue(controls and all(c.isascii() for c in controls), name)
        self.assertIn('own path', freeze.CONTROLS['rule'])
        self.assertEqual(freeze.BOOTSTRAP['resamples'], 1000)
        self.assertIn('seed %d' % freeze.REVIEW_SEED, freeze.REVIEW['blinding'])
        self.assertEqual(freeze.CAP_RULE, (64, 48, 384))
        self.assertEqual(freeze.PUBLISHED_SPLITS_SHA256[:16], 'db5cc8ba1e982f55')
        for text in (freeze.SCORING, freeze.REVIEW, freeze.CONTROLS, freeze.SELECTION,
                     freeze.INDEPENDENT_REQUIREMENTS):
            self.assertTrue(all(ord(c) < 128 for c in json.dumps(text, ensure_ascii=False)))

    def test_the_experience_record_holds_the_seventeen_fields_and_the_scope(self):
        result = {'checks_failed': [], 'checks': [{'name': 'a', 'ok': True, 'detail': 'passed'}], 'seconds': 12.34,
                  'training_dataset_sha256': 'd' * 64,
                  'development': {'panels': {'panel_sha256': PANEL_SHA}},
                  'historical_baselines': {'arms': {'S0': {'batch': 'b-s0'}, 'T0': {'batch': 'b-t0'}}},
                  'independent_set': {'candidate_pool': {'in_families_outside_the_panels': 156}}}
        record = freeze.experience_record(result, 'c' * 40)
        self.assertEqual(sorted(record), sorted(r8_common.EXPERIENCE_FIELDS))
        text = r8_common.experience(record)
        self.assertIn('R38_R8_PROTOCOL_FREEZE_NOT_A_QUALITY_RESULT', text)
        self.assertIn('12.3 s', text)
        failed = dict(result, checks_failed=['development_vs_training'])
        self.assertIn('checks not passed', r8_common.experience(freeze.experience_record(failed, 'c' * 40)))


if __name__ == '__main__':
    unittest.main()
