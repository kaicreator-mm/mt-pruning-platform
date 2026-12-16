import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r6/b03', 'scripts/r38_r6/b02', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01',
           'tests/r38_r6/b01'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import analyze_pref
import analyze_run
import select_pref
import test_select_stage as stage

ARMS = analyze_pref.ARMS
S_SHA = 'a' * 64


def build(out, arms, s_classes=None):
    """A preference analysis directory. `arms` is {arm: {step: entry}} where an entry has the
    deltas against BASE (`base`), against S (`start`), the rule-2 flag (`rule2`) and the classes
    of the arm (`classes`); `vs` gives this arm's deltas against another arm at the same step
    as the candidate ({other arm: (my-zh, zh-my)})."""
    s_classes = s_classes or ['major'] * 16
    results = {'start_generation': 'gen-s', 'start_checkpoint': {'step': 128, 'sha256': S_SHA},
               'preference_panel_sha256': 'c' * 64, 'reference': None, 'training_gaps': {},
               'arms': {}, 'generation': {}, 'arm_pairs': {}}
    for arm, checkpoints in arms.items():
        results['arms'][arm] = {'start_checkpoint_sha256': S_SHA, 'batch': 'train-' + arm,
                                'checkpoints': [{'step': s, 'sha256': stage.sha('%s%d' % (arm, s))}
                                                for s in checkpoints]}
        (out / arm).mkdir(parents=True)
        (out / arm / 'training-steps.jsonl').write_text(
            ''.join('{"step": %d}\n' % s for s in range(129, max(checkpoints) + 1)), encoding='utf-8')
        for step, entry in checkpoints.items():
            tag, generation = '%s-s%03d' % (arm, step), 'gen-%s-%d' % (arm, step)
            base, start = stage.rows(entry['base']), stage.rows(entry['start'])
            stage.write(out, '%s/paired-generation-s%03d.json' % (arm, step),
                        {'checkpoint_sha256': stage.sha('%s%d' % (arm, step)),
                         'directions': stage.summary(base), 'rows': base})
            stage.write(out, '%s/versus-start-%s.json' % (arm, tag), {'rows': start})
            results['generation'][tag] = {'generation_batch': generation, 'versus_base': stage.summary(base),
                                          'versus_start': stage.summary(start)}
            if step == max(checkpoints):      # the last checkpoint carries the bound review
                stage.write(out, '%s/semantic-review-s%03d.json' % (arm, step),
                            stage.review(generation, step, stage.sha('%s%d' % (arm, step)),
                                         entry['classes'], entry['rule2']))
    for index, first in enumerate(ARMS):
        for second in ARMS[index + 1:]:
            for step in sorted(set(arms.get(first, {})) & set(arms.get(second, {}))):
                deltas = arms[second][step].get('vs', {}).get(first)
                if deltas is None:      # given the other way round, or flat when neither says
                    given = arms[first][step].get('vs', {}).get(second)
                    deltas = (0.0, 0.0) if given is None else tuple(-x for x in given)
                name = analyze_pref.arm_pair(first, second, step)
                pair = stage.rows(deltas)
                stage.write(out, 'pairs/pairwise-%s.json' % name, {
                    'generation_batch': 'gen-%s-%d' % (second, step), 'checkpoint_step': step,
                    'reference_generation_batch': 'gen-%s-%d' % (first, step), 'reference_step': step,
                    'directions': stage.summary(pair), 'rows': pair})
                results['arm_pairs']['%s-vs-%s-%d' % (first, second, step)] = {
                    'file': 'pairwise-%s.json' % name, 'first': first, 'second': second, 'step': step}
    stage.write(out, 'actual-results.json', results)
    stage.write(out.parent, 'start-review.json', stage.review('gen-s', 128, S_SHA, s_classes, True))
    return out.parent / 'start-review.json'


GOOD = {'base': (1.0, 1.0), 'start': (0.5, 1.5), 'rule2': True, 'classes': ['correct'] * 16}
ALL = {arm: {192: dict(GOOD), 256: dict(GOOD)} for arm in ARMS}


def change(arms, arm, step, **entry):
    """A copy of `arms` with one checkpoint entry changed; the baseline stays as it is."""
    return {a: dict(checkpoints) for a, checkpoints in arms.items()} | {
        arm: dict(arms[arm]) | {step: dict(arms[arm][step], **entry)}}


class SelectPreferenceTests(unittest.TestCase):
    """The evaluation rule fixed for the R38-R6 preference arms on 2026-12-16, as code."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / 'derived'

    def select(self, arms, s_classes=None):
        path = build(self.out, arms, s_classes)
        return select_pref.select(self.out, analyze_run.load(path))

    def test_of_the_improving_arms_the_one_with_the_largest_mean_against_s_is_the_current_model(self):
        arms = change(ALL, 'margin', 256, start=(0.5, 1.5), vs={'ce': (0.4, 0.4)})
        arms = change(arms, 'dpo', 256, start=(2.0, 2.0), vs={'ce': (-0.5, -0.5)})
        result = self.select(arms)
        decision = result['decision']
        self.assertEqual(decision['improving_arms'], list(ARMS))
        self.assertEqual(decision['mean_paired_delta_vs_start_of_the_improving_arms'],
                         {'ce': 1.0, 'margin': 1.0, 'dpo': 2.0})
        self.assertEqual((decision['r6_current']['arm'], decision['r6_current']['step'],
                          decision['r6_current']['training_batch'], decision['result_step']),
                         ('dpo', 256, 'train-dpo', 256))
        # The margin arm improves and stands against plain cross-entropy: it is a component;
        # the preference arm is not read.
        self.assertEqual(decision['b03_component'], {
            'contrastive_margin': True, 'kept_over_plain_cross_entropy': True, 'dpo': None,
            'reading': 'the margin arm improves on S: the contrastive margin is a component and stands '
                       'against plain cross-entropy; the preference arm is not read'})
        self.assertTrue(decision['margin_stands_against_ce'])
        self.assertFalse(decision['dpo_stands_against_ce'])
        self.assertFalse(decision['preference_arm_read'])
        self.assertEqual({name: h['supported'] for name, h in result['hypotheses'].items()}, {
            'H-CE_plain_cross_entropy_on_the_pairs_improves_on_s': True,
            'H-M_contrastive_margin_improves_on_s': True,
            'H-M_margin_stands_against_plain_cross_entropy': True,
            'H-D_dpo_improves_on_s': True,
            'H-D_dpo_stands_against_plain_cross_entropy': False})

    def test_the_preference_arm_is_read_only_when_the_margin_arm_does_not_improve(self):
        arms = change(ALL, 'margin', 256, start=(-0.5, 1.5), vs={'ce': (-0.2, -0.2)})
        arms = change(arms, 'dpo', 256, vs={'ce': (0.3, 0.3)})
        result = self.select(arms)
        decision = result['decision']
        self.assertEqual(decision['improving_arms'], ['ce', 'dpo'])
        self.assertEqual(decision['preference_arm_read'], True)
        self.assertEqual(decision['b03_component']['contrastive_margin'], False)
        self.assertEqual(decision['b03_component']['dpo'], True)
        self.assertIn('the preference arm improves on S and stands against plain cross-entropy',
                      decision['b03_component']['reading'])
        self.assertEqual(decision['r6_current']['arm'], 'ce')      # equal means against S (1.0): the earlier arm
        # The same with the preference arm below plain cross-entropy: no component.
        arms = change(arms, 'dpo', 256, vs={'ce': (-0.3, 0.3)})
        self.out = self.out.with_name('derived-again')
        component = self.select(arms)['decision']['b03_component']
        self.assertEqual((component['dpo'], decision['preference_arm_read']), (False, True))
        self.assertIn('no default component', component['reading'])

    def test_when_no_arm_improves_on_s_s_stays_the_current_model(self):
        arms = {arm: {192: dict(GOOD, start=(0.0, 0.0)), 256: dict(GOOD, start=(0.0, 0.0))}
                for arm in ARMS}
        result = self.select(arms)
        self.assertTrue(all(result['arms'][arm]['256']['positive_candidate'] for arm in ARMS))
        self.assertEqual(result['decision']['improving_arms'], [])
        self.assertEqual(result['decision']['r6_current'],
                         {'model': 'R6 current: S, unchanged by B03', 'generation_batch': 'gen-s',
                          'step': 128, 'checkpoint_sha256': S_SHA})
        self.assertIn('no arm improves on S', result['decision']['reading'])
        self.assertEqual(result['decision']['b03_component']['dpo'], False)

    def test_a_margin_arm_that_improves_without_standing_against_plain_cross_entropy(self):
        arms = change(ALL, 'margin', 256, vs={'ce': (-0.5, -0.5)})
        component = self.select(arms)['decision']['b03_component']
        self.assertEqual((component['contrastive_margin'], component['kept_over_plain_cross_entropy']),
                         (True, False))
        self.assertIn('does not stand against plain cross-entropy', component['reading'])

    def test_a_new_semantic_error_against_base_blocks_improvement_however_good_the_metric(self):
        result = self.select(change(ALL, 'dpo', 256, rule2=False, classes=['correct'] * 15 + ['major']))
        entry = result['arms']['dpo']['256']
        self.assertEqual((entry['rules']['rule_2_no_new_semantic_error'], entry['positive_candidate'],
                          entry['improves_on_start']), (False, False, False))

    def test_a_row_worse_than_s_blocks_improvement(self):
        result = self.select(change(ALL, 'margin', 256, classes=['correct'] * 15 + ['minor']),
                             s_classes=['correct'] * 16)
        against = result['arms']['margin']['256']['versus_start']
        self.assertEqual(against['rows_with_a_worse_class_than_start'], [stage.sha('row15')])
        self.assertEqual(result['decision']['improving_arms'], ['ce', 'dpo'])

    def test_the_middle_checkpoint_is_reported_and_does_not_decide(self):
        result = self.select(ALL)
        middle, last = result['arms']['ce']['192'], result['arms']['ce']['256']
        self.assertEqual((middle['decides'], last['decides']), (False, True))
        self.assertEqual(middle['versus_start']['mean_paired_delta'], {'my-zh': 0.5, 'zh-my': 1.5})
        self.assertNotIn('improves_on_start', middle)
        self.assertEqual(last['classes'], {'correct': 16, 'minor': 0, 'major': 0})

    def test_the_selection_stops_on_an_incomplete_analysis(self):
        with self.assertRaisesRegex(ValueError, 'were not all generated'):
            self.select({arm: dict(ALL[arm]) for arm in ARMS[:2]})
        self.out = self.out.with_name('derived-again')
        path = build(self.out, ALL)
        review = analyze_run.load(path)
        review['generation_batch'] = 'gen-somewhere-else'
        with self.assertRaisesRegex(ValueError, 'not bound to the generation'):
            select_pref.select(self.out, review)


class PairingTests(unittest.TestCase):
    def test_pairs_are_named_in_the_fixed_arm_order_with_the_second_arm_as_candidate(self):
        self.assertEqual(ARMS, ('ce', 'margin', 'dpo'))
        with self.assertRaises(ValueError):
            analyze_pref.arm_pair('dpo', 'ce', 256)
        self.assertEqual(analyze_pref.arm_pair('ce', 'margin', 320), 'ce-s320-vs-margin-s320')

    def test_every_generated_checkpoint_is_found_by_arm_and_step(self):
        found = analyze_pref.generations_of({'generation': {
            'margin-s256': {'generation_batch': 'g1'}, 'ce-s192': {'generation_batch': 'g2'}}})
        self.assertEqual(found, {'margin': {256: {'generation_batch': 'g1'}},
                                 'ce': {192: {'generation_batch': 'g2'}}})
        with self.assertRaisesRegex(ValueError, 'not a preference arm'):
            analyze_pref.generations_of({'generation': {'teacher-s256': {}}})


if __name__ == '__main__':
    unittest.main()
