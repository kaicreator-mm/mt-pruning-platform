import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r6/b02', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01', 'tests/r38_r6/b01'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import analyze_distill
import analyze_run
import select_distillation
import test_select_stage as stage

ARMS = analyze_distill.ARMS
S_SHA = 'a' * 64


def build(out, arms, s_classes=None):
    """A distillation analysis directory. `arms` is {arm: {step: entry}} where an entry has the
    deltas against BASE (`base`), against S (`start`), the rule-2 flag (`rule2`) and the classes
    of the arm (`classes`); `vs` gives this arm's deltas against another arm at the same step
    as the candidate ({other arm: (my-zh, zh-my)})."""
    s_classes = s_classes or ['major'] * 16
    results = {'start_generation': 'gen-s', 'start_checkpoint': {'step': 128, 'sha256': S_SHA},
               'distillation_panel_sha256': 'c' * 64, 'arms': {}, 'generation': {}, 'arm_pairs': {}}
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
                name = analyze_distill.arm_pair(first, second, step)
                pair = stage.rows(deltas)
                stage.write(out, 'pairs/pairwise-%s.json' % name, {
                    'generation_batch': 'gen-%s-%d' % (second, step), 'checkpoint_step': step,
                    'reference_generation_batch': 'gen-%s-%d' % (first, step), 'reference_step': step,
                    'directions': stage.summary(pair), 'rows': pair})
                results['arm_pairs']['%s-vs-%s-%d' % (first, second, step)] = {
                    'file': 'pairwise-%s.json' % name, 'first': first, 'second': second, 'step': step}
    stage.write(out, 'actual-results.json', results)
    path = out.parent / 'start-review.json'
    stage.write(out.parent, 'start-review.json', stage.review('gen-s', 128, S_SHA, s_classes, True))
    return path


GOOD = {'base': (1.0, 1.0), 'start': (0.5, 1.5), 'rule2': True, 'classes': ['correct'] * 16}
ALL = {arm: {192: dict(GOOD), 256: dict(GOOD)} for arm in ARMS}


def change(arms, arm, step, **entry):
    """A copy of `arms` with one checkpoint entry changed; the baseline stays as it is."""
    return {a: dict(checkpoints) for a, checkpoints in arms.items()} | {
        arm: dict(arms[arm]) | {step: dict(arms[arm][step], **entry)}}


class SelectDistillationTests(unittest.TestCase):
    """The evaluation rule fixed for the R38-R6 distillation arms on 2026-12-15, as code."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / 'derived'

    def select(self, arms, s_classes=None):
        path = build(self.out, arms, s_classes)
        return select_distillation.select(self.out, analyze_run.load(path))

    def test_of_the_improving_arms_the_one_with_the_largest_mean_against_s_is_the_current_model(self):
        arms = change(ALL, 'teacher', 256, vs={'selected': (-0.5, -0.5)})
        arms = change(arms, 'reference', 256, start=(0.5, 0.5))
        arms = change(arms, 'selected', 256, start=(2.0, 2.0))
        arms = change(arms, 'mixed', 256, start=(-1.0, 3.0))
        result = self.select(arms)
        decision = result['decision']
        # Mixed loses a direction against S, however large its mean: it does not improve on S.
        self.assertEqual(decision['improving_arms'], ['teacher', 'reference', 'selected'])
        self.assertEqual(decision['mean_paired_delta_vs_start_of_the_improving_arms'],
                         {'teacher': 1.0, 'reference': 0.5, 'selected': 2.0})
        self.assertEqual((decision['r6_current']['arm'], decision['r6_current']['step'],
                          decision['r6_current']['training_batch'], decision['result_step']),
                         ('selected', 256, 'train-selected', 256))
        self.assertIn('3 arms improve on S', decision['reading'])
        self.assertEqual(decision['retained_components'], decision['improving_arms'])

    def test_the_hypotheses_are_read_from_the_arms_and_their_pairings(self):
        arms = change(ALL, 'teacher', 256, vs={'selected': (-0.5, -0.5)})
        hypotheses = self.select(arms)['hypotheses']
        self.assertEqual({name: h['supported'] for name, h in hypotheses.items()}, {
            'H-K1_output_distillation_from_k128_improves_on_s': True,
            'H-R2_the_reference_alone_at_the_b01_schedule_does_not_improve_on_s': False,
            'H-S3_the_teacher_chosen_by_the_digit_attribute_beats_the_single_teacher': True,
            'H-M4_mixing_both_teachers_beats_either': False})     # M4 does not stand against S3
        self.assertEqual(hypotheses['H-M4_mixing_both_teachers_beats_either']['facts'], {
            'mixed_improves_on_start': True, 'mixed_stands_against_teacher': False,
            'mixed_stands_against_selected': False})
        self.assertTrue(hypotheses['H-S3_the_teacher_chosen_by_the_digit_attribute_beats_the_single_teacher']
                        ['facts']['selected_stands_against_teacher'])

    def test_when_no_arm_improves_on_s_s_stays_the_current_model(self):
        arms = {arm: {192: dict(GOOD, start=(0.0, 0.0)), 256: dict(GOOD, start=(0.0, 0.0))}
                for arm in ARMS}
        result = self.select(arms)
        self.assertTrue(all(result['arms'][arm]['256']['positive_candidate'] for arm in ARMS))
        self.assertEqual(result['decision']['improving_arms'], [])
        self.assertEqual(result['decision']['r6_current'],
                         {'model': 'R6 current: S, the B01 result model', 'generation_batch': 'gen-s',
                          'step': 128, 'checkpoint_sha256': S_SHA})
        self.assertIn('no arm improves on S', result['decision']['reading'])
        self.assertTrue(result['hypotheses'][
            'H-R2_the_reference_alone_at_the_b01_schedule_does_not_improve_on_s']['supported'])

    def test_a_new_semantic_error_against_base_blocks_improvement_however_good_the_metric(self):
        result = self.select(change(ALL, 'teacher', 256, rule2=False, classes=['correct'] * 15 + ['major']))
        entry = result['arms']['teacher']['256']
        self.assertEqual((entry['rules']['rule_2_no_new_semantic_error'], entry['positive_candidate'],
                          entry['improves_on_start']), (False, False, False))

    def test_a_row_worse_than_s_blocks_improvement(self):
        result = self.select(change(ALL, 'mixed', 256, classes=['correct'] * 15 + ['minor']),
                             s_classes=['correct'] * 16)
        against = result['arms']['mixed']['256']['versus_start']
        self.assertEqual(against['rows_with_a_worse_class_than_start'], [stage.sha('row15')])
        self.assertEqual(result['decision']['improving_arms'], ['teacher', 'reference', 'selected'])

    def test_the_middle_checkpoint_is_reported_and_does_not_decide(self):
        result = self.select(ALL)
        middle, last = result['arms']['teacher']['192'], result['arms']['teacher']['256']
        self.assertEqual((middle['decides'], last['decides']), (False, True))
        self.assertEqual(middle['versus_start']['mean_paired_delta'], {'my-zh': 0.5, 'zh-my': 1.5})
        self.assertNotIn('improves_on_start', middle)
        self.assertEqual(last['classes'], {'correct': 16, 'minor': 0, 'major': 0})

    def test_an_arm_that_was_not_generated_stops_the_selection(self):
        arms = {arm: dict(ALL[arm]) for arm in ARMS[:3]}
        with self.assertRaisesRegex(ValueError, 'were not all generated'):
            self.select(arms)

    def test_a_review_of_another_generation_than_s_stops_the_selection(self):
        path = build(self.out, ALL)
        review = analyze_run.load(path)
        review['generation_batch'] = 'gen-somewhere-else'
        with self.assertRaisesRegex(ValueError, 'not bound to the generation'):
            select_distillation.select(self.out, review)


class PairingTests(unittest.TestCase):
    def test_a_pairing_read_the_other_way_round(self):
        pair = stage.rows((0.5, 1.5))
        forward = select_distillation.against(stage.summary(pair), pair)
        backward = select_distillation.against(stage.summary(pair), pair, -1)
        self.assertEqual((forward['mean_paired_delta'], forward['improved'], forward['worsened']),
                         ({'my-zh': 0.5, 'zh-my': 1.5}, 16, 0))
        self.assertEqual((backward['mean_paired_delta'], backward['improved'], backward['worsened']),
                         ({'my-zh': -0.5, 'zh-my': -1.5}, 0, 16))
        self.assertEqual((backward['not_negative_in_either_direction'], backward['decisive_improvements']),
                         (False, 0))

    def test_a_direction_without_a_complete_pair_stays_unknown_when_flipped(self):
        pair = stage.rows((2.0, 2.0), capped=tuple(range(8, 16)))
        backward = select_distillation.against(stage.summary(pair), pair, -1)
        self.assertEqual(backward['mean_paired_delta'], {'my-zh': -2.0, 'zh-my': None})

    def test_pairs_are_named_in_the_fixed_arm_order_with_the_second_arm_as_candidate(self):
        with self.assertRaises(ValueError):     # the caller names the arms in their order
            analyze_distill.arm_pair('mixed', 'teacher', 256)
        self.assertEqual(analyze_distill.arm_pair('teacher', 'reference', 320), 'teacher-s320-vs-reference-s320')

    def test_every_generated_checkpoint_is_found_by_arm_and_step(self):
        found = analyze_distill.generations_of({'generation': {
            'teacher-s256': {'generation_batch': 'g1'}, 'mixed-s192': {'generation_batch': 'g2'}}})
        self.assertEqual(found, {'teacher': {256: {'generation_batch': 'g1'}},
                                 'mixed': {192: {'generation_batch': 'g2'}}})
        with self.assertRaisesRegex(ValueError, 'not a distillation arm'):
            analyze_distill.generations_of({'generation': {'uniform-s256': {}}})


if __name__ == '__main__':
    unittest.main()
