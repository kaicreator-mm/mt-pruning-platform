import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r6/b01', 'scripts/r38_r5/b01'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import analyze_run
import select_stage
import stage_pairs

A0_SHA, PLAIN_SHA = 'a' * 64, 'b' * 64
DIRECTIONS = ('my-zh', 'zh-my')


def sha(tag):
    return '%064x' % sum(ord(c) for c in tag)


def rows(deltas, robust=True, capped=()):
    """Sixteen paired rows, eight per direction, with the given delta per direction."""
    out = []
    for index in range(16):
        direction = DIRECTIONS[index // 8]
        delta = float(deltas[index // 8])
        out.append({'index': index, 'direction': direction, 'token_record_sha256': sha('row%d' % index),
                    'delta': delta, 'complete_pair': index not in capped, 'same_output': delta == 0,
                    'first_difference': None if delta == 0 else {'robust': robust}})
    return out


def summary(pairs):
    out = {}
    for direction in DIRECTIONS:
        deltas = [r['delta'] for r in pairs if r['direction'] == direction and r['complete_pair']]
        mean = sum(deltas) / len(deltas) if deltas else None
        out[direction] = {'mean_paired_delta': mean, 'base_mean_chrfpp': 13.0,
                          'b01_mean_chrfpp': 13.0 + mean if mean is not None else None}
    return out


def review(generation, step, checkpoint, classes, rule2):
    return {'generation_batch': generation, 'checkpoint_step': step, 'checkpoint_sha256': checkpoint,
            'selection_rule_2_no_new_semantic_error': {'both': rule2, **{d: rule2 for d in DIRECTIONS}},
            'directions': {d: {'summary': {'new_errors_vs_base': {'major': 0 if rule2 else 1, 'minor': 0}},
                               'rows': [{'index': i, 'token_record_sha256': sha('row%d' % i), 'class_b01': classes[i],
                                         'class_base': 'correct'} for i in range(16) if i // 8 == n]}
                          for n, d in enumerate(DIRECTIONS)}}


def write(out, name, value):
    (out / name).parent.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(value), encoding='utf-8')


def build(out, arms, a0_classes=None, plain=True):
    """A stage analysis directory. `arms` is {arm: {step: entry}} where an entry has the
    deltas against BASE (`base`), against A0 (`a0`), the rule-2 flag (`rule2`), the classes
    of the arm (`classes`) and, for the curriculum arm, the deltas against the uniform arm at
    the same step (`vs_uniform`)."""
    a0_classes = a0_classes or ['major'] * 16
    results = {'stage_panel_sha256': 'c' * 64, 'r5_best_generation': 'gen-a0', 'arms': {}, 'generation': {}}
    rules = {'versus_base_rules': {}}
    for arm, checkpoints in arms.items():
        results['arms'][arm] = {'start_checkpoint_sha256': A0_SHA,
                                'checkpoints': [{'step': s, 'sha256': sha('%s%d' % (arm, s))} for s in checkpoints]}
        steps = ['{"step": %d}' % s for s in range(129, max(checkpoints) + 1)]
        (out / arm).mkdir(parents=True)
        (out / arm / 'training-steps.jsonl').write_text('\n'.join(steps) + '\n', encoding='utf-8')
        for step, entry in checkpoints.items():
            tag, generation = '%s-s%03d' % (arm, step), 'gen-%s' % arm
            base, a0 = rows(entry['base']), rows(entry['a0'])
            write(out, '%s/paired-generation-s%03d.json' % (arm, step),
                  {'checkpoint_sha256': sha('%s%d' % (arm, step)), 'directions': summary(base), 'rows': base})
            write(out, '%s/semantic-review-s%03d.json' % (arm, step),
                  review(generation, step, sha('%s%d' % (arm, step)), entry['classes'], entry['rule2']))
            write(out, '%s/versus-r5-best-%s.json' % (arm, tag), {'rows': a0})
            results['generation'][tag] = {'generation_batch': generation, 'versus_base': summary(base),
                                          'versus_r5_best': summary(a0)}
            rules['versus_base_rules'][tag] = dict(
                select_stage.analyze_rung3.paired_rules(summary(base), base),
                rule_2_no_new_semantic_error='see the bound semantic review')
            if plain:
                pairs = rows(entry.get('plain', (0.0, 0.0)))
                write(out, 'pairs/pairwise-%s.json' % stage_pairs.plain_name(arm, step, 256),
                      {'generation_batch': generation, 'checkpoint_step': step, 'directions': summary(pairs),
                       'rows': pairs})
    for step in sorted(set(arms['uniform']) & set(arms['curriculum'])):
        pairs = rows(arms['curriculum'][step]['vs_uniform'])
        write(out, 'pairs/pairwise-%s.json' % stage_pairs.curriculum_name(step),
              {'reference_step': step, 'checkpoint_step': step, 'generation_batch': 'gen-curriculum',
               'reference_generation_batch': 'gen-uniform', 'directions': summary(pairs), 'rows': pairs})
    write(out, 'actual-results.json', results)
    write(out, 'stage-pairs.json', {'plain_continuation_generation': 'gen-plain', 'plain_continuation_step': 256,
                                    'pairings': rules})
    a0 = review('gen-a0', 128, A0_SHA, a0_classes, True)
    a0_path = out.parent / 'a0-review.json'
    write(out.parent, 'a0-review.json', a0)
    plain_review = review('gen-plain', 256, PLAIN_SHA, ['major'] * 16, True)
    return a0_path, plain_review


GOOD = {'base': (1.0, 1.0), 'a0': (0.5, 1.5), 'rule2': True, 'classes': ['correct'] * 16}
BOTH = {'uniform': {192: dict(GOOD), 256: dict(GOOD)},
        'curriculum': {192: dict(GOOD, vs_uniform=(0.5, 0.5)), 256: dict(GOOD, vs_uniform=(0.5, 0.5))}}


def change(arms, arm, step, **entry):
    """A copy of `arms` with one checkpoint entry changed; the baseline stays as it is."""
    return {a: dict(checkpoints) for a, checkpoints in arms.items()} | {
        arm: dict(arms[arm]) | {step: dict(arms[arm][step], **entry)}}


class SelectStageTests(unittest.TestCase):
    """The evaluation rule fixed for the R38-R6 stage on 2026-12-16, as code."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / 'derived'

    def stage(self, arms, a0_classes=None):
        a0_path, plain = build(self.out, arms, a0_classes)
        return select_stage.select(self.out, analyze_run.load(a0_path), plain)

    def test_the_curriculum_is_adopted_when_it_improves_on_a0_and_stands_against_uniform(self):
        result = self.stage(BOTH)
        decision = result['decision']
        self.assertEqual((decision['improves_on_a0'], decision['curriculum_adopted_over_uniform'],
                          decision['reported'], decision['result_step']),
                         ({'uniform': True, 'curriculum': True}, True, 'curriculum', 256))
        # The middle checkpoint is evaluated the same way and does not decide.
        self.assertTrue(all(result['arms'][arm]['192']['improves_on_a0'] for arm in ('uniform', 'curriculum')))
        self.assertTrue(result['curriculum_vs_uniform']['256']['curriculum_better'])

    def test_a_curriculum_that_loses_a_direction_against_uniform_is_not_adopted(self):
        arms = change(BOTH, 'curriculum', 256, vs_uniform=(-0.5, 2.0))
        result = self.stage(arms)
        self.assertEqual((result['decision']['improves_on_a0'], result['decision']['curriculum_adopted_over_uniform'],
                          result['decision']['reported']),
                         ({'uniform': True, 'curriculum': True}, False, 'uniform'))

    def test_a_row_worse_than_the_uniform_arm_blocks_the_curriculum(self):
        classes = ['correct'] * 15 + ['minor']
        arms = change(BOTH, 'curriculum', 256, classes=classes)
        result = self.stage(arms)
        against = result['curriculum_vs_uniform']['256']
        self.assertEqual(against['rows_with_a_worse_class_than_uniform'], [sha('row15')])
        self.assertEqual((result['decision']['curriculum_adopted_over_uniform'], result['decision']['reported']),
                         (False, 'uniform'))

    def test_the_curriculum_is_adopted_when_only_it_improves_on_a0(self):
        arms = change(BOTH, 'uniform', 256, a0=(0.5, -1.5))
        result = self.stage(arms)
        self.assertEqual((result['decision']['improves_on_a0'], result['decision']['curriculum_adopted_over_uniform'],
                          result['decision']['reported']),
                         ({'uniform': False, 'curriculum': True}, True, 'curriculum'))

    def test_an_arm_that_improves_on_a0_without_a_decisive_win_over_uniform_is_reported_not_adopted(self):
        arms = change(BOTH, 'uniform', 256, a0=(0.5, -1.5))
        arms = change(arms, 'curriculum', 256, vs_uniform=(0.0, 0.0))
        result = self.stage(arms)
        # Against the uniform arm the curriculum is flat: no loss, but also no decisive improvement.
        self.assertEqual((result['decision']['curriculum_adopted_over_uniform'], result['decision']['reported']),
                         (False, 'curriculum'))
        self.assertIn('does not stand against the uniform arm', result['decision']['reading'])

    def test_a_positive_candidate_that_is_flat_against_a0_does_not_improve_on_it(self):
        flat = dict(GOOD, a0=(0.0, 0.0))
        arms = {'uniform': {256: flat}, 'curriculum': {256: dict(flat, vs_uniform=(0.0, 0.0))}}
        result = self.stage(arms)
        self.assertTrue(result['arms']['uniform']['256']['positive_candidate'])
        self.assertEqual(result['arms']['uniform']['256']['versus_a0']['positive_mean'], False)
        self.assertEqual((result['decision']['improves_on_a0'], result['decision']['reported']),
                         ({'uniform': False, 'curriculum': False}, None))
        self.assertIn('neither arm improves', result['decision']['reading'])

    def test_a_new_semantic_error_against_base_blocks_improvement_however_good_the_metric(self):
        arms = change(BOTH, 'uniform', 256, rule2=False, classes=['correct'] * 15 + ['major'])
        result = self.stage(arms)
        self.assertEqual(result['arms']['uniform']['256']['rules']['rule_2_no_new_semantic_error'], False)
        self.assertEqual(result['arms']['uniform']['256']['positive_candidate'], False)
        self.assertEqual(result['arms']['uniform']['256']['improves_on_a0'], False)

    def test_a_row_worse_than_a0_blocks_improvement(self):
        arms = change(BOTH, 'curriculum', 256, classes=['correct'] * 15 + ['minor'])
        result = self.stage(arms, a0_classes=['correct'] * 16)
        against = result['arms']['curriculum']['256']['versus_a0']
        self.assertEqual(against['rows_with_a_worse_class_than_a0'], [sha('row15')])
        self.assertEqual((result['arms']['curriculum']['256']['improves_on_a0'],
                          result['decision']['curriculum_adopted_over_uniform'], result['decision']['reported']),
                         (False, False, 'uniform'))

    def test_the_plain_continuation_is_reported_with_the_arms_and_decides_nothing(self):
        arms = change(BOTH, 'curriculum', 256, plain=(-3.0, -3.0))
        result = self.stage(arms)
        plain = result['plain_continuation_reference']
        self.assertEqual(plain['arms']['curriculum-s256']['mean_paired_delta'], {'my-zh': -3.0, 'zh-my': -3.0})
        self.assertEqual(result['decision']['reported'], 'curriculum')

    def test_reviews_that_do_not_belong_to_the_checkpoint_stop_the_selection(self):
        a0_path, plain = build(self.out, BOTH)
        path = self.out / 'curriculum' / 'semantic-review-s256.json'
        saved = json.loads(path.read_text(encoding='utf-8'))
        saved['generation_batch'] = 'gen-somewhere-else'
        path.write_text(json.dumps(saved), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'does not belong to this checkpoint'):
            select_stage.select(self.out, analyze_run.load(a0_path), plain)

    def test_an_arm_that_starts_from_another_checkpoint_than_a0_stops_the_selection(self):
        a0_path, plain = build(self.out, BOTH)
        a0 = analyze_run.load(a0_path)
        a0['checkpoint_sha256'] = 'd' * 64
        with self.assertRaisesRegex(ValueError, 'does not start from the checkpoint A0 was reviewed at'):
            select_stage.select(self.out, a0, plain)

    def test_an_arm_whose_last_checkpoint_was_not_generated_stops_the_selection(self):
        arms = {'uniform': {192: dict(BOTH['uniform'][192])}, 'curriculum': {192: dict(BOTH['curriculum'][192])}}
        with self.assertRaisesRegex(ValueError, 'last checkpoint was not generated'):
            self.stage(arms)


class VersusTests(unittest.TestCase):

    def test_a_capped_generation_counts_in_no_mean_and_no_decisive_pair(self):
        pairs = rows((2.0, -1.0), capped=(0, 9))
        result = select_stage.versus(summary(pairs), pairs)
        self.assertEqual(result['mean_paired_delta'], {'my-zh': 2.0, 'zh-my': -1.0})
        self.assertEqual((result['not_negative_in_either_direction'], result['positive_mean']), (False, True))
        self.assertEqual((result['decisive_improvements'], result['decisive_losses']), (7, 7))

    def test_tie_level_differences_are_not_decisive(self):
        pairs = rows((2.0, 2.0), robust=False)
        result = select_stage.versus(summary(pairs), pairs)
        self.assertEqual((result['not_negative_in_either_direction'], result['decisive_improvements']), (True, 0))

    def test_a_direction_without_a_complete_pair_is_unknown(self):
        pairs = rows((2.0, 2.0), capped=tuple(range(8, 16)))
        result = select_stage.versus(summary(pairs), pairs)
        self.assertEqual(result['mean_paired_delta']['zh-my'], None)
        self.assertEqual((result['not_negative_in_either_direction'], result['positive_mean']), (False, False))


class GenerationTagTests(unittest.TestCase):

    def test_every_generated_checkpoint_is_found_by_arm_and_step(self):
        found = stage_pairs.generations_of({'generation': {
            'uniform-s256': {'generation_batch': 'g1'}, 'curriculum-s192': {'generation_batch': 'g2'}}})
        self.assertEqual(found, {'uniform': {256: 'g1'}, 'curriculum': {192: 'g2'}})

    def test_an_arm_without_a_generation_or_a_foreign_tag_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'not a stage arm'):
            stage_pairs.generations_of({'generation': {
                'uniform-s256': {'generation_batch': 'g1'}, 'repeat-s256': {'generation_batch': 'g2'}}})
        with self.assertRaisesRegex(ValueError, 'no generated checkpoint'):
            stage_pairs.generations_of({'generation': {'uniform-s256': {'generation_batch': 'g1'}}})


if __name__ == '__main__':
    unittest.main()
