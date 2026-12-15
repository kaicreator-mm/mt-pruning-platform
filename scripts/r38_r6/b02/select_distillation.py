"""Apply the evaluation rule fixed for the R38-R6 distillation arms (B02) in the R6 README
on 2026-12-15, before any B02 batch ran.

Usage: select_distillation.py OUT_DIR START_REVIEW

OUT_DIR comes from analyze_distill.py: for every generated checkpoint of each arm the paired
generation against BASE and the candidate-against-candidate comparison with the generation of
the B01 result model S, and, for the last checkpoint, a bound semantic review
(<arm>/semantic-review-sNNN.json). START_REVIEW is the bound review of the generation of S
against BASE.

The rule, for the last checkpoint of every arm (S + 128):
- improves on S: a positive candidate against BASE (the three rules of the R5 selection; rule
  2 is read from the bound review) that, against the generation of S, has paired chrF++ not
  negative in either direction with a positive mean, no row with a worse semantic class than
  S's, and an improved pair on a decisive decision;
- every arm is reported on its own. When more than one arm improves on S, the R6 current model
  is the one with the largest mean of its two paired deltas against S; when none does, S stays
  the R6 current model.
"Decisive" is the R5 definition: a complete pair, a positive delta, and a first decision with
margins above the tie epsilon on both arms. The middle checkpoint is reported with its paired
numbers; the decision reads the last one. Writes OUT_DIR/selection.json; nothing is replayed
or overwritten.
"""
import json
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / 'b01', HERE.parents[1] / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_distill
import analyze_rung3
import analyze_run
import select_stage
import distill_worker

DIRECTIONS = analyze_run.DIRECTIONS
ARMS = analyze_distill.ARMS
PAIRS = analyze_distill.PAIRS
RULE_1, RULE_3 = analyze_rung3.RULE_1, analyze_rung3.RULE_3
RULE_2 = 'rule_2_no_new_semantic_error'
RANK = select_stage.RANK
UPDATES = distill_worker.UPDATES
classes, worse_rows, review_of = select_stage.classes, select_stage.worse_rows, select_stage.review_of


def against(directions, rows, sign=1):
    """An arm checkpoint against the generation of another checkpoint, read from a pairing
    that may run the other way round (`sign` -1 flips it)."""
    flipped = {d: dict(directions[d], mean_paired_delta=(None if directions[d]['mean_paired_delta'] is None
                                                         else sign * directions[d]['mean_paired_delta']))
               for d in DIRECTIONS}
    return select_stage.versus(flipped, [dict(r, delta=sign * r['delta']) for r in rows])


def improves(positive, versus_start, worse):
    """The arm improves on S: the definition of the rule, in its four parts."""
    return bool(positive and versus_start['not_negative_in_either_direction'] and versus_start['positive_mean']
                and not worse and versus_start['decisive_improvements'] >= 1)


def stands(victor, worse):
    """An arm stands against another: not negative in either direction with a positive mean,
    no row with a worse semantic class, and an improved pair on a decisive decision."""
    return bool(victor['not_negative_in_either_direction'] and victor['positive_mean']
                and not worse and victor['decisive_improvements'] >= 1)


def select(out, start_review):
    results = analyze_run.load(out / 'actual-results.json')
    found = analyze_distill.generations_of(results)
    if sorted(found) != sorted(ARMS):
        raise ValueError('the four arms were not all generated: %s' % sorted(found))
    start, theirs = start_review['checkpoint_step'], classes(start_review)
    if (start_review['generation_batch'] != results['start_generation']
            or start_review['checkpoint_sha256'] != results['start_checkpoint']['sha256']):
        raise ValueError('the review of S is not bound to the generation the arms are paired with')
    checkpoints, bound, last_of = {}, {}, {}
    for arm in ARMS:
        if results['arms'][arm]['start_checkpoint_sha256'] != start_review['checkpoint_sha256']:
            raise ValueError('%s does not start from the checkpoint S was reviewed at' % arm)
        steps = sorted(found[arm])
        with (out / arm / 'training-steps.jsonl').open(encoding='utf-8') as handle:
            trained_to = json.loads(handle.read().splitlines()[-1])['step']
        if steps[-1] != trained_to or trained_to != start + UPDATES:
            raise ValueError('%s: its last checkpoint was not generated, or the arm is not %d updates'
                             % (arm, UPDATES))
        last_of[arm] = trained_to
        checkpoints[arm] = {}
        for step in steps:
            tag = '%s-s%03d' % (arm, step)
            generation = results['generation'][tag]
            paired = analyze_run.load(out / arm / ('paired-generation-s%03d.json' % step))
            rows = analyze_run.load(out / arm / ('versus-start-%s.json' % tag))['rows']
            entry = {
                'generation_batch': generation['generation_batch'],
                'checkpoint_sha256': paired['checkpoint_sha256'],
                'decides': step == trained_to,
                'versus_base': generation['versus_base'],
                'base_mean_chrfpp': {d: generation['versus_base'][d]['base_mean_chrfpp'] for d in DIRECTIONS},
                'arm_mean_chrfpp': {d: generation['versus_base'][d]['b01_mean_chrfpp'] for d in DIRECTIONS},
                'versus_start': against(generation['versus_start'], rows)}
            if step == trained_to:
                review, paired_review = review_of(out, arm, step, generation, results['arms'][arm]['checkpoints'])
                bound[arm] = review
                rules = dict(analyze_rung3.paired_rules(paired_review['directions'], paired_review['rows']))
                rules[RULE_2] = bool(review['selection_rule_2_no_new_semantic_error']['both'])
                positive = bool(rules[RULE_1] and rules[RULE_2] and rules[RULE_3])
                entry['versus_start']['rows_with_a_worse_class_than_start'] = worse_rows(classes(review), theirs)
                entry.update(
                    rules=rules, positive_candidate=positive,
                    classes={c: sum(x == c for x in classes(review).values()) for c in RANK},
                    new_errors_vs_base={d: review['directions'][d]['summary']['new_errors_vs_base']
                                        for d in DIRECTIONS},
                    improves_on_start=improves(
                        positive, entry['versus_start'], entry['versus_start']['rows_with_a_worse_class_than_start']))
            checkpoints[arm]['%d' % step] = entry
    # The arms against one another, both ways round, at every update count both were generated at.
    pairs = {}
    for key, record in sorted(results['arm_pairs'].items()):
        first, second, step = record['first'], record['second'], record['step']
        pair = analyze_run.load(out / PAIRS / record['file'])
        if (pair['generation_batch'] != results['generation']['%s-s%03d' % (second, step)]['generation_batch']
                or pair['reference_generation_batch']
                != results['generation']['%s-s%03d' % (first, step)]['generation_batch']):
            raise ValueError('the pairing %s is not the generation of the two arms' % key)
        pairs[key] = {}
        for victor, other, sign in ((second, first, 1), (first, second, -1)):
            summary = against(pair['directions'], pair['rows'], sign)
            if step == last_of[victor] == last_of[other]:
                summary['rows_with_a_worse_class'] = worse_rows(classes(bound[victor]), classes(bound[other]))
                summary['stands_against'] = stands(summary, summary['rows_with_a_worse_class'])
            pairs[key]['%s against %s' % (victor, other)] = summary

    def last_pair(victor, other):
        first, second = sorted((victor, other), key=ARMS.index)
        key = '%s-vs-%s-%d' % (first, second, last_of[victor])
        if key not in pairs:
            raise ValueError('%s and %s were not paired at their last checkpoint' % (first, second))
        return pairs[key]['%s against %s' % (victor, other)]

    improving = [arm for arm in ARMS if checkpoints[arm]['%d' % last_of[arm]]['improves_on_start']]
    means = {arm: sum(checkpoints[arm]['%d' % last_of[arm]]['versus_start']['mean_paired_delta'][d]
                      for d in DIRECTIONS) / len(DIRECTIONS) for arm in improving}
    def hypothesis(supported, **facts):
        return {'supported': bool(supported), 'facts': facts}

    hypotheses = {
        'H-K1_output_distillation_from_k128_improves_on_s': hypothesis(
            'teacher' in improving, teacher_improves_on_start='teacher' in improving),
        'H-R2_the_reference_alone_at_the_b01_schedule_does_not_improve_on_s': hypothesis(
            'reference' not in improving, reference_improves_on_start='reference' in improving),
        'H-S3_the_teacher_chosen_by_the_digit_attribute_beats_the_single_teacher': hypothesis(
            'selected' in improving and last_pair('selected', 'teacher')['stands_against'],
            selected_improves_on_start='selected' in improving,
            teacher_improves_on_start='teacher' in improving,
            selected_stands_against_teacher=last_pair('selected', 'teacher')['stands_against']),
        'H-M4_mixing_both_teachers_beats_either': hypothesis(
            'mixed' in improving and last_pair('mixed', 'teacher')['stands_against']
            and last_pair('mixed', 'selected')['stands_against'],
            mixed_improves_on_start='mixed' in improving,
            mixed_stands_against_teacher=last_pair('mixed', 'teacher')['stands_against'],
            mixed_stands_against_selected=last_pair('mixed', 'selected')['stands_against'])}
    step = last_of[ARMS[0]]
    if improving:
        # The largest mean of the two paired deltas against S; an exact tie goes to the earlier arm.
        best = max(improving, key=lambda arm: (means[arm], -ARMS.index(arm)))
        current = {
            'model': 'R6 current: the %s arm of B02' % best, 'arm': best, 'step': last_of[best],
            'generation_batch': results['generation']['%s-s%03d' % (best, last_of[best])]['generation_batch'],
            'checkpoint_sha256': checkpoints[best]['%d' % last_of[best]]['checkpoint_sha256'],
            'training_batch': results['arms'][best]['batch'], 'mean_paired_delta_vs_start': means[best]}
        reading = ('one arm improves on S and is the R6 current model' if len(improving) == 1 else
                   '%d arms improve on S; the one with the largest mean of its two paired deltas against S '
                   'is the R6 current model' % len(improving))
    else:
        current = {'model': 'R6 current: S, the B01 result model', 'generation_batch': results['start_generation'],
                   'step': start, 'checkpoint_sha256': start_review['checkpoint_sha256']}
        reading = 'no arm improves on S; S stays the R6 current model'
    return {
        'rule': 'docs/research/r38-r6/README.md, B02 evaluation rule fixed on 2026-12-15 (select_distillation.py)',
        'start_step': start, 'start_generation': results['start_generation'],
        'distillation_panel_sha256': results['distillation_panel_sha256'],
        'arms': checkpoints, 'arm_pairs': pairs, 'hypotheses': hypotheses,
        'decision': {
            'result_step': step, 'mean_paired_delta_vs_start_of_the_improving_arms': means,
            'improves_on_start': {arm: checkpoints[arm]['%d' % last_of[arm]]['improves_on_start'] for arm in ARMS},
            'improving_arms': improving, 'retained_components': improving, 'r6_current': current,
            'reading': reading},
        'reviewer': start_review.get('reviewer'), 'promotion_eligible': False}


def main():
    arguments = sys.argv[1:]
    if len(arguments) != 2:
        raise SystemExit(__doc__)
    out = Path(ROOT / arguments[0])
    result = select(out, analyze_run.load(arguments[1]))
    analyze_run.dump(out, 'selection.json', result)
    print(json.dumps({'decision': result['decision'], 'hypotheses': result['hypotheses'],
                      'arms': {arm: {s: {'positive_candidate': c['positive_candidate'],
                                         'improves_on_start': c['improves_on_start'],
                                         'vs_start': c['versus_start']['mean_paired_delta']}
                                     for s, c in checkpoints.items() if c['decides']}
                               for arm, checkpoints in result['arms'].items()}}, sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
