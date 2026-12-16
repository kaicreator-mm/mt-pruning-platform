"""Apply the evaluation rule fixed for the R38-R6 preference arms (B03) in the R6 README on
2026-12-16, before any B03 batch ran.

Usage: select_pref.py OUT_DIR START_REVIEW

OUT_DIR comes from analyze_pref.py: for the generated checkpoint of each arm the paired
generation against BASE and the candidate-against-candidate comparison with the generation of
the R6 current model S, and, for the last checkpoint, a bound semantic review
(<arm>/semantic-review-sNNN.json). START_REVIEW is the bound review of the generation of S
against BASE.

The rule, for the last checkpoint of every arm (S + 128):
- improves on S: a positive candidate against BASE (the three rules of the R5 selection; rule
  2 is read from the bound review) that, against the generation of S, has paired chrF++ not
  negative in either direction with a positive mean, no row with a worse semantic class than
  S's, and an improved pair on a decisive decision;
- a contrastive arm stands against the cross-entropy arm when, at an equal update count, it is
  not negative in either direction with a positive mean, has no row of a worse semantic class
  and an improved pair on a decisive decision;
- when more than one arm improves on S, the R6 current model is the one with the largest mean
  of its two paired deltas against S; when none does, S stays;
- the reading follows the task: a margin arm that improves on S makes the contrastive margin a
  component (kept over plain cross-entropy only when it stands against it); when the margin
  arm does not improve, the preference arm is read, and is a component when it improves on S
  and stands against the cross-entropy arm.
"Decisive" is the R5 definition: a complete pair, a positive delta, and a first decision with
margins above the tie epsilon on both arms. Writes OUT_DIR/selection.json; nothing is replayed
or overwritten.
"""
import json
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / 'b01', HERE.parent / 'b02', HERE.parents[1] / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_pref
import analyze_rung3
import analyze_run
import pref_worker
import select_distillation
import select_stage

DIRECTIONS = analyze_run.DIRECTIONS
ARMS = analyze_pref.ARMS
PAIRS = analyze_pref.PAIRS
RULE_1, RULE_3 = analyze_rung3.RULE_1, analyze_rung3.RULE_3
RULE_2 = 'rule_2_no_new_semantic_error'
RANK = select_stage.RANK
UPDATES = pref_worker.UPDATES
CE, MARGIN, DPO = ARMS
against, improves, stands = (select_distillation.against, select_distillation.improves,
                             select_distillation.stands)
classes, worse_rows, review_of = select_stage.classes, select_stage.worse_rows, select_stage.review_of


def select(out, start_review):
    results = analyze_run.load(out / 'actual-results.json')
    found = analyze_pref.generations_of(results)
    if sorted(found) != sorted(ARMS):
        raise ValueError('the three arms were not all generated: %s' % sorted(found))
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
            raise ValueError('%s and %s were not paired at their last checkpoint' % (victor, other))
        return pairs[key]['%s against %s' % (victor, other)]

    improving = {arm: checkpoints[arm]['%d' % last_of[arm]]['improves_on_start'] for arm in ARMS}
    improving_arms = [arm for arm in ARMS if improving[arm]]
    means = {arm: sum(checkpoints[arm]['%d' % last_of[arm]]['versus_start']['mean_paired_delta'][d]
                      for d in DIRECTIONS) / len(DIRECTIONS) for arm in improving_arms}
    margin_stands = improving[MARGIN] and last_pair(MARGIN, CE)['stands_against']
    dpo_stands = improving[DPO] and last_pair(DPO, CE)['stands_against']

    def hypothesis(supported, **facts):
        return {'supported': bool(supported), 'facts': facts}

    hypotheses = {
        'H-CE_plain_cross_entropy_on_the_pairs_improves_on_s': hypothesis(improving[CE]),
        'H-M_contrastive_margin_improves_on_s': hypothesis(improving[MARGIN]),
        'H-M_margin_stands_against_plain_cross_entropy': hypothesis(margin_stands),
        'H-D_dpo_improves_on_s': hypothesis(improving[DPO]),
        'H-D_dpo_stands_against_plain_cross_entropy': hypothesis(dpo_stands)}
    # The reading of the task: the preference arm is read only when the margin arm does not improve.
    preference_read = not improving[MARGIN]
    if improving[MARGIN]:
        component = {'contrastive_margin': True,
                     'kept_over_plain_cross_entropy': margin_stands or not improving[CE],
                     'dpo': None, 'reading': 'the margin arm improves on S: the contrastive margin is a component'
                     + (' and stands against plain cross-entropy' if margin_stands else
                        '; it does not stand against plain cross-entropy' if improving[CE] else
                        ' (plain cross-entropy does not improve on S)') + '; the preference arm is not read'}
    elif preference_read:
        component = {'contrastive_margin': False,
                     'kept_over_plain_cross_entropy': False,
                     'dpo': bool(dpo_stands),
                     'reading': ('the margin arm does not improve on S: semantic margin training is at its '
                                 'ceiling; the preference arm improves on S and stands against plain '
                                 'cross-entropy: preference optimization is a component' if dpo_stands else
                                 'the margin arm does not improve on S: semantic margin training is at its '
                                 'ceiling; the preference arm does not improve on S and stand against plain '
                                 'cross-entropy: preference optimization is no default component')}
    step = last_of[ARMS[0]]
    if improving_arms:
        # The largest mean of the two paired deltas against S; an exact tie goes to the earlier arm.
        best = max(improving_arms, key=lambda arm: (means[arm], -ARMS.index(arm)))
        current = {
            'model': 'R6 current: the %s arm of B03' % best, 'arm': best, 'step': last_of[best],
            'generation_batch': results['generation']['%s-s%03d' % (best, last_of[best])]['generation_batch'],
            'checkpoint_sha256': checkpoints[best]['%d' % last_of[best]]['checkpoint_sha256'],
            'training_batch': results['arms'][best]['batch'], 'mean_paired_delta_vs_start': means[best]}
        reading = ('one arm improves on S and is the R6 current model' if len(improving_arms) == 1 else
                   '%d arms improve on S; the one with the largest mean of its two paired deltas against S '
                   'is the R6 current model' % len(improving_arms))
    else:
        current = {'model': 'R6 current: S, unchanged by B03', 'generation_batch': results['start_generation'],
                   'step': start, 'checkpoint_sha256': start_review['checkpoint_sha256']}
        reading = 'no arm improves on S; S stays the R6 current model'
    return {
        'rule': 'docs/research/r38-r6/README.md, B03 evaluation rule fixed on 2026-12-16 (select_pref.py)',
        'start_step': start, 'start_generation': results['start_generation'],
        'preference_panel_sha256': results['preference_panel_sha256'],
        'reference': results['reference'],
        'arms': checkpoints, 'arm_pairs': pairs, 'hypotheses': hypotheses,
        'training_gaps': results['training_gaps'],
        'decision': {
            'result_step': step, 'mean_paired_delta_vs_start_of_the_improving_arms': means,
            'improves_on_start': improving, 'improving_arms': improving_arms,
            'margin_stands_against_ce': last_pair(MARGIN, CE)['stands_against'],
            'dpo_stands_against_ce': last_pair(DPO, CE)['stands_against'],
            'preference_arm_read': preference_read, 'b03_component': component,
            'r6_current': current, 'reading': reading},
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
