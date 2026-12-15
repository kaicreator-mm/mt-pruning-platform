"""Apply the evaluation rule fixed for the R38-R6 stage in the R6 README on 2026-12-16.

Usage: select_stage.py OUT_DIR A0_REVIEW [--plain PLAIN_REVIEW]

OUT_DIR comes from analyze_stage.py and stage_pairs.py: for every generated checkpoint of
each arm the paired generation against BASE, the candidate-against-candidate comparison with
the generation of the R5 candidate (A0), and a bound semantic review
(<arm>/semantic-review-sNNN.json). A0_REVIEW is the bound review of the R5 candidate
against BASE. PLAIN_REVIEW, when given, is the bound review of the end checkpoint of R5
rung 3, the plain continuation of the R5 recipe.

The rule, for the last checkpoint of each arm (start + 128):
- positive candidate: the three rules of the R5 selection against BASE (paired chrF++ not
  negative in either direction with a positive mean, no new semantic error against BASE, and
  an improved pair on a decisive first decision);
- improves on A0: a positive candidate that against the generation of A0 has paired chrF++
  not negative in either direction with a positive mean, no row with a worse semantic class
  than A0's, and an improved pair on a decisive decision;
- curriculum adopted over uniform: A2 improves on A0 and, against A1 at the same update
  count, has paired chrF++ not negative in either direction, no row with a worse semantic
  class, and an improved pair on a decisive decision.
"Decisive" is the R5 definition: a complete pair, a positive delta, and a first decision
with margins above the tie epsilon on both arms. Writes OUT_DIR/selection.json; nothing is
replayed or overwritten.
"""
import json
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_rung3
import analyze_run
import stage_pairs

DIRECTIONS = analyze_run.DIRECTIONS
ARMS = stage_pairs.ARMS
RULE_1, RULE_3 = analyze_rung3.RULE_1, analyze_rung3.RULE_3
RULE_2 = 'rule_2_no_new_semantic_error'
RANK = {'correct': 0, 'minor': 1, 'major': 2}
STAGE_UPDATES = 128


def classes(review):
    """The class of the reviewed arm of a bound review, by row (token record)."""
    rows = [r for d in DIRECTIONS for r in review['directions'][d]['rows']]
    if len(rows) != 16 or len({r['token_record_sha256'] for r in rows}) != 16:
        raise ValueError('a bound review does not hold sixteen different rows')
    return {r['token_record_sha256']: r['class_b01'] for r in rows}


def worse_rows(mine, theirs):
    """Rows (token records) where `mine` has a worse semantic class than `theirs`."""
    if sorted(mine) != sorted(theirs):
        raise ValueError('the two reviews do not cover the same rows')
    return [record for record in sorted(mine) if RANK[mine[record]] > RANK[theirs[record]]]


def decisive(rows, sign):
    """Improved (sign +1) or lost (sign -1) pairs on a decisive first decision."""
    return sum(bool(r['complete_pair'] and sign * r['delta'] > 0 and r['first_difference']
                    and r['first_difference']['robust']) for r in rows)


def versus(directions, rows):
    """An arm checkpoint against the generation of another checkpoint of the student."""
    deltas = [directions[d]['mean_paired_delta'] for d in DIRECTIONS]
    known = all(x is not None for x in deltas)
    return {
        'mean_paired_delta': {d: directions[d]['mean_paired_delta'] for d in DIRECTIONS},
        'not_negative_in_either_direction': bool(known and all(x >= 0 for x in deltas)),
        'positive_mean': bool(known and sum(deltas) / len(deltas) > 0),
        'improved': sum(r['complete_pair'] and r['delta'] > 0 for r in rows),
        'worsened': sum(r['complete_pair'] and r['delta'] < 0 for r in rows),
        'same_output': sum(r['same_output'] for r in rows),
        'decisive_improvements': decisive(rows, 1), 'decisive_losses': decisive(rows, -1)}


def review_of(out, arm, step, generation, checkpoints):
    """The bound review of an arm checkpoint, checked against the generation and the checkpoint."""
    review = analyze_run.load(out / arm / ('semantic-review-s%03d.json' % step))
    paired = analyze_run.load(out / arm / ('paired-generation-s%03d.json' % step))
    saved = [c for c in checkpoints if c['step'] == step]
    if (review['generation_batch'] != generation['generation_batch'] or review['checkpoint_step'] != step
            or paired['checkpoint_sha256'] != review['checkpoint_sha256'] or len(saved) != 1
            or saved[0]['sha256'] != review['checkpoint_sha256']):
        raise ValueError('the review of %s step %d does not belong to this checkpoint' % (arm, step))
    return review, paired


def select(out, a0_review, plain_review=None):
    results = analyze_run.load(out / 'actual-results.json')
    pairs = analyze_run.load(out / 'stage-pairs.json')
    found = stage_pairs.generations_of(results)
    start, a0 = a0_review['checkpoint_step'], classes(a0_review)
    if a0_review['generation_batch'] != results['r5_best_generation']:
        raise ValueError('the A0 review is not bound to the generation the arms are paired with')
    checkpoints, improves, trained_to, bound = {}, {}, {}, {}
    for arm in ARMS:
        if results['arms'][arm]['start_checkpoint_sha256'] != a0_review['checkpoint_sha256']:
            raise ValueError('%s does not start from the checkpoint A0 was reviewed at' % arm)
        steps = sorted(found[arm])
        with (out / arm / 'training-steps.jsonl').open(encoding='utf-8') as handle:
            trained_to[arm] = json.loads(handle.read().splitlines()[-1])['step']
        if steps[-1] != trained_to[arm] or trained_to[arm] != start + STAGE_UPDATES:
            raise ValueError('%s: its last checkpoint was not generated, or the stage is not %d updates'
                             % (arm, STAGE_UPDATES))
        checkpoints[arm] = {}
        for step in steps:
            tag = '%s-s%03d' % (arm, step)
            generation = results['generation'][tag]
            review, paired = review_of(out, arm, step, generation, results['arms'][arm]['checkpoints'])
            bound[arm, step] = review
            rules = dict(analyze_rung3.paired_rules(paired['directions'], paired['rows']))
            rules[RULE_2] = bool(review['selection_rule_2_no_new_semantic_error']['both'])
            if rules != dict(pairs['pairings']['versus_base_rules'][tag], **{RULE_2: rules[RULE_2]}):
                raise ValueError('%s: the rules read here differ from stage_pairs.py' % tag)
            positive = bool(rules[RULE_1] and rules[RULE_2] and rules[RULE_3])
            rows = analyze_run.load(out / arm / ('versus-r5-best-%s.json' % tag))['rows']
            against = versus(generation['versus_r5_best'], rows)
            against['rows_with_a_worse_class_than_a0'] = worse_rows(classes(review), a0)
            improves[arm, step] = bool(positive and against['not_negative_in_either_direction']
                                       and against['positive_mean'] and not against['rows_with_a_worse_class_than_a0']
                                       and against['decisive_improvements'] >= 1)
            checkpoints[arm]['%d' % step] = {
                'generation_batch': generation['generation_batch'],
                'checkpoint_sha256': review['checkpoint_sha256'],
                'versus_base': generation['versus_base'],
                'base_mean_chrfpp': {d: generation['versus_base'][d]['base_mean_chrfpp'] for d in DIRECTIONS},
                'arm_mean_chrfpp': {d: generation['versus_base'][d]['b01_mean_chrfpp'] for d in DIRECTIONS},
                'rules': rules, 'positive_candidate': positive,
                'classes': {c: sum(x == c for x in classes(review).values()) for c in RANK},
                'new_errors_vs_base': {d: review['directions'][d]['summary']['new_errors_vs_base']
                                       for d in DIRECTIONS},
                'versus_a0': against, 'improves_on_a0': improves[arm, step]}
    compared = {}
    for step in sorted(set(found['uniform']) & set(found['curriculum'])):
        name = stage_pairs.curriculum_name(step)
        pair = analyze_run.load(out / stage_pairs.PAIRS / ('pairwise-%s.json' % name))
        if (pair['reference_step'] != step or pair['checkpoint_step'] != step
                or pair['generation_batch'] != results['generation']['curriculum-s%03d' % step]['generation_batch']
                or pair['reference_generation_batch'] != results['generation']['uniform-s%03d' % step]['generation_batch']):
            raise ValueError('the pairing of the two arms at step %d is not their generation' % step)
        against = versus(pair['directions'], pair['rows'])
        against['rows_with_a_worse_class_than_uniform'] = worse_rows(
            classes(bound['curriculum', step]), classes(bound['uniform', step]))
        against['curriculum_better'] = bool(against['not_negative_in_either_direction']
                                            and not against['rows_with_a_worse_class_than_uniform']
                                            and against['decisive_improvements'] >= 1)
        compared['%d' % step] = against
    if trained_to['uniform'] != trained_to['curriculum'] or '%d' % trained_to['uniform'] not in compared:
        raise ValueError('the last checkpoints of the two arms were not generated at one update count')
    last = '%d' % trained_to['uniform']
    adopted = bool(improves['curriculum', trained_to['curriculum']] and compared[last]['curriculum_better'])
    # The rule: the curriculum when adopted; else the uniform arm when it improves on A0; else
    # neither. An arm that improves on A0 is still reported as such when it is not adopted.
    reported = ('curriculum' if adopted else
                'uniform' if improves['uniform', trained_to['uniform']] else
                'curriculum' if improves['curriculum', trained_to['curriculum']] else None)
    plain = None
    if plain_review is not None:
        if (plain_review['checkpoint_step'] != pairs['plain_continuation_step']
                or plain_review['generation_batch'] != pairs['plain_continuation_generation']):
            raise ValueError('the plain continuation review is not the one the arms were paired with')
        theirs = classes(plain_review)
        plain = {'generation_batch': pairs['plain_continuation_generation'], 'step': plain_review['checkpoint_step'],
                 'role': 'the R5 recipe continued for the same number of updates from the same start; reported, no role in the rule',
                 'arms': {}}
        for arm in ARMS:
            for step in found[arm]:
                tag = '%s-s%03d' % (arm, step)
                name = stage_pairs.plain_name(arm, step, pairs['plain_continuation_step'])
                pair = analyze_run.load(out / stage_pairs.PAIRS / ('pairwise-%s.json' % name))
                if pair['generation_batch'] != results['generation'][tag]['generation_batch']:
                    raise ValueError('%s: the pairing with the plain continuation is not this generation' % tag)
                summary = versus(pair['directions'], pair['rows'])
                summary['rows_with_a_worse_class_than_the_plain_continuation'] = worse_rows(
                    classes(bound[arm, step]), theirs)
                plain['arms'][tag] = summary
    return {
        'rule': 'docs/research/r38-r6/README.md, evaluation rule fixed on 2026-12-16 (select_stage.py)',
        'start_step': start, 'stage_panel_sha256': results['stage_panel_sha256'],
        'r5_best_generation': results['r5_best_generation'],
        'arms': checkpoints, 'curriculum_vs_uniform': compared,
        'decision': {
            'result_step': trained_to['uniform'],
            'improves_on_a0': {arm: improves[arm, trained_to[arm]] for arm in ARMS},
            'curriculum_adopted_over_uniform': adopted, 'reported': reported,
            'reading': ('the curriculum arm improves on the R5 candidate and stands against the uniform arm'
                        if adopted else
                        'the uniform arm improves on the R5 candidate; the curriculum is not adopted'
                        if reported == 'uniform' else
                        'the curriculum arm improves on the R5 candidate but does not stand against the uniform arm'
                        if reported == 'curriculum' else
                        'neither arm improves on the R5 candidate')},
        'plain_continuation_reference': plain,
        'reviewer': a0_review.get('reviewer'), 'promotion_eligible': False}


def main():
    arguments = sys.argv[1:]
    if len(arguments) < 2:
        raise SystemExit(__doc__)
    out = Path(ROOT / arguments[0])
    plain = None
    if '--plain' in arguments:
        plain = analyze_run.load(arguments[arguments.index('--plain') + 1])
    result = select(out, analyze_run.load(arguments[1]), plain)
    analyze_run.dump(out, 'selection.json', result)
    print(json.dumps({'decision': result['decision'],
                      'curriculum_vs_uniform': {s: {k: v[k] for k in ('mean_paired_delta', 'curriculum_better',
                                                                       'rows_with_a_worse_class_than_uniform')}
                                                for s, v in result['curriculum_vs_uniform'].items()},
                      'arms': {arm: {s: {'positive_candidate': c['positive_candidate'],
                                         'improves_on_a0': c['improves_on_a0'],
                                         'vs_a0': c['versus_a0']['mean_paired_delta']}
                                     for s, c in checkpoints.items()}
                               for arm, checkpoints in result['arms'].items()}}, sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
