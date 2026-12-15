"""Apply the rule fixed in the R5 README on 2026-12-16 for the candidate of the ladder.

Usage: select_incumbent.py OUT_DIR

OUT_DIR comes from analyze_rung3.py. It holds, for the start checkpoint and for every rung
checkpoint that was generated, a bound semantic review against BASE
(repeat/semantic-review-sNNN.json; the start's review is bound again into this directory),
the paired generation against BASE and the pairwise comparison of each checkpoint with
every earlier one. The checkpoints are walked in step order: one becomes the incumbent when
it is a positive candidate against BASE (the three rules) and loses nothing against the
current incumbent (paired chrF++ not negative in either direction, and no row where its
semantic class is worse than the incumbent's). The gate to the next rung is open when any
checkpoint of this rung is positive and loses nothing against the start. Writes
OUT_DIR/incumbent.json; nothing is replayed or overwritten.
"""
import json
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze_run
from analyze_rung3 import RULE_1, RULE_3

RANK = {'correct': 0, 'minor': 1, 'major': 2}


def classes(review):
    """The class of the B01 arm of a bound review, by row index."""
    rows = [r for d in analyze_run.DIRECTIONS for r in review['directions'][d]['rows']]
    return {r['index']: r['class_b01'] for r in rows}


def worse_rows(review, incumbent):
    """Rows where the review's B01 arm has a worse semantic class than the incumbent's."""
    mine, theirs = classes(review), classes(incumbent)
    if sorted(mine) != sorted(theirs):
        raise ValueError('the two reviews do not cover the same rows')
    return [index for index in sorted(mine) if RANK[mine[index]] > RANK[theirs[index]]]


def select(out):
    results = analyze_run.load(out / 'actual-results.json')
    start = results['start_step']
    steps = sorted(int(tag.rsplit('-s', 1)[1]) for tag in results['generation'])
    reviews = {}
    for step in (start,) + tuple(steps):
        path = out / 'repeat' / ('semantic-review-s%03d.json' % step)
        if not path.is_file():
            raise SystemExit('no bound semantic review for step %d' % step)
        reviews[step] = analyze_run.load(path)
    incumbent, chain, gate = start, {}, False
    for step in steps:
        tag = 'repeat-s%03d' % step
        generation = results['generation'][tag]
        rules = dict(generation['selection_rule'])
        rules['rule_2_no_new_semantic_error'] = bool(
            reviews[step]['selection_rule_2_no_new_semantic_error']['both'])
        positive = bool(rules[RULE_1] and rules['rule_2_no_new_semantic_error'] and rules[RULE_3])
        against = generation['versus_earlier']['%d' % incumbent]
        worse = worse_rows(reviews[step], reviews[incumbent])
        qualifies = bool(positive and against['loses_nothing_on_the_metric'] and not worse)
        chain['%d' % step] = {
            'positive_candidate': positive, 'rules': rules, 'incumbent_before': incumbent,
            'metric_not_negative_against_incumbent': bool(against['loses_nothing_on_the_metric']),
            'rows_with_a_worse_class_than_the_incumbent': worse, 'becomes_incumbent': qualifies}
        if qualifies:
            incumbent = step
        if '%d' % start in generation['versus_earlier']:
            against_start = generation['versus_earlier']['%d' % start]
            gate = gate or bool(positive and against_start['loses_nothing_on_the_metric']
                                and not worse_rows(reviews[step], reviews[start]))
    return {
        'rule': 'docs/research/r38-r5/README.md, "Rung 4 and the final candidate" (2026-12-16)',
        'start_step': start, 'chain': chain, 'incumbent_step': incumbent,
        'gate_to_the_next_rung': gate,
        'reviewer': reviews[steps[0]].get('reviewer') if steps else None,
        'promotion_eligible': False}


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    out = Path(ROOT / sys.argv[1])
    result = select(out)
    analyze_run.dump(out, 'incumbent.json', result)
    print(json.dumps({k: result[k] for k in ('start_step', 'incumbent_step', 'gate_to_the_next_rung')}
                     | {'chain': {s: (c['positive_candidate'], c['incumbent_before'],
                                      c['metric_not_negative_against_incumbent'],
                                      c['rows_with_a_worse_class_than_the_incumbent'], c['becomes_incumbent'])
                                  for s, c in result['chain'].items()}}, sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
