"""Bind authored L02 semantic judgments and apply the recurrent adoption gate."""
import json
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_memory
import analyze_run
import bind_memory_review


def derive(result, judgments):
    bound, systems = bind_memory_review.bind(result, judgments)
    summary = bind_memory_review.summarize(bound, systems)
    comparisons = {}
    for candidate, other in (('recurrent', 'direct'), ('recurrent', 'r5'), ('direct', 'r5')):
        comparisons['%s-vs-%s' % (candidate, other)] = bind_memory_review.compare(bound, candidate, other)
    selection = {'mechanical_eligible': result['mechanical_gate']['eligible'],
                 'semantic_review_required': True, 'adopted': False}
    if result['mechanical_gate']['eligible']:
        total = {'recovered_errors': 0, 'new_errors': 0, 'new_major_errors': 0}
        for name in ('recurrent-vs-direct', 'recurrent-vs-r5'):
            for direction in analyze_memory.DIRECTIONS:
                part = comparisons[name]['all:' + direction]
                for key in total:
                    total[key] += part[key]
        selection.update(total)
        selection['adopted'] = bool(total['new_errors'] == 0 and total['new_major_errors'] == 0
                                    and total['recovered_errors'] > 0)
    return {'status': 'R38_R6_1_L02_BOUND_SEMANTIC_REVIEW', 'scope': result['scope'],
            'experiment': 'l02', 'generation_batch': result['generation_batch'],
            'reviewer': judgments['reviewer'], 'limitations': judgments['limitations'],
            'summary': summary, 'comparisons': comparisons, 'selection': selection,
            'rows': bound, 'promotion_eligible': False}


def main():
    if len(sys.argv) != 3:
        raise SystemExit('Usage: bind_l02_review.py JUDGMENTS DERIVED_DIR')
    out = ROOT / sys.argv[2]
    result = analyze_run.load(out / 'actual-results.json')
    review = derive(result, analyze_run.load(sys.argv[1]))
    review['result_sha256'] = analyze_run.sha(out / 'actual-results.json')
    analyze_run.dump(out, 'semantic-review.json', review)
    print(json.dumps({'selection': review['selection'],
                      'comparisons': {name: {key: value for key, value in groups.items()
                                             if key.startswith('all:')}
                                      for name, groups in review['comparisons'].items()}}, sort_keys=True))


if __name__ == '__main__':
    main()
