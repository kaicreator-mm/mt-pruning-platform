"""Bind the authored semantic review of an R6.1 N01/N02 generation result.

Usage: bind_memory_review.py JUDGMENTS DERIVED_DIR

Judgements use the row key (the first twelve token-record hash signs) and one mark per arm:
class correct/minor/major, facts kept/lost, an English note, fluency natural/awkward/broken
for zh-my, and same_as another arm when the text hash is identical. Mechanical expansion
eligibility is necessary but insufficient: a research candidate must also recover at least
one more reviewed error than it introduces and introduce no new major error.
"""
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

CLASSES = ('correct', 'minor', 'major')
FACTS = ('kept', 'lost')
FLUENCY = ('natural', 'awkward', 'broken')


def bind(result, judgments):
    rows = result['rows']
    systems = list(result['scores'])
    authored = {row['key']: row for row in judgments['rows']}
    if len(authored) != len(judgments['rows']):
        raise ValueError('a row key is authored twice')
    if set(authored) != {row['token_record_sha256'][:12] for row in rows}:
        raise ValueError('the authored keys are not exactly the result rows')
    bound = []
    for index, row in enumerate(rows):
        entry = authored[row['token_record_sha256'][:12]]
        if set(entry['systems']) != set(systems):
            raise ValueError('row %d does not judge every arm' % index)
        marks = {}
        for arm in systems:
            mark = entry['systems'][arm]
            if 'same_as' in mark:
                continue
            if mark.get('class') not in CLASSES or mark.get('facts') not in FACTS:
                raise ValueError('row %d: missing class or facts for %s' % (index, arm))
            if not str(mark.get('note', '')).strip():
                raise ValueError('row %d: missing note for %s' % (index, arm))
            if row['direction'] == 'zh-my' and mark.get('fluency') not in FLUENCY:
                raise ValueError('row %d: missing Burmese fluency for %s' % (index, arm))
            if row['direction'] == 'my-zh' and mark.get('fluency') is not None:
                raise ValueError('row %d: fluency on a Chinese output' % index)
            marks[arm] = {'class': mark['class'], 'facts': mark['facts'],
                          'fluency': mark.get('fluency'), 'note': mark['note'].strip(),
                          'error_type': mark.get('error_type'), 'same_as': None,
                          'text_sha256': row['systems'][arm]['hypothesis_sha256']}
        for arm in systems:
            mark = entry['systems'][arm]
            if 'same_as' not in mark:
                continue
            other = mark['same_as']
            if other not in marks:
                raise ValueError('row %d: %s is the same as an unjudged arm' % (index, arm))
            if row['systems'][arm]['hypothesis_sha256'] != row['systems'][other]['hypothesis_sha256']:
                raise ValueError('row %d: %s is not the text of %s' % (index, arm, other))
            marks[arm] = dict(marks[other], same_as=other,
                              text_sha256=row['systems'][arm]['hypothesis_sha256'])
        bound.append({'index': index, 'key': row['token_record_sha256'][:12], 'group': row['group'],
                      'panel': row['panel'], 'direction': row['direction'], 'family': row['family'],
                      'systems': marks})
    return bound, systems


def summarize(bound, systems):
    groups = sorted({key for row in bound for key in analyze_memory.keys(row)})
    result = {arm: {} for arm in systems}
    for arm in systems:
        for key in groups:
            members = [row for row in bound if key in analyze_memory.keys(row)]
            marks = [row['systems'][arm] for row in members]
            burmese = [row['systems'][arm] for row in members if row['direction'] == 'zh-my']
            result[arm][key] = {
                'rows': len(marks), 'correct': sum(m['class'] == 'correct' for m in marks),
                'minor': sum(m['class'] == 'minor' for m in marks),
                'major': sum(m['class'] == 'major' for m in marks),
                'semantic_accuracy': sum(m['class'] == 'correct' for m in marks) / len(marks),
                'severe_error_rate': sum(m['class'] == 'major' for m in marks) / len(marks),
                'facts_kept': sum(m['facts'] == 'kept' for m in marks),
                'natural': sum(m['fluency'] == 'natural' for m in burmese),
                'awkward': sum(m['fluency'] == 'awkward' for m in burmese),
                'broken': sum(m['fluency'] == 'broken' for m in burmese)}
    return result


def compare(bound, candidate, other):
    groups = sorted({key for row in bound for key in analyze_memory.keys(row)})
    result = {}
    for key in groups:
        members = [row for row in bound if key in analyze_memory.keys(row)]
        recovered = introduced = better = worse = new_major = 0
        for row in members:
            before, after = row['systems'][other], row['systems'][candidate]
            recovered += before['class'] != 'correct' and after['class'] == 'correct'
            introduced += before['class'] == 'correct' and after['class'] != 'correct'
            better += CLASSES.index(after['class']) < CLASSES.index(before['class'])
            worse += CLASSES.index(after['class']) > CLASSES.index(before['class'])
            new_major += before['class'] != 'major' and after['class'] == 'major'
        result[key] = {'rows': len(members), 'recovered_errors': recovered,
                       'new_errors': introduced, 'new_major_errors': new_major,
                       'better_class': better, 'worse_class': worse}
    return result


def derive(result, judgments):
    bound, systems = bind(result, judgments)
    summary = summarize(bound, systems)
    comparisons = {}
    if result['experiment'] == 'n01':
        pairs = [('N2', 'N0'), ('N3', 'N1')]
    elif result['experiment'] == 'n02':
        pairs = [('N1', 'N0'), ('N2', 'N0'), ('N3', 'N0'), ('N4', 'N0'), ('N2', 'N1')]
    else:
        pairs = [('N1', 'N0')]
    for candidate, other in pairs:
        comparisons['%s-vs-%s' % (candidate, other)] = compare(bound, candidate, other)
    selection = {}
    if result['experiment'] in ('n02', 'n03'):
        for arm in (('N1', 'N2', 'N3', 'N4') if result['experiment'] == 'n02' else ('N1',)):
            mechanical = result['screening_eligibility'][arm]['mechanical_expansion_eligible']
            comparison = comparisons['%s-vs-N0' % arm]
            all_rows = {direction: comparison['all:' + direction] for direction in analyze_memory.DIRECTIONS}
            new_major = sum(item['new_major_errors'] for item in all_rows.values())
            recovered = sum(item['recovered_errors'] for item in all_rows.values())
            introduced = sum(item['new_errors'] for item in all_rows.values())
            selection[arm] = {
                'mechanical_expansion_eligible': mechanical,
                'new_major_errors': new_major, 'recovered_errors': recovered, 'new_errors': introduced,
                'research_candidate': bool(mechanical and new_major == 0 and recovered > introduced),
                'requires_larger_development_and_independent_evaluation': True,
                'adopted': False}
    return {'status': 'R38_R6_1_BOUND_SEMANTIC_REVIEW', 'scope': result['scope'],
            'experiment': result['experiment'], 'generation_batch': result['generation_batch'],
            'result_sha256': None, 'reviewer': judgments['reviewer'], 'limitations': judgments['limitations'],
            'summary': summary, 'comparisons': comparisons, 'selection': selection,
            'rows': bound, 'promotion_eligible': False}


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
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
    sys.exit(main())
