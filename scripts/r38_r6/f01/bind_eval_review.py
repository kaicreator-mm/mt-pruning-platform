"""R38-R6 F01: bind an authored semantic review of the final comparison to the redacted records.

Usage: bind_eval_review.py JUDGMENTS OUT_DIR

JUDGMENTS is written by the reviewer after reading the review sheets on the V100. Per row:
its key (the first twelve signs of the row's token-record hash) and, for every system, a
class (correct, minor: meaning kept with wrong or missing content, major: meaning changed or
lost), whether the key facts of the source are kept (numbers, names, negation, time: kept or
lost), a fluency mark for the Burmese outputs (natural, awkward, broken; zh-my only), and an
English note. A system whose output is another system's is marked `same_as` that system.

The script checks that the authored rows line up with the redacted records (the key of every
row exactly once; a `same_as` only where the two text hashes are equal), attaches hashes and
mechanical numbers, and derives per system and group: semantic accuracy (correct share),
severe error rate (major share), key fact retention and Burmese naturalness, next to the
class counts, and every system's classes against every other's. It also lists where the
review and the mechanical facts point different ways (judged correct with the digits of the
reference not kept, or judged major with the digits kept). Nothing in the output is raw text.
"""
import json
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / 'b01', HERE.parents[1] / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_eval
import analyze_run

CLASSES = ('correct', 'minor', 'major')
FACTS = ('kept', 'lost')
FLUENCY = ('natural', 'awkward', 'broken')


def bind(result, judgments):
    """The bound review of every row, or an error naming the first row that does not line up."""
    rows = result['rows']
    systems = [system for system in analyze_eval.SYSTEMS if system in result['scores']]
    authored = {entry['key']: entry for entry in judgments['rows']}
    if len(authored) != len(judgments['rows']):
        raise ValueError('a row key is authored twice')
    if set(authored) != {row['token_record_sha256'][:12] for row in rows}:
        raise ValueError('the authored keys are not the rows of the result exactly once')
    bound = []
    for index, row in enumerate(rows):
        entry = authored[row['token_record_sha256'][:12]]
        if set(entry['systems']) != set(systems):
            raise ValueError('row %d: not every system is judged' % index)
        marks = {}
        for system in systems:
            mark = entry['systems'][system]
            if 'same_as' in mark:
                continue
            if mark.get('class') not in CLASSES or mark.get('facts') not in FACTS:
                raise ValueError('row %d: %s has no class or no fact mark' % (index, system))
            if not str(mark.get('note', '')).strip():
                raise ValueError('row %d: %s has no note' % (index, system))
            if row['direction'] == 'zh-my' and mark.get('fluency') not in FLUENCY:
                raise ValueError('row %d: %s has no fluency mark for a Burmese output' % (index, system))
            if row['direction'] == 'my-zh' and mark.get('fluency') is not None:
                raise ValueError('row %d: %s carries a fluency mark on a Chinese output' % (index, system))
            marks[system] = {'class': mark['class'], 'facts': mark['facts'], 'fluency': mark.get('fluency'),
                             'note': mark['note'].strip(), 'same_as': None,
                             'text_sha256': row['systems'][system]['text_sha256']}
        for system in systems:
            mark = entry['systems'][system]
            if 'same_as' not in mark:
                continue
            other = mark['same_as']
            if other not in marks:
                raise ValueError('row %d: %s is the same as a system that is not judged itself' % (index, system))
            if row['systems'][system]['text_sha256'] != row['systems'][other]['text_sha256']:
                raise ValueError('row %d: %s is not the text of %s' % (index, system, other))
            marks[system] = dict(marks[other], same_as=other, text_sha256=row['systems'][system]['text_sha256'])
        bound.append({'index': index, 'key': row['token_record_sha256'][:12], 'group': row['group'],
                      'role': row['role'], 'corpus': row['corpus'], 'direction': row['direction'],
                      'long': row['long'], 'systems': marks})
    return bound, systems


def one_system(members, system):
    """Class counts and rates of one system on a group of bound rows."""
    judged = [entry['systems'][system] for entry in members]
    burmese = [entry['systems'][system] for entry in members if entry['direction'] == 'zh-my']
    return {
        'rows': len(judged),
        'correct': sum(m['class'] == 'correct' for m in judged),
        'minor': sum(m['class'] == 'minor' for m in judged),
        'major': sum(m['class'] == 'major' for m in judged),
        'semantic_accuracy': sum(m['class'] == 'correct' for m in judged) / len(judged),
        'severe_error_rate': sum(m['class'] == 'major' for m in judged) / len(judged),
        'key_facts_kept': sum(m['facts'] == 'kept' for m in judged),
        'key_fact_retention': sum(m['facts'] == 'kept' for m in judged) / len(judged),
        'natural': sum(m['fluency'] == 'natural' for m in burmese),
        'awkward': sum(m['fluency'] == 'awkward' for m in burmese),
        'broken': sum(m['fluency'] == 'broken' for m in burmese),
        'burmese_naturalness': (sum(m['fluency'] == 'natural' for m in burmese) / len(burmese)
                                if burmese else None)}


def versus(members, candidate, other):
    """The candidate system against another on a group of rows: rows with a better, the same
    or a worse class, and the key facts each keeps where the other loses them."""
    better = same = worse = 0
    won = lost = 0
    for entry in members:
        rank = CLASSES.index(entry['systems'][candidate]['class']) - CLASSES.index(entry['systems'][other]['class'])
        better, same, worse = better + (rank < 0), same + (rank == 0), worse + (rank > 0)
        won += entry['systems'][candidate]['facts'] == 'kept' and entry['systems'][other]['facts'] == 'lost'
        lost += entry['systems'][candidate]['facts'] == 'lost' and entry['systems'][other]['facts'] == 'kept'
    return {'rows': len(members), 'better_class': better, 'same_class': same, 'worse_class': worse,
            'facts_kept_where_other_lost': won, 'facts_lost_where_other_kept': lost}


def disagreements(bound, result):
    """Rows where the review and the mechanical facts point different ways."""
    found = []
    for entry in bound:
        for system, mark in entry['systems'].items():
            record = result['rows'][entry['index']]['systems'][system]
            if (mark['class'] == 'correct' and mark['facts'] == 'kept' and record['digit_diff'] > 0) or (
                    mark['class'] == 'major' and record['digit_diff'] == 0 and mark['facts'] == 'kept'):
                found.append({'index': entry['index'], 'system': system, 'class': mark['class'],
                              'facts': mark['facts'], 'digit_diff': record['digit_diff']})
    return found


def derive(result, judgments):
    """The whole bound review of one mechanical result."""
    bound, systems = bind(result, judgments)
    long = set(result['long_groups'])
    groups_of = lambda entry: analyze_eval.groups_of(result['rows'][entry['index']], long)  # noqa: E731
    keys = sorted({key for row in result['rows'] for key in analyze_eval.groups_of(row, long)})
    summary = {system: {} for system in systems}
    comparisons = {}
    for key in keys:
        members = [entry for entry in bound if key in groups_of(entry)]
        for system in systems:
            summary[system][key] = one_system(members, system)
        comparisons[key] = {'%s against %s' % (second, first): versus(members, second, first)
                            for first, second in analyze_eval.PAIRS if first in systems and second in systems}
    return {
        'status': 'F01_BOUND_SEMANTIC_REVIEW', 'scope': result['scope'],
        'panel_sha256': result['panel_sha256'], 'contract_sha256': result['contract_sha256'],
        'reviewer': judgments['reviewer'], 'limitations': judgments['limitations'],
        'classes': CLASSES, 'facts': FACTS, 'fluency': FLUENCY,
        'systems': systems, 'summary': summary, 'class_comparisons': comparisons,
        'disagreements_with_mechanical_facts': disagreements(bound, result),
        'rows': bound, 'promotion_eligible': False}


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    out = ROOT / sys.argv[2]
    result = analyze_run.load(out / 'actual-results.json')
    review = derive(result, analyze_run.load(sys.argv[1]))
    review['result_sha256'] = analyze_run.sha(out / 'actual-results.json')
    analyze_run.dump(out, 'semantic-review.json', review)
    print(json.dumps({
        'summary': {system: {key: {k: value[k] for k in ('rows', 'correct', 'minor', 'major', 'key_facts_kept',
                                                         'natural', 'awkward', 'broken')}
                             for key, value in groups.items() if key.startswith('all:')}
                    for system, groups in review['summary'].items()},
        'disagreements': len(review['disagreements_with_mechanical_facts'])}, sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
