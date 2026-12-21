"""K01E: the teachers compared on their common sources, and the selection the registered rule makes. CPU; the
supervised tokens are counted with the tokenizer of the 1.8B (transformers, no torch on the GPU).

  python -I -B scripts/r39_specialization/k01_teacher/k01e_node.py --pack DIR --rule FILE --out TAG
          --teacher NAME=SET.json [--teacher NAME=SET.json ...]

SET is what k01_review.py bind wrote for one teacher over the rows of the pack: its candidates directory, the
verdict files of its two readers and the adjudication; a teacher with more than one bound set (the 7B: four waves
and the loop rows) names each of them. The common sources are the rows every teacher named has a qualified
candidate for; when Gemini is not among the teachers the comparison is interim (interim_without_gemini in the
receipt and in the selection) and selects nothing for K02A. The rule (selection-rule-v1.json) is read by hash and
nothing in it is reinterpreted: a qualified candidate is an ACCEPT of the binding; the standing against the
reference comes from the readers; the common sources are the rows every teacher compared has a qualified candidate
for; the selection keeps the reference unless a candidate stands teacher_better. dev192, SCREEN-64 and the holdout
are not read. Writes results/K01E/selection-TAG.json (the rows of every arm on the common sources, each with its
teacher and its reason) and the receipt results/K01E/receipt-TAG.json.
A second comparison may be run for one teacher alone against the reference (--supplementary): the rows it keeps
are the rows of a second plan of one node of K02, both arms of that plan trained in the node; its receipt is read
by the hash of its selection and never becomes the receipt of K01E.
"""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import p01_budget  # noqa: E402
import review  # noqa: E402
import k01c_generate  # noqa: E402

NODE = 'K01E'
CODE = ['k01_teacher/k01e_node.py']
CHECKS = ('meaning', 'completeness', 'naturalness', 'numbers_units', 'polarity_roles', 'entities')
STUDENT = 'hy-mt3-1.8b'


def token_count(text):
    """The tokens of a text under the tokenizer of the student: the supervision it costs."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(p01_budget.HF[STUDENT], local_files_only=True)
    return len(tokenizer(text, add_special_tokens=False)['input_ids'])


def standing_of(verdicts, decision):
    """The rule: teacher_better only when both readers write it and the decision is ACCEPT; teacher_worse when both
    write it or the decision is REJECT; equal otherwise."""
    said = [v.get('standing') for v in verdicts if v.get('standing')]
    if decision == 'REJECT':
        return 'teacher_worse'
    if said and all(s == 'teacher_better' for s in said):
        return 'teacher_better'
    if said and all(s == 'teacher_worse' for s in said):
        return 'teacher_worse'
    return 'equal'


def read_teacher(name, set_files):
    """Every row of the pack the teacher has a candidate for, with the decision of the binding and the standing
    of the readers; the candidate file is read for its text hash, its finish and its tokens. One bound set or
    several: a row the sets of the teacher hold twice stops the reading."""
    files = [set_files] if isinstance(set_files, (str, Path)) else list(set_files)
    out, bounds = {}, []
    for set_file in files:
        bound = common.read_json(set_file)
        if bound.get('status') != 'BOUND':
            raise RuntimeError('the set of %s is not bound: %s' % (name, bound.get('status')))
        votes, adjudicated = {}, {}
        for path in bound['verdict_files']:
            for key, value in review.verdicts(path).items():
                votes.setdefault(key, []).append(value)
        if bound.get('adjudication_file'):
            adjudicated = review.verdicts(bound['adjudication_file'])
        directory = Path(bound['candidates_directory'])
        bounds.append(bound)
        for entry in bound['rows']:
            key = entry['key']
            if entry['id'] in out:
                raise RuntimeError('the row %s is in two sets of %s' % (entry['id'], name))
            verdicts = votes.get(key, []) + ([adjudicated[key]] if key in adjudicated else [])
            candidate = common.read_json(directory / (common.sha(entry['id']) + '.json'))
            if candidate['text_sha256'] != entry['text_sha256']:
                raise RuntimeError('the candidate of %s changed since the binding' % entry['id'])
            failed = sorted({check for v in verdicts for check, ok in v['checks'].items() if ok is not True})
            out[entry['id']] = {
                'id': entry['id'], 'key': key, 'direction': entry['direction'], 'decision': entry['decision'],
                'reasons': entry['reasons'], 'standing': standing_of(verdicts, entry['decision']),
                'failed_checks': failed if entry['decision'] == 'REJECT' else [], 'finish': candidate.get('finish'),
                'capped': candidate.get('finish') != 'eos', 'text_sha256': entry['text_sha256'],
                'chrfpp_against_reference': entry.get('chrfpp_against_reference'), 'verdicts': entry.get('verdicts'),
                'adjudicated': entry.get('adjudicated'), 'text': candidate['text'], 'teacher': name,
                'candidates_directory': str(directory), 'set_sha256': common.sha256_file(set_file)}
    return out, bounds


def reference_rates():
    """The acceptance rate of the references per direction, over the reviewed teacher_source units (the review
    admission.py binds), or None when no review is bound."""
    path = os.getenv('R39_TEACHER_SOURCE_REVIEW')
    if not path or not os.getenv('R39_TEACHER_SOURCE_REVIEW_SHA256'):
        return None
    if common.sha256_file(path) != os.environ['R39_TEACHER_SOURCE_REVIEW_SHA256']:
        raise RuntimeError('review hash mismatch')
    counts = {}
    for item in common.read_json(path)['reviews']:
        direction = item['unit']['members'][0]['direction']
        slot = counts.setdefault(direction, Counter())
        slot['units'] += 1
        slot['accepted'] += item['decision'] == 'ACCEPT'
    return {d: {'units': c['units'], 'accepted': c['accepted'], 'rate': round(c['accepted'] / c['units'], 4)} for d, c in counts.items()} if counts else None


def mean(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return round(sum(values) / len(values), 4) if values else None


def compare(pack, teachers, tokens):
    """The readings of every teacher over the common sources, by direction, and what the rule selects. The order
    the rule falls back to is the order of the rule (TEACHERS of k01e_rule), then the name."""
    by_id = {record['source_id']: record for record in pack}
    rule_order = ['gemini', 'hy-mt3-7b', 'k128']
    common_ids = [source_id for source_id in by_id if all(source_id in t and t[source_id]['decision'] == 'ACCEPT' for t in teachers.values())]
    rates = reference_rates()
    readings, kept_out = {}, {}
    for name, rows in teachers.items():
        readings[name], kept_out[name] = {}, []
        for direction in common.DIRECTIONS:
            ids = [i for i in by_id if i in rows and by_id[i]['direction'] == direction]
            shared = [i for i in common_ids if by_id[i]['direction'] == direction]
            part = [rows[i] for i in shared]
            accepts = [i for i in ids if rows[i]['decision'] == 'ACCEPT']
            rate = round(len([i for i in accepts if by_id[i]['direction'] == direction]) / len(ids), 4) if ids else None
            readings[name][direction] = {
                'candidates': len(ids), 'accepted': len(accepts), 'acceptance_rate': rate,
                'common': len(shared), 'standing': dict(Counter(r['standing'] for r in part)),
                'rejected_by_check': dict(sum((Counter(r['failed_checks']) for r in rows.values()
                                               if r['direction'] == direction and r['decision'] == 'REJECT'), Counter())),
                'mechanical_rejections': sum(r['decision'] == 'REJECT' and any(not x.startswith('semantic') for x in r['reasons'])
                                             for r in rows.values() if r['direction'] == direction),
                'capped_or_unfinished': sum(r['capped'] for r in rows.values() if r['direction'] == direction),
                'mean_chrfpp_against_reference': mean(r['chrfpp_against_reference'] for r in part),
                'supervised_tokens_common': sum(tokens[name][i] for i in shared),
                'kept_out_of_the_selection': bool(rates and rate is not None and rate < 2 / 3 * rates[direction]['rate'])}
            if readings[name][direction]['kept_out_of_the_selection']:
                kept_out[name].append(direction)
    # the selection: the reference unless a candidate stands teacher_better
    order = sorted(teachers, key=lambda n: (rule_order.index(n) if n in rule_order else len(rule_order), n))
    selection = []
    for source_id in common_ids:
        direction = by_id[source_id]['direction']
        better = [name for name in order if teachers[name][source_id]['standing'] == 'teacher_better' and direction not in kept_out[name]]
        better.sort(key=lambda n: (-readings[n][direction]['acceptance_rate'], readings[n][direction]['supervised_tokens_common'], order.index(n)))
        chosen = better[0] if better else 'reference'
        selection.append({'id': source_id, 'direction': direction, 'label': by_id[source_id]['label'], 'teacher': chosen,
                          'standing': {name: teachers[name][source_id]['standing'] for name in order},
                          'reason': ('%s stands teacher_better against the reference with both readers%s' % (
                              chosen, '' if len(better) == 1 else ' over %s' % ', '.join(better[1:]))) if better else
                          'the verified reference: no candidate stands teacher_better (%s)' % ', '.join(
                              '%s %s' % (name, teachers[name][source_id]['standing']) for name in order)})
    best = {}
    for direction in common.DIRECTIONS:
        score = {name: readings[name][direction]['standing'].get('teacher_better', 0) - readings[name][direction]['standing'].get('teacher_worse', 0)
                 for name in order if direction not in kept_out[name]}
        top = max(score.values()) if score else None
        names = [name for name in order if score.get(name) == top and top is not None and top > 0]
        names.sort(key=lambda n: (-readings[n][direction]['acceptance_rate'], order.index(n)))
        best[direction] = names[0] if names else 'reference'
    lengths = lambda ids: sorted(len(by_id[i]['source']) for i in ids)  # noqa: E731
    quartile = lambda values: ([values[int(len(values) * q)] for q in (0, .25, .5, .75, -1)] if values else None)  # noqa: E731
    bias = {
        'label': {label: {'pack': sum(by_id[i]['label'] == label for i in by_id), 'common': sum(by_id[i]['label'] == label for i in common_ids)}
                  for label in sorted({by_id[i]['label'] for i in by_id})},
        'source_length_quartiles': {'pack': quartile(lengths(list(by_id))), 'common': quartile(lengths(common_ids))},
        'pilot_rows_in_the_common': sum(by_id[i]['pilot'] for i in common_ids),
    }
    return {
        'pack_rows': len(by_id), 'common_rows': len(common_ids),
        'common_by_direction': {d: sum(by_id[i]['direction'] == d for i in common_ids) for d in common.DIRECTIONS},
        'coverage_of_the_pack': round(len(common_ids) / len(by_id), 4),
        'reference_acceptance': rates, 'teachers': readings, 'kept_out_of_the_selection': kept_out,
        'best_teacher': best, 'selection': selection,
        'selected_by_teacher': dict(Counter(s['teacher'] for s in selection)),
        'selection_bias': bias,
    }


def build(pack_dir, rule_file, sets, out_tag, counter=None, primary=True):
    """The comparison over the bound sets named, its selection file and its receipt. A comparison that is not the
    primary one (a teacher alone against the reference, run to select the rows of a second plan of one node) writes
    primary false: it is read by the hash of its selection and never becomes the receipt of K01E."""
    pack, pack_sha256 = k01c_generate.pack_rows(pack_dir)
    rule = common.read_json(rule_file)
    if rule.get('node') != NODE or rule.get('version') != 'v1':
        raise RuntimeError('not a registered selection rule of K01E')
    teachers = {}
    for name, files in sets.items():
        teachers[name], _ = read_teacher(name, files)
    counter = counter or token_count
    tokens = {name: {i: counter(rows[i]['text']) for i in rows} for name, rows in teachers.items()}
    value = compare(pack, teachers, tokens)
    node = common.node(NODE)
    interim = 'gemini' not in teachers
    sets_out = {name: [{'file': str(path), 'sha256': common.sha256_file(path)} for path in files] for name, files in sets.items()}
    receipt = {
        'node': NODE, 'title': node['title'], 'work': node['work'], 'acceptance': node['acceptance'],
        'status': 'PASS' if value['common_rows'] else 'COMPLETE_NEGATIVE',
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(CODE), 'host': common.host_facts(), 'run': True,
        'rule': {'file': Path(rule_file).name, 'sha256': common.sha256_file(rule_file), 'registered_at': rule['registered_at']},
        'pack': {'manifest_sha256': pack_sha256, 'rows': len(pack)},
        'teachers_compared': sorted(teachers), 'interim_without_gemini': interim,
        'sets': sets_out,
        'new_candidate': False, 'multi_teacher_rule': True, 'best_teacher': value['best_teacher'],
        'readings': value,
        'supervised_tokens': {name: {'common': sum(tokens[name][r['id']] for r in value['selection'])} for name in teachers},
        'not_proven': ['that a reading of two reviewers generalizes: the standing is theirs, over these sources',
                       'that the common sources are a fair sample of the pack: the coverage and the bias are reported, not repaired'],
        'scope': 'R39_DENSE_R1_K01E_TEACHER_COMPARISON_AND_SELECTION_ON_TRAINING_SOURCES_NOT_AN_EVALUATION',
    }
    if not primary:
        receipt['primary'] = False
        receipt['read_beside'] = ('the comparison of every teacher on their common sources gives K01E its status; this one '
                                  'compares %s alone and selects the rows of a second plan of one node, read beside the first'
                                  % ', '.join(sorted(teachers)))
    selection = {
        'node': NODE, 'rule_sha256': receipt['rule']['sha256'], 'pack_manifest_sha256': pack_sha256, 'tag': out_tag,
        'common_rows': value['common_rows'], 'arms': {}, 'teachers_compared': sorted(teachers),
        'interim_without_gemini': interim, 'sets': sets_out,
        'selection': value['selection'], 'best_teacher': value['best_teacher'],
    }
    for name in teachers:
        selection['arms'][name] = [{'id': i, 'teacher': name, 'text_sha256': teachers[name][i]['text_sha256'],
                                    'candidates_directory': teachers[name][i]['candidates_directory'],
                                    'supervised_tokens': tokens[name][i], 'reason': 'the qualified candidate of %s on a common source' % name}
                                   for i in [r['id'] for r in value['selection']] if teachers[name][i]['decision'] == 'ACCEPT']
    selection['arms']['reference'] = [{'id': r['id'], 'teacher': 'reference', 'reason': 'the verified reference of the row'}
                                      for r in value['selection']]
    selection['arms']['multi'] = [dict(r, text_sha256=teachers[r['teacher']][r['id']]['text_sha256'] if r['teacher'] != 'reference' else None,
                                        candidates_directory=teachers[r['teacher']][r['id']]['candidates_directory'] if r['teacher'] != 'reference' else None,
                                        supervised_tokens=tokens[r['teacher']][r['id']] if r['teacher'] != 'reference' else None)
                                  for r in value['selection']]
    selection_sha256 = common.write_new(common.RESULTS / NODE / ('selection-%s.json' % out_tag), selection)
    receipt['selection'] = {'file': 'selection-%s.json' % out_tag, 'sha256': selection_sha256}
    return receipt, common.write_receipt(NODE, receipt, out_tag)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('--pack', type=Path, required=True)
    cli.add_argument('--rule', type=Path, default=common.RESULTS / NODE / 'selection-rule-v1.json')
    cli.add_argument('--teacher', action='append', required=True, metavar='NAME=SET.json')
    cli.add_argument('--out', required=True, help='the tag of the selection file and of the receipt')
    cli.add_argument('--supplementary', action='store_true',
                     help='a comparison read beside the primary one: its receipt never becomes the receipt of K01E')
    args = cli.parse_args()
    sets = {}
    for item in args.teacher:
        name, file = item.split('=', 1)
        sets.setdefault(name, []).append(Path(file))
    receipt, digest = build(args.pack, args.rule, sets, args.out, primary=not args.supplementary)
    print(json.dumps({'node': NODE, 'status': receipt['status'], 'common_rows': receipt['readings']['common_rows'],
                      'coverage': receipt['readings']['coverage_of_the_pack'], 'best_teacher': receipt['best_teacher'],
                      'selected_by_teacher': receipt['readings']['selected_by_teacher'], 'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
