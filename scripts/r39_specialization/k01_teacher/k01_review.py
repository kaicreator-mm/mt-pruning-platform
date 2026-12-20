"""K01: teacher candidates against their source and the admitted reference: the sheet the readers read, and the
binding of their verdicts into the teacher set of one generation plan. CPU, torch-free; raw text stays on the host.

  python -I -B scripts/r39_specialization/k01_teacher/k01_review.py sheet --candidates DIR --out PREFIX [--per-sheet 16]
  python -I -B scripts/r39_specialization/k01_teacher/k01_review.py bind --candidates DIR --units PREFIX-NN.units.json [..]
                                                      --verdicts FILE [..] [--adjudication FILE] --out SET.json

RULE is fixed before any candidate is read. A sheet shows the source, the admitted reference and the candidate of
every row that was generated; the readers judge the candidate as a translation of the source. Nothing here judges.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES.parent / 'r38_r4' / 'l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import admission  # noqa: E402
import common  # noqa: E402
import l02_eval  # noqa: E402  the project's chrF++
import review  # noqa: E402

CODE = ['k01_teacher/k01_review.py']
RULE = {
    'mechanical': 'name reasons and never accept: the candidate ended by an end token, is not empty, is not a copy of '
                  'its source, and is written in the script of the target language; a candidate with a mechanical '
                  'reason is rejected whatever the readers say',
    'semantic': 'a candidate is accepted only by the reading: two independent bilingual readers judge it as a '
                'translation of the SOURCE on the six checks admission.py requires of a reference; where they '
                'disagree an adjudication decides; the admitted reference is shown as the fact record of the row',
    'unified_score': 'chrF++ of the candidate against the reference is recorded for every row and is not a gate',
}
MINIMUM = 16                         # accepted candidates a direction needs before its teacher set is usable
SHARE = 2 / 3                        # the share of the acceptance rate of the references a direction keeps being generated at
QUALIFICATION = {
    'usable_set': 'a direction has a usable teacher set with at least %d accepted candidates' % MINIMUM,
    'standing': 'the teacher stands against the reference by the acceptance rate of its candidates against the '
                'acceptance rate of the references on the reviewed teacher_source units of the same waves and '
                'direction: not weaker at or above it, weaker below it',
    'expansion': 'a direction keeps being generated while the acceptance rate of its candidates is at least two '
                 'thirds of the acceptance rate of the references; below that its generation stops and the '
                 'candidates already accepted stay',
    'node': 'K01 passes and the distillation line opens when at least one direction has a usable teacher set; the '
            'receipt names for each direction whether the teacher is not weaker than the reference',
    'registered': 'before the first candidate of the round was read',
}
NAMED = {'same_text': 'copy_of_the_source', 'empty_side': 'empty', 'whitespace_or_control': 'whitespace_or_control',
         'no_han_on_zh_side': 'not_in_the_target_script', 'no_myanmar_on_my_side': 'not_in_the_target_script'}


def key_of(row_id):
    """The key of a candidate on a sheet: the first signs of the name of its file."""
    return common.sha(row_id)[:review.SHORT]


def candidates(directory):
    """The plan of a generation directory and its candidates, each checked against the plan it claims."""
    directory = Path(directory)
    plan = common.read_json(directory / 'plan.json')
    digest = common.sha256_file(directory / 'plan.json')
    found = {}
    for path in sorted(directory.glob('*.json')):
        if path.name == 'plan.json':
            continue
        value = common.read_json(path)
        if path.name != common.sha(value['id']) + '.json' or value['plan_sha256'] != digest \
                or value['text_sha256'] != common.text_sha(value['text']) or value['status'] != 'CANDIDATE_ONLY':
            raise RuntimeError('a candidate that is not what its file says: %s' % path.name)
        found[value['id']] = value
    return plan, digest, found


def rows_of(plan, data_root):
    """The fit rows the plan names, by id, with the D03 rows checked against the snapshot the plan pinned."""
    path = Path(data_root) / 'd03-v2' / 'rows.jsonl'
    if common.sha256_file(path) != plan['inputs']['rows.jsonl']['sha256']:
        raise RuntimeError('changed row snapshot')
    ids = {member['id'] for _, member in members_of(plan)}
    rows = {row['id']: row for row in common.read_jsonl(path) if row['id'] in ids}
    if set(rows) != ids:
        raise RuntimeError('the plan names rows outside the snapshot')
    return rows


def mechanical(candidate, row):
    """The reasons a candidate cannot be accepted, and the flags a reader is shown."""
    source, text = row['source'], candidate['text']
    reasons = []
    if candidate['finish'] != 'eos':
        reasons.append('truncated_at_the_budget' if candidate['finish'] == 'budget' else 'unfinished')
    if not text.strip():
        reasons.append('empty')
    fails, flags = common.pair_checks(source, text, row['direction'])
    reasons += [NAMED[fail] for fail in fails]
    digits = common.digit_multiset(text)
    if digits != common.digit_multiset(row['target']):
        flags.append('digits_differ_from_the_reference')
    if digits != common.digit_multiset(source):
        flags.append('digits_differ_from_the_source')
    return sorted(set(reasons)), sorted(set(flags))


def members_of(plan):
    """Every row of every unit, in the order of the plan: the one row of a teacher_source unit, the two rows of a
    loop group (rerun.py --purpose loop generates a candidate for each)."""
    for unit in plan['units']:
        for member in unit['members']:
            yield unit, member


def sheet(directory, data_root, prefix, per_sheet=16):
    """PREFIX-NN.txt and PREFIX-NN.units.json over the candidates that exist, in the order of the plan."""
    plan, digest, found = candidates(directory)
    rows = rows_of(plan, data_root)
    units, missing = [], []
    for unit, member in members_of(plan):
        candidate = found.get(member['id'])
        if candidate is None:
            missing.append(member['id'])
            continue
        reasons, flags = mechanical(candidate, rows[member['id']])
        units.append({'id': member['id'], 'key': key_of(member['id']), 'direction': member['direction'],
                      'track': member['track'], 'unit_sha256': unit['unit_sha256'], 'text_sha256': candidate['text_sha256'],
                      'tokens': candidate['tokens'], 'cap': candidate['cap'], 'finish': candidate['finish'],
                      'mechanical_reasons': reasons, 'flags': flags})
    if not units:
        raise RuntimeError('no candidate to review')
    made = []
    for n, start in enumerate(range(0, len(units), per_sheet), 1):
        name = '%s-%02d' % (prefix, n)
        lines = []
        for index, unit in enumerate(units[start:start + per_sheet]):
            row = rows[unit['id']]
            notes = unit['mechanical_reasons'] + unit['flags']
            lines += ['=' * 100,
                      '[%03d] teacher | %s | %s | key %s%s' % (index, unit['direction'], unit['track'], unit['key'],
                                                               (' | notes: ' + ', '.join(notes)) if notes else ''),
                      '  SOURCE: %s' % row['source'], '  REF   : %s' % row['target'],
                      '  TEACH : %s' % found[unit['id']]['text']]
        with Path(name + '.txt').open('x', encoding='utf-8') as handle:
            handle.write('\n'.join(lines) + '\n')
        part = units[start:start + per_sheet]
        common.write_new(name + '.units.json', {'purpose': 'teacher', 'plan_sha256': digest,
                                                'candidates': str(Path(directory).resolve()), 'units': part})
        made.append({'sheet': name + '.txt', 'units': len(part)})
    return {'plan_sha256': digest, 'candidates': len(units), 'not_generated_yet': missing, 'sheets': made}


def load_units(paths):
    units, seen = [], set()
    for path in paths:
        side = common.read_json(path)
        if side.get('purpose') != 'teacher':
            raise RuntimeError('not a teacher sheet: %s' % path)
        for unit in side['units']:
            if unit['key'] in seen:
                raise RuntimeError('a candidate is on two sheets: %s' % unit['key'])
            seen.add(unit['key'])
            units.append(unit)
    return units


def failed_checks(verdicts, required):
    return sorted({name for value in verdicts for name, check in value['checks'].items() if check is not True and name in required})


def bind(directory, data_root, units_files, verdict_paths, adjudication_path, out):
    """The teacher set of one plan: every candidate on the sheets with its decision and every reason, written once."""
    directory = Path(directory).resolve()
    plan, digest, found = candidates(directory)
    rows = rows_of(plan, data_root)
    sides = [common.read_json(path) for path in units_files]
    if any(side['plan_sha256'] != digest or Path(side['candidates']) != directory for side in sides):
        raise RuntimeError('the sheets were drawn from another plan')
    units = load_units(units_files)
    on_sheets = {unit['key'] for unit in units}
    votes = {}
    for path in verdict_paths:
        for key, value in review.verdicts(path).items():
            if key not in on_sheets:
                raise RuntimeError('a verdict for a candidate outside the sheets: %s' % key)
            votes.setdefault(key, []).append(value)
    adjudications = review.verdicts(adjudication_path) if adjudication_path else {}
    if set(adjudications) - set(votes):
        raise RuntimeError('an adjudication names a candidate without verdicts')
    required = admission.required('teacher_source')
    entries, disputes = [], []
    for unit in plan_order(plan, units):
        row = rows[unit['id']]
        reasons = list(unit['mechanical_reasons'])
        verdicts = votes.get(unit['key'], [])
        adjudicated = unit['key'] in adjudications
        decision = None
        readers = '; '.join(dict.fromkeys(v['reviewer'].strip() for v in verdicts))
        evidence = ' | '.join(dict.fromkeys(v['evidence'].strip() for v in verdicts))
        if reasons:
            decision = 'REJECT'                                   # the reading is recorded and does not lift the reason
        elif verdicts:
            outcome = review.decide(verdicts, required)
            if outcome is None and adjudicated:                  # only a dispute goes to the adjudication
                outcome = review.decide(verdicts, required, adjudications[unit['key']])
            if outcome is None:
                disputes.append(unit['key'])
            else:
                decision = outcome[0]
                if decision == 'REJECT':
                    failed = failed_checks(verdicts + ([adjudications[unit['key']]] if adjudicated else []), required)
                    reasons.append('semantic:' + (','.join(failed) if failed else 'rejected_on_reading'))
        entries.append(dict(unit, decision=decision, reasons=reasons, reviewers=readers, evidence=evidence,
                            verdicts=len(verdicts), adjudicated=adjudicated,
                            chrfpp_against_reference=round(l02_eval.chrfpp(found[unit['id']]['text'], row['target']), 4)))
    accepted = [entry for entry in entries if entry['decision'] == 'ACCEPT']
    by_direction = {}
    for direction in common.DIRECTIONS:
        part = [entry for entry in entries if entry['direction'] == direction]
        good = [entry for entry in accepted if entry['direction'] == direction]
        mean = lambda values: round(sum(values) / len(values), 4) if values else None  # noqa: E731
        by_direction[direction] = {
            'candidates': len(part), 'accepted': len(good),
            'rejected': sum(entry['decision'] == 'REJECT' for entry in part),
            'undecided': sum(entry['decision'] is None for entry in part),
            'acceptance_rate': round(len(good) / len(part), 4) if part else None,
            'mean_chrfpp_against_reference': mean([entry['chrfpp_against_reference'] for entry in part]),
            'mean_chrfpp_accepted': mean([entry['chrfpp_against_reference'] for entry in good]),
            'rejection_reasons': dict(sorted(Counter(reason for entry in part if entry['decision'] == 'REJECT'
                                                      for reason in entry['reasons']).items()))}
    value = {'node': 'K01', 'part': 'teacher_set', 'status': 'DISPUTES_LEFT' if disputes else 'BOUND',
             'recorded_at': common.now(), 'plan_sha256': digest, 'plan_file': str(directory / 'plan.json'),
             'candidates_directory': str(directory), 'original_model': plan['original_model'],
             'review_sha256': plan['review_sha256'], 'rule': RULE, 'code_sha256': common.code_sha256(CODE),
             'units': len(entries), 'accepted': len(accepted),
             'rejected': sum(entry['decision'] == 'REJECT' for entry in entries),
             'undecided': sum(entry['decision'] is None for entry in entries),
             'disputes_left': disputes, 'by_direction': by_direction, 'rows': entries,
             'qualification': QUALIFICATION,
             'verdict_files': [str(p) for p in verdict_paths],
             'adjudication_file': str(adjudication_path) if adjudication_path else None,
             'training_admitted': False,
             'scope': 'R39_DENSE_R1_K01_TEACHER_SET_FILTERED_CANDIDATES_NOT_A_TRAINING_ADMISSION'}
    return value, common.write_new(out, value)


def plan_order(plan, units):
    """The units on the sheets in the order of the plan; a unit the plan does not name comes last (it is an error later)."""
    by_key = {unit['key']: unit for unit in units}
    ordered = []
    for unit, member in members_of(plan):
        key = key_of(member['id'])
        if key in by_key:
            ordered.append(by_key.pop(key))
    return ordered + list(by_key.values())


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest='command', required=True)
    one = commands.add_parser('sheet')
    one.add_argument('--candidates', required=True, type=Path)
    one.add_argument('--data-root', type=Path, default=admission.ROOT)
    one.add_argument('--out', required=True)
    one.add_argument('--per-sheet', type=int, default=16)
    two = commands.add_parser('bind')
    two.add_argument('--candidates', required=True, type=Path)
    two.add_argument('--data-root', type=Path, default=admission.ROOT)
    two.add_argument('--units', action='append', required=True, type=Path)
    two.add_argument('--verdicts', action='append', default=[], type=Path)
    two.add_argument('--adjudication', type=Path)
    two.add_argument('--out', required=True, type=Path)
    args = cli.parse_args()
    if args.command == 'sheet':
        value = sheet(args.candidates, args.data_root, args.out, args.per_sheet)
    else:
        value, _ = bind(args.candidates, args.data_root, args.units, args.verdicts, args.adjudication, args.out)
        value = {k: value[k] for k in ('status', 'units', 'accepted', 'rejected', 'undecided', 'disputes_left', 'by_direction')}
    print(json.dumps(value, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
