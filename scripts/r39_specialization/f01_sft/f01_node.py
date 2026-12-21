"""F01: the receipt of the node from the plans, the training receipts, the candidate runs and the gates.
Torch-free.

  python -I -B scripts/r39_specialization/f01_sft/f01_node.py --run RUN_DIR ... --train TRAIN_DIR ... [--marks NAME=FILE ...]

Each candidate is one trained adapter set and its run on dev192 beside the base of P01, paired row by
row by f01_gate.py. The gate has two steps. The mechanical one is in gate.json. The semantic one reads
the classes an author gave the pairs (a marks file by row hash, with no text): correct, minor and major
as R7 defined them. A candidate is admitted past the screen set only when that set passes both steps,
and is a new candidate only when dev192 passes both. The first candidate that passes is the usable
start of this capacity; when none does, the original 1.8B stays the usable start and every candidate
is kept as evidence.
"""
import argparse
import re
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import f01_gate  # noqa: E402
import p01_budget  # noqa: E402

NODE = 'F01'
CLASSES = ('correct', 'minor', 'major')
RANK = {'correct': 0, 'minor': 1, 'major': 2}
FLUENCY = ('natural', 'awkward', 'broken')
CODE = ['f01_sft/f01_plan.py', 'f01_sft/f01_train.py', 'f01_sft/f01_gate.py', 'f01_sft/f01_read.py', 'f01_sft/f01_node.py']
TRAINING = ('arm', 'recipe', 'modules_wrapped', 'trainable_parameters', 'data', 'training_quality', 'cal_readings',
            'selected', 'off', 'reload', 'checks', 'actual_training_updates', 'actual_training_tokens', 'wall_seconds',
            'environment')
CAPACITY = {'name': 'Hy-MT3-1.8B', 'arm': 'hf18-fp16', 'meaning': 'Hy-MT3-1.8B HF weights in float16',
            'usable_key': 'usable18'}
RUNS_WITHOUT_A_CANDIDATE = [
    'plan-attention.json: the first registered plan ran out of memory on the logits of its first steps (16 rows of up '
    'to 1024 tokens in one forward); no checkpoint was written',
]


def counts(marks):
    """The classes of the two arms over marked rows, and the rows that changed class against the base."""
    out = {arm: {c: sum(m[arm] == c for m in marks) for c in CLASSES} for arm in ('base', 'candidate')}
    out['rows'] = len(marks)
    out['new_major'] = sum(RANK[m['candidate']] > RANK[m['base']] and m['candidate'] == 'major' for m in marks)
    out['repaired'] = sum(RANK[m['candidate']] < RANK[m['base']] for m in marks)
    out['broken'] = sum(RANK[m['candidate']] > RANK[m['base']] for m in marks)
    out['net_repairs'] = out['repaired'] - out['broken']
    if any('base_fluency' in m for m in marks):
        out['fluency'] = {arm: {f: sum(m.get(arm + '_fluency') == f for m in marks) for f in FLUENCY} for arm in ('base', 'candidate')}
    return out


def semantic(marks):
    """The semantic step on the sets the marks cover: the SCREEN-64 rows and every marked row, by direction."""
    if not marks:
        return None
    return {name: {d: counts([m for m in chosen if m['direction'] == d]) for d in common.DIRECTIONS
                   if any(m['direction'] == d for m in chosen)}
            for name, chosen in (('screen', [m for m in marks if m['screen']]), ('all', marks))}


def passes(table):
    rows = [v for v in table.values() if v.get('rows')]
    return len(rows) == 2 and sum(v['new_major'] for v in rows) <= 1


def passes_full(table):
    rows = [v for v in table.values() if v.get('rows')]
    if len(rows) != 2:
        return False
    repaired = sum(v['repaired'] for v in rows)
    broken = sum(v['broken'] for v in rows)
    return all(v['new_major'] == 0 for v in rows) and all(
        v['candidate']['correct'] >= v['base']['correct'] for v in rows) and repaired - broken >= 1


def panel_index(records):
    index = {}
    for row in records:
        key = row['key']
        if (not re.fullmatch('[0-9a-f]{64}', key) or key in index
                or row['direction'] not in common.DIRECTIONS or type(row['screen']) is not bool):
            raise RuntimeError('invalid dev record identity')
        index[key] = (row['direction'], row['screen'])
    for d in common.DIRECTIONS:
        members = [screen for direction, screen in index.values() if direction == d]
        if len(members) != 96 or sum(members) != 32:
            raise RuntimeError('expected 32 SCREEN and 96 full rows in each direction')
    return index


def decide(gate, marks, records=None):
    mechanical = gate['mechanical']
    if any(type(mechanical.get(k)) is not bool for k in ('screen_64', 'full_dev192')):
        return 'BLOCKED', False, False
    if not all(mechanical[k] for k in ('screen_64', 'full_dev192')):
        return 'COMPLETE_NEGATIVE', False, False
    if not marks or records is None:
        return 'BLOCKED', False, False
    try:
        if panel_index(marks) != panel_index(records) or any(
                row[arm] not in CLASSES for row in marks for arm in ('base', 'candidate')):
            return 'BLOCKED', False, False
    except (RuntimeError, KeyError, TypeError):
        return 'BLOCKED', False, False
    classes = semantic(marks)
    screen = passes(classes['screen'])
    full = screen and passes_full(classes['all'])
    return ('PASS' if full else 'COMPLETE_NEGATIVE'), screen, full


def evidence(run_dir, node, train, plan, run, gate, marks_file, variant):
    """Recompute the gate on the exact two outputs before accepting marks."""
    base_path = Path(plan['base']['baseline_records'])
    candidate_path = Path(run_dir) / 'records.json'
    plan_path = common.RESULTS / (train.get('plan_node') or node) / train['plan']['file']
    before = common.sha256_file(base_path)
    after = common.sha256_file(candidate_path)
    if (common.sha256_file(plan_path) != train['plan']['sha256']
            or before != plan['base']['baseline_records_sha256'] or before != gate['base']['sha256']
            or after != run['records']['sha256'] or after != gate['candidate']['sha256']
            or run['budget']['sha256'] != plan['base']['baseline_budget_sha256']
            or run['arm'] != plan['base']['arm'] or run['status'] != 'RUN_COMPLETE'
            or run.get('variant') != ('e02-' + variant if node == 'E02' else 'candidate')):
        raise RuntimeError('mismatched plan, worker or paired record hashes')
    base, rows = map(f01_gate.records, (base_path, candidate_path))
    if panel_index(base) != panel_index(rows):
        raise RuntimeError('dev panel mismatch')
    replay = f01_gate.gate(base, rows, node == 'E02' and variant == 'hint',
                           data_root='/home/cc/.cache/mt-pruning/r39-r1-data')
    if any(replay[k] != gate.get(k) for k in replay):
        raise RuntimeError('gate replay mismatch')
    marks = []
    if marks_file:
        envelope = common.read_json(marks_file)
        if (not isinstance(envelope, dict) or envelope.get('base_sha256') != before
                or envelope.get('candidate_sha256') != after
                or envelope.get('marks_sha256') != common.sha(common.canonical(envelope['marks']))):
            raise RuntimeError('marks are not bound to this pair')
        marks = envelope['marks']
        if panel_index(marks) != panel_index(base) or any(
                row[arm] not in CLASSES for row in marks for arm in ('base', 'candidate')):
            raise RuntimeError('invalid marks or panel')
    return base, marks


def steps(gate, marks):
    """The four readings of the gate of one candidate; None where a step was not read."""
    classes = semantic(marks)
    return {'screen_mechanical': gate['mechanical']['screen_64'],
            'screen_semantic': None if not (classes and classes.get('screen')) else passes(classes['screen']),
            'full_mechanical': gate['mechanical']['full_dev192'],
            'full_semantic': None if not (classes and classes.get('all')) else passes_full(classes['all'])}


def separate(results):
    """What F02 reads on its own for every candidate: truncation, severe errors and naturalness, by direction."""
    out = []
    for c in results:
        sets = c['gate']['sets'].get('all') or {}
        classes = (c['semantic']['sets'] or {}).get('all') or {}
        out.append({
            'name': c['name'],
            'truncation': {d: {'rows': t['rows'],
                               'at_the_budget': {'base': t['base']['hit_the_budget'], 'candidate': t['candidate']['hit_the_budget']},
                               'within_a_tenth': {'base': t['base'].get('within_a_tenth_of_the_budget'),
                                                  'candidate': t['candidate'].get('within_a_tenth_of_the_budget')}}
                           for d, t in sets.items()},
            'severe_errors': {d: {'base': t['base']['major'], 'candidate': t['candidate']['major'], 'new_major': t['new_major']}
                              for d, t in classes.items()} or None,
            'naturalness': {d: t['fluency'] for d, t in classes.items() if 'fluency' in t} or None,
        })
    return out


def candidate(run_dir, train_dir, marks_path=None, node=NODE, variant=None, plan_node=None):
    """What one candidate did: its training, its run on dev192, its gate and, where read, the classes.
    `plan_node` is the node whose results hold the plan of the training: a control trained by another node (the
    reference arm K02D trained, read by K02A to K02E) is read under the plan it was trained with."""
    train = dict(common.read_json(Path(train_dir) / 'train_receipt.json'), plan_node=plan_node or node)
    run = common.read_json(Path(run_dir) / 'worker_receipt.json')
    gate = common.read_json(Path(run_dir) / 'gate.json')
    plan = common.read_json(common.RESULTS / (plan_node or node) / train['plan']['file'])
    marks_file = Path(marks_path) if marks_path else None
    panel, marks = evidence(run_dir, node, train, plan, run, gate, marks_file, variant)
    status, screen, full = decide(gate, marks, panel)
    return {
        'name': Path(run_dir).name, 'status': status, 'screen_passed': screen, 'full_dev192_passed': full,
        'plan': {'file': train['plan']['file'], 'sha256': train['plan']['sha256'],
                 'gate': plan.get('gate') if 'gate' in plan else plan['development_gate'],    # E02 names it so
                 'selection': plan['selection'], 'registered_after': plan.get('registered_after')},
        'training': {k: train[k] for k in TRAINING},
        'candidate_run': {'records': run['records'], 'tables': run['tables'], 'speed': run['speed'], 'adapter': run['adapter'],
                          'budget_sha256': run['budget']['sha256'], 'decoding': run['decoding']},
        'gate': {'gate_sha256': common.sha256_file(Path(run_dir) / 'gate.json'), 'mechanical': gate['mechanical'], 'steps': steps(gate, marks), 'failed_readings': gate.get('failed_readings'),
                 'sets': gate['sets'], 'bootstrap': gate['bootstrap'], 'base': gate.get('base'), 'candidate': gate.get('candidate'),
                 'pairing': gate.get('pairing')},
        'semantic': {'marks_file': marks_file.name if marks else None, 'sha256': common.sha256_file(marks_file) if marks else None,
                     'sets': semantic(marks), 'read': bool(marks)},
    }


def run(runs, trains, marks=(), out_name='receipt.json', node=NODE, capacity=CAPACITY,
        runs_without_candidate=RUNS_WITHOUT_A_CANDIDATE, code=CODE):
    """The receipt over every candidate in the order tried; the first that passed is the usable start.
    F02 writes its receipt with the 7B and its own runs that produced no candidate."""
    if not runs or len(runs) != len(trains):
        raise RuntimeError('%d runs against %d training directories' % (len(runs), len(trains)))
    written = dict(item.split('=', 1) for item in marks)
    results = [candidate(run_dir, train_dir, written.get(Path(run_dir).name), node) for run_dir, train_dir in zip(runs, trains)]
    chosen = next((c for c in results if c['status'] == 'PASS'), None)
    unread = [c['name'] for c in results if not c['semantic']['read']]
    value = {
        'node': node, 'title': common.node(node)['title'], 'status': 'PASS' if chosen else
        'BLOCKED' if any(c['status'] == 'BLOCKED' for c in results) else 'COMPLETE_NEGATIVE',
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(code),
        'host': common.host_facts(),
        'base': {'arm': capacity['arm'], 'meaning': capacity['meaning'] + ', the baseline of P01', 'records': results[0]['gate']['base']},
        'candidates': results,
        'usable_start': {'model': capacity['name'], 'candidate': chosen['name'] if chosen else None,
                         'adapter': chosen['candidate_run']['adapter'] if chosen else None,
                         'meaning': ('the adapters of %s on the HF weights' % chosen['name']) if chosen else
                                    'the original %s: no candidate passed the development gate; the candidates are kept '
                                    'as evidence only' % capacity['name']},
        capacity['usable_key']: True,
        'new_candidate': bool(chosen),
        'runs_without_a_candidate': runs_without_candidate,
        'readings': separate(results),
        'not_proven': [
            'anything as an independent qualification: dev192 is exposed development and SCREEN-64 is inside it',
        ] + ['%s: its classes were not read, so its screen step is not complete' % name for name in unread] + [
            'that the classes read here would be the classes of an author independent of the builder',
            'the cal cross-entropy of a model that writes better translations: it selects a checkpoint and nothing else',
        ],
        'scope': 'R39_DENSE_R1_%s_SFT_DEVELOPMENT_GATE_NOT_AN_INDEPENDENT_QUALIFICATION' % node,
    }
    return value, common.write_new(common.RESULTS / node / out_name, value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', nargs='+', action='extend', required=True,
                        help='the candidate run directories, in the order tried; the option may be repeated')
    parser.add_argument('--train', nargs='+', action='extend', required=True,
                        help='their training directories, in the same order; the option may be repeated')
    parser.add_argument('--marks', nargs='*', default=[], help='NAME=FILE: the classes an author wrote for a candidate')
    parser.add_argument('--out', default='receipt.json')
    args = parser.parse_args()
    value, digest = run(args.run, args.train, args.marks, args.out, NODE, CAPACITY, RUNS_WITHOUT_A_CANDIDATE, CODE)
    print(json.dumps({'node': NODE, 'status': value['status'], 'usable_start': value['usable_start']['candidate'],
                      'candidates': [{'name': c['name'], 'status': c['status'], 'steps': c['gate']['steps']} for c in value['candidates']],
                      'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
