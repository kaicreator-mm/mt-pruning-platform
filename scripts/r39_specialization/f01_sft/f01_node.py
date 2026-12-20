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
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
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
    return bool(rows) and all(v['new_major'] <= 1 for v in rows)


def passes_full(table):
    rows = [v for v in table.values() if v.get('rows')]
    if not rows:
        return False
    repaired = sum(v['repaired'] for v in rows)
    broken = sum(v['broken'] for v in rows)
    return all(v['new_major'] == 0 for v in rows) and all(
        v['candidate']['correct'] >= v['base']['correct'] for v in rows) and repaired - broken >= 1


def decide(gate, marks):
    """(status, screen, full): a set has passed only when both its steps were read and passed."""
    mechanical = gate['mechanical']
    classes = semantic(marks)
    screen = mechanical['screen_64'] and bool(classes and classes.get('screen') and passes(classes['screen']))
    if not screen:
        return 'COMPLETE_NEGATIVE', screen, False
    full = mechanical['full_dev192'] and bool(classes and classes.get('all') and passes_full(classes['all']))
    return ('PASS' if full else 'COMPLETE_NEGATIVE'), screen, full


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


def candidate(run_dir, train_dir, marks_path=None, node=NODE):
    """What one candidate did: its training, its run on dev192, its gate and, where read, the classes."""
    train = common.read_json(Path(train_dir) / 'train_receipt.json')
    run = common.read_json(Path(run_dir) / 'worker_receipt.json')
    gate = common.read_json(Path(run_dir) / 'gate.json')
    plan = common.read_json(common.RESULTS / node / train['plan']['file'])
    marks_file = Path(marks_path) if marks_path else None
    marks = common.read_json(marks_file) if marks_file and marks_file.is_file() else []
    if any(len(m['key']) != 64 for m in marks):
        raise RuntimeError('a mark does not name a row by the sha256 of its record')
    status, screen, full = decide(gate, marks)
    return {
        'name': Path(run_dir).name, 'status': status, 'screen_passed': screen, 'full_dev192_passed': full,
        'plan': {'file': train['plan']['file'], 'sha256': train['plan']['sha256'],
                 'gate': plan.get('gate') if 'gate' in plan else plan['development_gate'],    # E02 names it so
                 'selection': plan['selection'], 'registered_after': plan.get('registered_after')},
        'training': {k: train[k] for k in TRAINING},
        'candidate_run': {'records': run['records'], 'tables': run['tables'], 'speed': run['speed'], 'adapter': run['adapter'],
                          'budget_sha256': run['budget']['sha256'], 'decoding': run['decoding']},
        'gate': {'mechanical': gate['mechanical'], 'steps': steps(gate, marks), 'failed_readings': gate.get('failed_readings'),
                 'sets': gate['sets'], 'bootstrap': gate['bootstrap'], 'base': gate.get('base'), 'candidate': gate.get('candidate'),
                 'pairing': gate.get('pairing')},
        'semantic': {'marks_file': marks_file.name if marks else None, 'sha256': common.sha256_file(marks_file) if marks else None,
                     'sets': semantic(marks), 'read': bool(marks)},
    }


def run(runs, trains, marks=(), out_name='receipt.json', node=NODE, capacity=CAPACITY,
        runs_without_candidate=RUNS_WITHOUT_A_CANDIDATE, code=CODE):
    """The receipt over every candidate in the order tried; the first that passed is the usable start.
    F02 writes its receipt with the 7B and its own runs that produced no candidate."""
    if len(runs) != len(trains):
        raise RuntimeError('%d runs against %d training directories' % (len(runs), len(trains)))
    written = dict(item.split('=', 1) for item in marks)
    results = [candidate(run_dir, train_dir, written.get(Path(run_dir).name), node) for run_dir, train_dir in zip(runs, trains)]
    chosen = next((c for c in results if c['status'] == 'PASS'), None)
    unread = [c['name'] for c in results if not c['semantic']['read']]
    value = {
        'node': node, 'title': common.node(node)['title'], 'status': 'PASS' if chosen else 'COMPLETE_NEGATIVE',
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
