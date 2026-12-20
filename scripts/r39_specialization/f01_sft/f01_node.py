"""F01: the receipt of the node from the plan, the training receipt, the candidate run and the gate.
Torch-free.

  python -I -B scripts/r39_specialization/f01_sft/f01_node.py --run TRAIN_DIR --candidate RUN_DIR

The gate has two steps. The mechanical one is in gate.json (f01_gate.py). The semantic one reads the
classes an author gave the SCREEN-64 pairs (screen-marks.json, by row hash, with no text): correct,
minor and major as R7 defined them. A candidate is admitted to the full panel only when the screen
set passes both steps; it is a new candidate only when dev192 passes both. A candidate that is not
admitted leaves the original 1.8B as the usable start of this capacity.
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
MARKS = common.RESULTS / NODE / 'screen-marks.json'


def counts(marks):
    """The classes of the two arms over marked rows, and the rows that changed class against the base."""
    out = {arm: {c: sum(m[arm] == c for m in marks) for c in CLASSES} for arm in ('base', 'candidate')}
    out['rows'] = len(marks)
    out['new_major'] = sum(RANK[m['candidate']] > RANK[m['base']] and m['candidate'] == 'major' for m in marks)
    out['repaired'] = sum(RANK[m['candidate']] < RANK[m['base']] for m in marks)
    out['broken'] = sum(RANK[m['candidate']] > RANK[m['base']] for m in marks)
    out['net_repairs'] = out['repaired'] - out['broken']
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
    mechanical = gate['mechanical']
    classes = semantic(marks)
    screen = mechanical['screen_64'] and bool(classes and classes.get('screen') and passes(classes['screen']))
    if not screen:
        return 'COMPLETE_NEGATIVE', screen, False
    full = mechanical['full_dev192'] and bool(classes and classes.get('all') and passes_full(classes['all']))
    return ('PASS' if full else 'COMPLETE_NEGATIVE'), screen, full


def run(train_dir, candidate_dir, out_name='receipt.json', marks_path=None):
    train = common.read_json(Path(train_dir) / 'train_receipt.json')
    run = common.read_json(Path(candidate_dir) / 'worker_receipt.json')
    gate = common.read_json(Path(candidate_dir) / 'gate.json')
    plan = common.read_json(common.RESULTS / NODE / train['plan']['file'])
    marks_file = Path(marks_path) if marks_path else MARKS
    marks = common.read_json(marks_file) if marks_file.is_file() else []
    if marks and any(len(m['key']) != 64 for m in marks):
        raise RuntimeError('a mark does not name a row by the sha256 of its record')
    status, screen, full = decide(gate, marks)
    tables = gate['sets']
    value = {
        'node': NODE, 'title': common.node(NODE)['title'], 'status': status,
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(['f01_sft/f01_plan.py', 'f01_sft/f01_train.py', 'f01_sft/f01_gate.py', 'f01_sft/f01_node.py']),
        'host': common.host_facts(),
        'plan': {'file': train['plan']['file'], 'sha256': train['plan']['sha256'], 'gate': plan['gate']},
        'training': {k: train[k] for k in ('arm', 'recipe', 'modules_wrapped', 'trainable_parameters', 'data', 'training_quality',
                                           'cal_readings', 'selected', 'off', 'reload', 'checks', 'actual_training_updates',
                                           'actual_training_tokens', 'wall_seconds', 'environment')},
        'candidate_run': {'records': run['records'], 'tables': run['tables'], 'speed': run['speed'], 'adapter': run['adapter'],
                          'budget_sha256': run['budget']['sha256'], 'decoding': run['decoding']},
        'gate': {'mechanical': gate['mechanical'], 'sets': tables, 'bootstrap': gate['bootstrap'],
                 'base': gate.get('base'), 'candidate': gate.get('candidate')},
        'semantic': {'marks_file': marks_file.name if marks else None,
                     'sha256': common.sha256_file(marks_file) if marks else None, 'sets': semantic(marks),
                     'read': bool(marks)},
        'screen_passed': screen, 'full_dev192_passed': full,
        'usable_start': {'model': 'Hy-MT3-1.8B', 'adapter': run['adapter'] if status == 'PASS' else None,
                         'meaning': 'the fine-tuned adapters on the HF weights' if status == 'PASS' else 'the original 1.8B: '
                                    'the candidate did not pass the development gate and is kept as evidence only'},
        'usable18': True,
        'new_candidate': status == 'PASS',
        'earlier_attempts': ['plan-attention.json: the first registered plan ran out of memory on the logits of its '
                             'first steps (16 rows of up to 1024 tokens in one forward); no checkpoint was written'],
        'not_proven': [
            'anything as an independent qualification: dev192 is exposed development and SCREEN-64 is inside it',
            'the classes where no authored marks exist',
            'the cal cross-entropy of a model that writes better translations: it selects a checkpoint and nothing else',
        ],
        'scope': 'R39_DENSE_R1_F01_SFT_DEVELOPMENT_GATE_NOT_AN_INDEPENDENT_QUALIFICATION',
    }
    return value, common.write_new(common.RESULTS / NODE / out_name, value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--out', default='receipt.json')
    parser.add_argument('--marks', default=None)
    args = parser.parse_args()
    value, digest = run(args.run, args.candidate, args.out, args.marks)
    print(json.dumps({'node': NODE, 'status': value['status'], 'screen': value['screen_passed'], 'full': value['full_dev192_passed'],
                      'mechanical': value['gate']['mechanical'], 'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
