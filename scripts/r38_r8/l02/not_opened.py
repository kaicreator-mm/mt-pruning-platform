"""R38-R8 L02: the opening record. CPU, standard library only.

L02 compares the direct and the recurrent supervision only when two conditions hold (task-dag
run_if `loop`): L01 has confirmed effective gradients and a measurable increment, and B02 has a
layer signal for the window. This script reads the B02 reading and writes what L02 does in this
round: opened, or closed by a condition that fails. A condition that fails is a skip, not a
negative result.

  python -I -B scripts/r38_r8/l02/not_opened.py [--results DIR] [--output DIR] [--code-commit SHA]
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parents[0]) not in sys.path:
    sys.path.insert(0, str(HERE.parents[0]))

import r8_common  # noqa: E402

OPENED, SKIPPED = 'L02_OPENED', 'L02_SKIPPED_NO_LAYER_SIGNAL'
EXPERIMENT = 'r38-r8-l02-opening-20261219'
RULE = ('L02 runs only when L01 confirms effective gradients and a measurable increment and B02 has a layer '
        'signal for the window (task-dag run_if loop)')
WINDOW_LAYERS = (15, 16)


def open_or_not(interventions):
    """Whether B02 gives L02 a layer: a passing cell, at the window or at any layer."""
    passing = interventions.get('passing_cells') or []
    if interventions['status'] != 'B02_FIXED_PREFIX_GAIN_FOUND' or not passing:
        return {'status': SKIPPED, 'reason': 'B02 passed no cell of the fixed prefix: no layer has a repeatable '
                'downstream signal, at the window or elsewhere',
                'b02_status': interventions['status'], 'b02_layers': interventions['layers'],
                'passing_cells': passing, 'window_layers': list(WINDOW_LAYERS)}
    at_window = [cell for cell in passing if any(str(layer) in cell for layer in WINDOW_LAYERS)]
    return {'status': OPENED, 'reason': 'B02 passes %s' % passing, 'b02_status': interventions['status'],
            'b02_layers': interventions['layers'], 'passing_cells': passing, 'cells_at_the_window': at_window,
            'window_layers': list(WINDOW_LAYERS),
            'note': 'L01 must still confirm effective gradients and a measurable increment before anything is trained'}


def experience_record(record, code_commit):
    failed = record['checks_failed']
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': 'B02 gives the window W15_16 a layer signal, so that the supervision of L02 can be compared',
        'historical_basis': RULE,
        'code_commit': code_commit,
        'model_identity': 'none loaded; no model is trained in L02 in this round',
        'data_identity': 'the B02 reading %s over the cal rows of the A02 assignment %s' % (
            record['b02_sha256'][:16], record['splits_sha256']),
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': 'none',
        'actual_generation': 'none',
        'positive_findings': record['positive_findings'] if not failed else ['checks not passed: %s' % failed],
        'negative_findings': record['negative_findings'] + (['checks not passed: %s' % failed] if failed else []),
        'root_cause': record['root_cause'],
        'remaining_uncertainty': 'a skip by rule is not a test of the supervision of L02: whether state supervision '
                                 'helps at W15_16 is not measured in this round',
        'resource_usage': 'CPU only, standard library, under a second; no GPU, no lease',
        'reuse_value': 'the record names the B02 reading by sha256; a later round with a layer signal starts there',
        'next_action': record['next_action'],
        'scope': 'R38_R8_CONDITIONAL_SKIP_NOT_A_NEGATIVE_RESULT'}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--results', default=str(r8_common.RESULTS))
    parser.add_argument('--output', default=None)
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    results = Path(args.results)
    raw = (results / 'B02/interventions.json').read_bytes()
    interventions = json.loads(raw)
    record = open_or_not(interventions)
    checks = [{'name': 'b02_checks_passed', 'ok': not interventions['checks_failed'],
               'detail': 'the B02 reading passed its identity checks'}]
    failed = [c['name'] for c in checks if not c['ok']]
    if record['status'] == SKIPPED:
        positive = ['the opening rule was applied to a complete B02 reading']
        negative = ['B02 %s: %s' % (record['b02_status'], record['reason'])]
        root = 'B02 is an empty set: the oracle of no single layer gives a repeatable downstream gain, so the '
        'window has no layer signal to align a loop to'
        action = ('L02 does not run in this round whatever L01 finds; the comparison of the direct and the '
                  'recurrent supervision waits for a round with a layer signal')
    else:
        positive = ['B02 passes %s' % record['passing_cells']]
        negative = []
        root, action = 'not a failure', 'L01 confirms its gradients, then L02 trains under the full development gate'
    record.update({'schema': 'R38-R8-L02-OPENING-v1', 'node': 'L02', 'rule': RULE,
                   'written_at_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                   'code_commit': args.code_commit, 'b02_sha256': r8_common.sha256_bytes(raw),
                   'splits_sha256': json.loads((results / 'B02/selection.json').read_bytes())['splits_sha256'],
                   'checks': checks, 'checks_failed': failed, 'positive_findings': positive,
                   'negative_findings': negative, 'root_cause': root, 'next_action': action,
                   'promotion_eligible': False})
    out = Path(args.output or results / 'L02')
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'candidate.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(record, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    r8_common.write_experience(out / 'experience' / (EXPERIMENT + '.yaml'), experience_record(record, args.code_commit))
    print(json.dumps({'status': record['status'], 'checks_failed': failed}, indent=1))
    return 0 if not failed else 1


if __name__ == '__main__':
    raise SystemExit(main())
