"""R38-R8 Q01: the independent research evaluation. CPU, standard library only.

Q01 locks one candidate and its hash and evaluates it on a new, sealed independent research set
against S0 and T0. Before any generation it needs two things, and this script reads both: a
candidate that X01 passed on, and an independent set that was sealed. When either is missing the
node is BLOCKED. A missing precondition is neither a negative result nor a pass, and no
threshold moves: the record names the blocked upstream and the recovery condition.

  python -I -B scripts/r38_r8/q01/independent.py [--results DIR] [--output DIR] [--code-commit SHA]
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

NODE = 'Q01'
BLOCKED, READY = 'Q01_BLOCKED', 'Q01_CANDIDATE_AND_SET_PRESENT'
PASSED_ON = 'X01_CANDIDATE_PASSED_ON'
EXPERIMENT = 'r38-r8-q01-independent-20261219'
RULE = ('lock one candidate and its hash first, then evaluate on a new independent research set that was '
        'not exposed and is allowed for the purpose, paired with S0 and T0; report intervals in both directions, '
        'facts, severe errors and retention; beating S0 and reaching K128 are separate verdicts; without qualified '
        'independent data the node is recorded BLOCKED (task-dag Q01)')


def preconditions(selection, baseline, evaluation):
    """The two preconditions of Q01, each with its state and where the state is written."""
    selected = selection.get('selected') or {}
    candidate = {'met': selection.get('status') == PASSED_ON and bool(selected.get('candidate_sha256')),
                 'x01_status': selection.get('status'), 'x01_reason': selection.get('reason'),
                 'candidate': selected or None,
                 'evidence': 'X01 selection.json'}
    assets = [item for item in baseline['branch_assets']['Q'] if 'independent research set' in item.get('asset', '')]
    independent = evaluation.get('independent_set', {})
    sealed = {'met': independent.get('status') not in (None, 'NOT_SEALED_AT_A03')
              and bool(assets) and not assets[0]['state'].startswith('NOT_SEALED'),
              'a03_status': independent.get('status'), 'r00_state': [item['state'] for item in assets],
              'requirement': independent.get('requirement'), 'prohibited_sources': independent.get('prohibited_sources'),
              'candidate_pool': independent.get('candidate_pool'),
              'evidence': 'A03 evaluation.json independent_set; R00 baseline.json branch_assets Q'}
    return {'candidate_passed_on_by_x01': candidate, 'independent_set_sealed': sealed}


RECOVERY = {
    'candidate_passed_on_by_x01': 'a node of the round hands over a candidate that passed the development gate '
                                   'R7-GATE-v1 and X01 passes it on',
    'independent_set_sealed': 'the identity list of a new research set is committed with its sha256 before the '
                              'first generation, after the exposure scan and the isolation check of A03'}


def decide(selection, baseline, evaluation):
    """BLOCKED while a precondition is missing; READY only when both hold (the evaluation itself is not here)."""
    state = preconditions(selection, baseline, evaluation)
    missing = [name for name, item in state.items() if not item['met']]
    record = {'schema': 'R38-R8-Q01-INDEPENDENT-v1', 'node': NODE, 'rule': RULE, 'preconditions': state,
              'x01_status': selection.get('status'), 'promotion_eligible': False, 'generations': 0}
    if missing:
        return dict(record, status=BLOCKED, missing=missing,
                    blocked_upstream=[name for name in missing if name.startswith('candidate')],
                    technical_block=[name for name in missing if name.startswith('independent')],
                    recovery_condition={name: RECOVERY[name] for name in missing},
                    reason='; '.join('%s is missing' % name for name in missing),
                    verdict={'beats_S0': 'NOT_MEASURED', 'reaches_K128': 'NOT_MEASURED', 'intervals': 'NOT_MEASURED',
                             'retention': 'NOT_MEASURED'})
    return dict(record, status=READY, missing=[], reason='both preconditions hold; the evaluation is work of its own')


def experience_record(result, code_commit):
    blocked = result['status'] == BLOCKED
    state = result['preconditions']
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': 'a candidate of the round can be judged on a new independent research set against S0 and T0',
        'historical_basis': RULE,
        'code_commit': code_commit,
        'model_identity': 'none loaded; no candidate exists to lock (%s)' % state['candidate_passed_on_by_x01']['x01_status'],
        'data_identity': 'no row read; the independent set is %s' % state['independent_set_sealed']['a03_status'],
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': 'none',
        'actual_generation': 'none',
        'positive_findings': ['the two preconditions were read from the records before any generation: X01 %s; the '
                              'independent set %s' % (state['candidate_passed_on_by_x01']['x01_status'],
                                                      state['independent_set_sealed']['a03_status'])]
                               + ([] if blocked else ['a candidate and a sealed set are present']),
        'negative_findings': ['BLOCKED: %s' % result['reason']] if blocked else [
            'no generation ran here: the paired evaluation on the sealed set is work of its own'],
        'root_cause': result['reason'] if blocked else 'not a failure',
        'remaining_uncertainty': 'a block is not a verdict: whether any candidate of the round beats S0 or reaches '
                                 'K128 on independent data is not measured',
        'resource_usage': 'CPU only, standard library, under a second; no GPU, no lease',
        'reuse_value': 'the preconditions and the recovery conditions of Q01 are written with their evidence',
        'next_action': '; '.join(result['recovery_condition'].values()) if blocked else
                       'lock the candidate hash and run the paired evaluation on the sealed set',
        'scope': 'R38_R8_BLOCKED_MISSING_PRECONDITION_NOT_A_NEGATIVE_RESULT' if blocked else 'R38_R8_INDEPENDENT'}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--results', default=str(r8_common.RESULTS))
    parser.add_argument('--output', default=None)
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    results = Path(args.results)
    paths = {'selection': results / 'X01' / 'selection.json', 'baseline': results / 'R00' / 'baseline.json',
             'evaluation': results / 'A03' / 'evaluation.json'}
    for path in paths.values():
        if not path.is_file():
            raise SystemExit('not terminal: %s is missing' % path)
    loaded = {name: json.loads(path.read_bytes()) for name, path in paths.items()}
    result = decide(**loaded)
    result.update(written_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                  code_commit=args.code_commit,
                  records_sha256={name: r8_common.sha256_file(path) for name, path in paths.items()})
    out = Path(args.output or results / NODE)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'independent.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(result, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    r8_common.write_experience(out / 'experience' / (EXPERIMENT + '.yaml'), experience_record(result, args.code_commit))
    print(json.dumps({'status': result['status'], 'missing': result['missing']}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
