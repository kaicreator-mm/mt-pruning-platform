"""R38-R8 Q02: the native deployment measurement. CPU, standard library only.

Q02 measures the exact candidate that passed Q01 on the native path: quality in both directions,
total bytes, physical experts, VRAM, generation throughput and prompt processing against Fusion,
and reloadability. Its upstream nodes are Q01 and P02. This script reads both: while Q01 passes
no candidate, Q02 is skipped by condition with the blocked upstream and the recovery condition.
The gates are listed as not evaluated; P02 says what the native interface measured without a
candidate. Nothing here is a pass of the gates.

  python -I -B scripts/r38_r8/q02/native.py [--results DIR] [--output DIR] [--code-commit SHA]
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

NODE = 'Q02'
SKIPPED, READY = 'Q02_SKIPPED_NO_CANDIDATE', 'Q02_CANDIDATE_PRESENT'
EXPERIMENT = 'r38-r8-q02-native-20261219'
RULE = ('verify the native model, the quantized merge, the cache and the resources of the exact candidate that '
        'passed Q01; when the export changes the behaviour, the qualification that depends on it is done again; '
        'check native quality in both directions, total bytes, physical experts, VRAM, TG, PP and reloadability, '
        'and name the product conditions still missing (task-dag Q02)')


def gates(baseline):
    """The deployment gates of R00, each marked as not evaluated."""
    rule = baseline['evaluation_gates']['Q02']
    return {
        'total_bytes': {'max': rule['delivery_bytes_max'], 'evaluated': False},
        'physical_experts_per_layer': {'max': rule['physical_experts_per_layer_max'], 'evaluated': False},
        'vram': {'max_gib': rule['vram_max_gib'], 'evaluated': False},
        'generation_throughput_over_fusion': {'min': rule['throughput_ratio_to_fusion_min'], 'evaluated': False},
        'prompt_processing_over_fusion': {'max': rule['prompt_processing_ratio_to_fusion_max'], 'evaluated': False},
        'native_quality_both_directions': {'evaluated': False},
        'reloadability': {'evaluated': False},
        'rule': rule['rule']}


def decide(independent, compatibility, baseline):
    """Skipped while Q01 passes no candidate; ready only with one (the measurement is not here)."""
    record = {'schema': 'R38-R8-Q02-NATIVE-v1', 'node': NODE, 'rule': RULE, 'gates': gates(baseline),
              'q01_status': independent.get('status'), 'p02_status': compatibility.get('status'),
              'p02_qualification_granted': compatibility.get('qualification_granted'),
              'p02_modules': sorted((compatibility.get('modules') or {})), 'promotion_eligible': False,
              'measurements': 0}
    if independent.get('status') != 'Q01_CANDIDATE_AND_SET_PRESENT' or independent.get('verdict', {}).get('beats_S0') in (
            None, 'NOT_MEASURED'):
        return dict(record, status=SKIPPED,
                    direct_cause='Q01 hands over no candidate that passed the independent evaluation (%s)'
                                 % independent.get('status'),
                    blocked_upstream='Q01: %s' % independent.get('reason'),
                    recovery_condition='a candidate that passes the development gate and the independent '
                                       'evaluation of Q01, with its hash locked',
                    reason='there is no candidate to measure: every gate stays not evaluated')
    return dict(record, status=READY, reason='a candidate passed Q01; the native measurement is work of its own')


def experience_record(result, code_commit):
    skipped = result['status'] == SKIPPED
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': 'the candidate that passed Q01 fits the native deployment gates',
        'historical_basis': RULE,
        'code_commit': code_commit,
        'model_identity': 'none loaded; the retained K64 with B01@128 is not re-decided in R8',
        'data_identity': 'no row read',
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': 'none',
        'actual_generation': 'none',
        'positive_findings': ['the gates of R00 are listed with their limits and marked not evaluated; P02 is %s '
                              'with qualification granted: %s' % (result['p02_status'],
                                                                  result['p02_qualification_granted'])],
        'negative_findings': ['SKIPPED: %s' % result.get('direct_cause', result['reason'])] if skipped else [],
        'root_cause': result.get('direct_cause', result['reason']) if skipped else 'not a failure',
        'remaining_uncertainty': 'the native cost of a candidate of this round is not measured; the interface of '
                                 'P01 was measured with probe weights only',
        'resource_usage': 'CPU only, standard library, under a second; no GPU, no lease',
        'reuse_value': 'the gates, their limits and the recovery condition are written for the next candidate',
        'next_action': result.get('recovery_condition') or 'measure the exact candidate under the load of Q02',
        'scope': 'R38_R8_CONDITIONAL_SKIP_NOT_A_NEGATIVE_RESULT' if skipped else 'R38_R8_DEPLOYMENT'}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--results', default=str(r8_common.RESULTS))
    parser.add_argument('--output', default=None)
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    results = Path(args.results)
    paths = {'independent': results / 'Q01' / 'independent.json', 'compatibility': results / 'P02' / 'compatibility.json',
             'baseline': results / 'R00' / 'baseline.json'}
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
    with (out / 'native.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(result, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    r8_common.write_experience(out / 'experience' / (EXPERIMENT + '.yaml'), experience_record(result, args.code_commit))
    print(json.dumps({'status': result['status']}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
