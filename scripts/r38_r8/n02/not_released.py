"""R38-R8 N02: the release record. CPU, standard library only.

N02 trains a new memory only after N01 has shown a retrieval gain (README N01 -> N02). This
script reads the N01 record and writes what N02 does in this round: a released direction with
its frozen thresholds, or the reason no memory is trained. Nothing is trained here.

  python -I -B scripts/r38_r8/n02/not_released.py [--results DIR] [--output DIR] [--code-commit SHA]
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

VERIFIED = 'N01_GAIN_VERIFIED'
RELEASED, NOT_RELEASED = 'N02_RELEASED_ON_VERIFIED_DIRECTIONS', 'N02_NOT_RELEASED_NO_RETRIEVAL_GAIN'
EXPERIMENT = 'r38-r8-n02-release-20261219'
RULE = ('N02 runs after N01: the new Engram is trained only for a direction whose retrieval gain is verified '
        'on dev_probe (README N01 -> N02)')
ARMS = ('S0', 'static memory', 'equal-parameter adapter without memory', 'new trainable memory')


def release(coverage):
    """The directions N02 may train on, from the verdicts of the N01 cells."""
    cells = coverage['cells']
    verified = sorted({d for d, k in cells.items() if any(cell['verdict'] == VERIFIED for cell in k.values())})
    closed = {d: {k: cell['verdict'] for k, cell in by_kind.items()} for d, by_kind in cells.items()
              if d not in verified}
    if verified:
        return {'status': RELEASED, 'directions': verified, 'closed': closed,
                'frozen': {d: {k: {'support': c['support'], 'dominance': c['dominance'], 'occurrence': c['occurrence']}
                               for k, c in cells[d].items() if c['verdict'] == VERIFIED} for d in verified}}
    return {'status': NOT_RELEASED, 'directions': [], 'closed': closed,
            'reason': 'no direction has a key family that passes the registered rule of N01 on dev_probe; '
                      'the memory branch of this round ends without a trainable signal'}


def experience_record(record, code_commit):
    failed = record['checks_failed']
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': 'A direction with a verified retrieval gain can carry a new trainable memory',
        'historical_basis': RULE + '; N01 closed every direction by the coverage of its index',
        'code_commit': code_commit,
        'model_identity': 'none loaded; no memory is built or trained in this round',
        'data_identity': 'the N01 record %s over the A02 assignment %s' % (
            record['coverage_sha256'], record['splits_sha256']),
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': 'none',
        'actual_generation': 'none',
        'positive_findings': record['positive_findings'] if not failed else ['checks not passed: %s' % failed],
        'negative_findings': record['negative_findings'] + (['checks not passed: %s' % failed] if failed else []),
        'root_cause': record['root_cause'],
        'remaining_uncertainty': 'a memory keyed otherwise than by literal source tokens, clusters or phrases is '
                                 'not measured by N01 and is not excluded by this record; it would need its own '
                                 'registration and a reading of its own',
        'resource_usage': 'CPU only, standard library, under a second; no GPU, no lease',
        'reuse_value': 'the record names the N01 verdict of every cell; a later round with a larger fit corpus '
                       'starts from the N01 registration and its raw tables',
        'next_action': record['next_action'],
        'scope': 'R38_R8_RELEASE_RECORD_NOT_A_QUALITY_RESULT'}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--results', default=str(r8_common.RESULTS))
    parser.add_argument('--output', default=None)
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    results = Path(args.results)
    raw = (results / 'N01/coverage.json').read_bytes()
    coverage = json.loads(raw)
    record = release(coverage)
    checks = [
        {'name': 'n01_status_agrees', 'ok': (coverage['status'] == 'N01_RETRIEVAL_GAIN_VERIFIED')
         == bool(record['directions']), 'detail': 'N01 %s; N02 releases %s' % (
             coverage['status'], record['directions'] or 'no direction')},
        {'name': 'n01_checks_passed', 'ok': not coverage['checks_failed'],
         'detail': 'the N01 reading passed its identity checks'}]
    failed = [c['name'] for c in checks if not c['ok']]
    if record['status'] == NOT_RELEASED:
        positive = ['the release rule was applied to a complete N01 reading; no direction is released']
        negative = ['N01 %s: %s' % (d, ', '.join('%s %s' % kv for kv in cells.items()))
                    for d, cells in record['closed'].items()]
        root = ('N01 measured no retrieval gain on dev_probe: the index is right when it fires but covers '
                '3.6 to 4.8 percent of the source units of an unseen family, below the gate of five percent')
        action = ('no new Engram is trained in this round; the comparison of S0, static memory, the '
                  'equal-parameter adapter and the new memory is not run')
    else:
        positive = ['N01 verified %s; N02 trains on %s' % (coverage['verified'], record['directions'])]
        negative = []
        root, action = 'not a failure', 'train the new Engram on the released directions under the full development gate'
    record.update({'schema': 'R38-R8-N02-RELEASE-v1', 'node': 'N02', 'rule': RULE, 'arms': list(ARMS),
                   'written_at_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                   'code_commit': args.code_commit, 'coverage_sha256': r8_common.sha256_bytes(raw),
                   'n01_status': coverage['status'], 'splits_sha256': coverage['splits_sha256'],
                   'checks': checks, 'checks_failed': failed, 'positive_findings': positive,
                   'negative_findings': negative, 'root_cause': root, 'next_action': action,
                   'promotion_eligible': False})
    out = Path(args.output or results / 'N02')
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'candidate.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(record, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    r8_common.write_experience(out / 'experience' / (EXPERIMENT + '.yaml'), experience_record(record, args.code_commit))
    print(json.dumps({'status': record['status'], 'directions': record['directions'], 'checks_failed': failed}, indent=1))
    return 0 if not failed else 1


if __name__ == '__main__':
    raise SystemExit(main())
