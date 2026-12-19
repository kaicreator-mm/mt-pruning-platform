"""R38-R8 D04: the admission record. CPU, standard library only.

D04 trains the simplest compensation that passed its offline reading and shares an effective
layer with B02 (README D01-D04, rule 2). This script reads the three offline results of the round
and writes the record of D04: a candidate to carry into training, or the reason none is admitted.
An empty intersection skips D04; the skip is recorded, not left silent.

  python -I -B scripts/r38_r8/d04/not_admitted.py [--results DIR] [--output DIR] [--code-commit SHA]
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

NODES = ('D01', 'D02', 'D03')
NOT_ADMITTED = 'D04_NOT_ADMITTED_NO_PASSING_D_SCHEME'
ADMITTED = 'D04_CANDIDATE_ADMITTED'
EXPERIMENT = 'r38-r8-d04-admission-20261218'
RULE = ('D04 trains the simplest compensation that passed its offline reading and shares an effective '
        'layer with B02; an empty intersection skips D04 (README D01-D04, rule 2)')


def admit(results):
    """The admission decision from the three offline results."""
    nodes, passing = {}, []
    for node in NODES:
        path = Path(results) / node / 'proxy.json'
        raw = path.read_bytes()
        result = json.loads(raw)
        generalizes = result.get('generalizes')
        if not isinstance(generalizes, list):
            raise RuntimeError('%s has no verdict list' % node)
        nodes[node] = {'status': result['status'], 'generalizes': generalizes, 'sha256': r8_common.sha256_bytes(raw),
                       'code_commit': result['code_commit'],
                       'verdicts': {str(layer['layer']): layer['verdict']['layer'] for layer in result['layers']}}
        passing += [(node, layer) for layer in generalizes]
    if not passing:
        return {'status': NOT_ADMITTED, 'candidate': None, 'nodes': nodes,
                'reason': 'no offline scheme generalizes to the unseen families at the later response positions; '
                          'the intersection with the effective layers of B02 is empty whatever B02 finds'}
    node, layer = passing[0]
    return {'status': ADMITTED, 'candidate': {'node': node, 'layer': layer, 'rule': 'the first passing scheme '
                           'and layer in node order; the simplest implementation is preferred'}, 'nodes': nodes,
            'reason': 'at least one offline scheme generalizes; B02 must confirm the layer before training'}


def experience_record(record, code_commit):
    failed = record['checks_failed']
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': 'An offline scheme of D01 to D03 generalizes to unseen semantic families, so that D04 has a '
                      'compensation to train',
        'historical_basis': RULE,
        'code_commit': code_commit,
        'model_identity': 'none loaded; the record reads the three offline results of the round',
        'data_identity': 'the A02 assignment %s' % record['splits_sha256'],
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': 'none',
        'actual_generation': 'none',
        'positive_findings': record['positive_findings'] if not failed else ['checks not passed: %s' % failed],
        'negative_findings': record['negative_findings'] + (['checks not passed: %s' % failed] if failed else []),
        'root_cause': record['root_cause'],
        'remaining_uncertainty': 'a scheme outside the three registered ones is not excluded by this record; it '
                                 'would need its own registration and offline reading',
        'resource_usage': 'CPU only, standard library, under a second; no GPU, no lease',
        'reuse_value': 'the record names the three results by sha256; a later reader can re-derive the decision',
        'next_action': record['next_action'],
        'scope': 'R38_R8_ADMISSION_RECORD_NOT_A_QUALITY_RESULT'}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--results', default=str(r8_common.RESULTS))
    parser.add_argument('--output', default=None)
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    results = Path(args.results)
    record = admit(results)
    splits = json.loads((results / 'D01/proxy.json').read_bytes())['splits_sha256']
    checks = [{'name': 'one_assignment', 'ok': all(json.loads((results / n / 'proxy.json').read_bytes())['splits_sha256']
                                                  == splits for n in NODES), 'detail': 'the three readings cite one '
               'assignment %s' % splits[:16]}]
    failed = [c['name'] for c in checks if not c['ok']]
    if record['status'] == NOT_ADMITTED:
        positive = ['%s: %s' % (node, facts['status']) for node, facts in record['nodes'].items()]
        negative = ['%s: no layer generalizes (%s)' % (node, ', '.join('%s %s' % kv for kv in facts['verdicts'].items()))
                    for node, facts in record['nodes'].items()]
        root = ('the routed difference is not predictable from the S0 state across semantic families: a linear, '
                'low-rank, routing-conditioned or per-expert map of the fit rows is worse than no compensation on '
                'the unseen families')
        next_action = ('D04 is skipped by rule; no expert compensation is trained in this round. N01, L01 and P01 '
                       'continue on their own branches')
    else:
        positive, negative = ['a scheme generalizes: %s' % record['candidate']], []
        root, next_action = 'not a failure', 'B02 confirms the layer, then D04 trains'
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    record.update({'schema': 'R38-R8-D04-ADMISSION-v1', 'node': 'D04', 'rule': RULE, 'splits_sha256': splits,
                   'written_at_utc': stamp, 'code_commit': args.code_commit, 'checks': checks, 'checks_failed': failed,
                   'positive_findings': positive, 'negative_findings': negative, 'root_cause': root,
                   'next_action': next_action, 'promotion_eligible': False})
    out = Path(args.output or results / 'D04')
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'candidate.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(record, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    r8_common.write_experience(out / 'experience' / (EXPERIMENT + '.yaml'), experience_record(record, args.code_commit))
    print(json.dumps({'status': record['status'], 'candidate': record['candidate'], 'checks_failed': failed}, indent=1))
    return 0 if not failed else 1


if __name__ == '__main__':
    raise SystemExit(main())
