"""R38-R8 B02, step 1: the registered selection. CPU, standard library only.

B02 asks whether the routed difference of a layer changes what the model does downstream. The
layers come from the fit evidence: the four MoE layers whose E_student over the R7 fit rows of
the B01 layer map is largest, summed over both directions. The rows are an independent
diagnostic group of the training domain: the captured rows of the cal group of A02. No dev_probe
row is read. The interventions are the three oracles of the captured pairs of B01, added to the
MoE output of a layer at the four positions of a row that predict a response token: `routed` is
the teacher routing output minus the student's, `shared` the teacher shared expert minus the
student's, `combined` their sum; `zero` is the plain forward.

Registered before any forward:
  metric    the cross entropy of the reference token at the response positions, arm against zero;
            a negative change is a gain
  verdict   a layer and arm pass for a direction when, at the later response positions, the mean
            change is below zero, the upper bound of the family bootstrap is below zero, both
            family halves are below zero, and the argmax repairs outnumber the regressions
  report    the fixed prefix first; free generation only for a cell that passes. An empty set of
            passing cells is the negative result of B02.

  python -I -B scripts/r38_r8/b02/choose_layers.py [--output DIR] [--code-commit SHA]
"""
import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[0], HERE.parents[0] / 'a01', HERE.parents[0] / 'a02', HERE.parents[1],
           HERE.parents[1] / 'r38_r7', HERE.parents[1] / 'r38_r7' / 'a01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r8_common  # noqa: E402

DIRECTIONS = r8_common.DIRECTIONS
LAYERS = 4
ARMS = ('routed', 'shared', 'combined')
ZERO = 'zero'
GROUP = 'cal'
B01_BATCH = 'r38-r8-b01-layermap-v4'
BOOTSTRAP = {'resamples': 1000, 'seed': 20261218, 'unit': 'semantic family', 'level': 0.95}
HALVES = 'families by the parity of the sha256 of their id'
CLASSES = ('first_response', 'later_response')
REGISTRATION = {
    'layers': 'the %d measured MoE layers with the largest E_student over the R7 fit rows, summed over both '
              'directions (B01 layer map)' % LAYERS,
    'rows': 'the captured rows of the %s group of A02; no dev_probe row is read' % GROUP,
    'positions': 'the four positions of a row that predict a response token, in the order of the capture',
    'arms': {arm: text for arm, text in (
        ('routed', 'the teacher routing output minus the student routed output of the same layer and state'),
        ('shared', 'the teacher shared expert minus the student shared expert'),
        ('combined', 'routed and shared together'),
        (ZERO, 'the plain forward; a zero pad through the same hook must give the same logits'))},
    'metric': 'the cross entropy of the reference token at each response position, arm against zero; '
              'a negative change is a gain. No reference is an input of any forward',
    'verdict': 'a layer and arm pass for a direction when, at the later response positions, the mean change is '
               'below zero, the upper bound of the family bootstrap is below zero, both halves (%s) are below '
               'zero, and the argmax repairs outnumber the regressions' % HALVES,
    'bootstrap': BOOTSTRAP,
    'report': 'the fixed prefix first; free generation only for a cell that passes; an empty set of passing '
              'cells is the negative result',
    'hypothesis': 'At some MoE layer the routed difference of the deleted experts changes the logits of the later '
                  'response positions: supplying the teacher output there lowers the cross entropy of the '
                  'reference token without new argmax errors',
    'historical_difference': 'R7 B02 trained expert adapters under the full development gate and kept none; the D '
                             'nodes of this round showed that no map of the S0 state predicts the difference '
                             'across families. B02 does not fit anything: it places the true difference of a '
                             'layer on the cal rows and reads what follows',
    'falsifier': 'no layer and arm passes for any direction: the difference of a single layer does not reach '
                 'the later logits, or reaches them with as many new errors as repairs'}


def rank_layers(layer_map, count=LAYERS):
    """The layers with the largest E_student over the R7 fit rows, both directions summed."""
    measured = {int(name): facts for name, facts in layer_map['layers'].items() if facts['measured']}
    # the layer map keeps the R7 splits as their all-class cell: r7_splits[split][direction]
    score = {layer: sum(facts['r7_splits']['fit'][d]['E_student'] for d in DIRECTIONS)
             for layer, facts in measured.items()}
    return sorted(score, key=lambda layer: (-score[layer], layer))[:count], score


def select(layer_map, captured, group_of, count=LAYERS):
    """The layers, and the captured rows of the cal group with their positions."""
    layers, score = rank_layers(layer_map, count)
    rows = [{'key': meta['row'], 'direction': meta['direction'], 'base': 8 * index,
             'positions': meta['positions'], 'predicts_response': meta['predicts_response']}
            for index, meta in enumerate(captured) if group_of(meta['row']) == GROUP]
    return {'layers': layers, 'fit_error': {str(layer): score[layer] for layer in layers}, 'rows': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--output', default=str(r8_common.RESULTS / 'B02'))
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    import capture
    import dataset_factory
    import splits as split_module
    raw = (r8_common.RESULTS / 'B01/layer-map.json').read_bytes()
    layer_map = json.loads(raw)
    if layer_map['status'] != 'B01_LAYER_MAP_COMPLETE':
        raise RuntimeError('the layer map is not complete')
    rows, manifest = dataset_factory.load_dataset(1)
    meta = capture.positions_meta()
    split = split_module.build(rows, meta)
    digest = split_module.digest(split)
    if digest != 'db5cc8ba1e982f55a29fddebb263bc8fa99f24aa21685a2185c2a735170750e5':
        raise RuntimeError('the split built on this host is not the published one')
    group_of = lambda key: split['rows'][key]['group']  # noqa: E731
    chosen = select(layer_map, meta['rows'], group_of)
    by_key = {row['token_record_sha256']: row for row in rows}
    families = {row['key']: by_key[row['key']]['semantic_family_id'] for row in chosen['rows']}
    r8_common.terminal(B01_BATCH)
    record = dict(chosen)
    record.update({
        'schema': 'R38-R8-B02-SELECTION-v1', 'node': 'B02', 'written_at_utc':
        datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'code_commit': args.code_commit, 'registration': REGISTRATION,
        'layer_map_sha256': hashlib.sha256(raw).hexdigest(), 'splits_sha256': digest,
        'dataset_sha256': manifest['train_sha256'], 'b01_batch': B01_BATCH,
        'b01_worker_receipt_sha256': r8_common.sha256_file(r8_common.ROOT / (B01_BATCH + '/worker_receipt.json')),
        'b01_pairs': {str(layer): layer_map['layers'][str(layer)]['pairs'] for layer in chosen['layers']},
        'families': len(set(families.values())), 'rows_by_direction': {
            d: sum(row['direction'] == d for row in chosen['rows']) for d in DIRECTIONS},
        'classes': list(CLASSES), 'promotion_eligible': False})
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'selection.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(record, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    print(json.dumps({'layers': chosen['layers'], 'fit_error': record['fit_error'], 'rows': len(chosen['rows']),
                      'rows_by_direction': record['rows_by_direction'], 'families': record['families']}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
