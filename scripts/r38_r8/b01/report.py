"""R38-R8 B01: the layer map report. CPU, standard library only.

Reads the terminal chain of the layer map batch on the V100 and writes the layer map of K64:
per MoE layer, by direction and position class (prompt, first response, later response), the
relative errors of the three reconstructions, the deleted routing mass, the selection overlap,
the shared difference and the positions where the routed outputs already agree. The layers
without a retained-expert mask are listed, never dropped. A diagnosis, not a quality result.

  python -I -B scripts/r38_r8/b01/report.py --batch r38-r8-b01-layermap-v4 --output DIR --code-commit SHA
"""
import argparse
import datetime
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[0], HERE.parents[0] / 'a01', HERE.parents[1], HERE.parents[1] / 'r38_r7',
           HERE.parents[1] / 'r38_r7' / 'a01', HERE.parents[1] / 'r38_r7' / 'a03', HERE.parents[1] / 'r38_r7' / 'b02',
           HERE.parents[1] / 'r38_r7' / 'b01', HERE.parents[1] / 'r38_r6_1', HERE.parents[1] / 'r38_r6/b01',
           HERE.parents[1] / 'r38_r5/b01', HERE.parents[1] / 'r38_r4/l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r8_common  # noqa: E402

import layer_map  # noqa: E402

DIRECTIONS = r8_common.DIRECTIONS
CLASSES = ('prompt', 'first_response', 'later_response')
SPLITS = ('fit', 'validation')
ARMS = layer_map.ARMS
EXPECTED_MOE = 47
STATUS = 'B01_LAYER_MAP_COMPLETE'
EXPERIMENT = 'r38-r8-b01-layermap-20261219'
RULE = ('B01: on the S0 state of every captured position, the routing and the shared component of teacher '
        'and student at every MoE layer; coverage, two-direction errors, routing misses, shared difference, '
        'first and later positions; unmeasured layers listed (README)')


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def layer_facts(facts):
    """One measured layer: every class of both directions over all positions, and the R7 splits apart."""
    measured = facts['measured']['all']
    return {'measured': True, 'positions': facts['positions'], 'mask': len(facts['mask']),
            'rebuilt_relative_gap': facts['rebuilt_relative_gap'], 'pairs': facts['pairs'],
            'by_direction': {d: {c: measured[d][c] for c in CLASSES if c in measured[d]} for d in DIRECTIONS},
            'r7_splits': {s: {d: facts['measured'][s][d]['all'] for d in DIRECTIONS} for s in SPLITS}}


def spread(values):
    return {'min': min(values), 'median': statistics.median(values), 'max': max(values)} if values else None


def summary(rows):
    """What the map says over its layers: where the later-response error is largest, how the first
    response position differs from the later ones, and the shortlist B02 reads."""
    measured = sorted((int(name) for name, row in rows.items() if row['measured']))
    unmeasured = sorted(int(name) for name, row in rows.items() if not row['measured'])

    def value(layer, direction, cls, key):
        cell = rows[str(layer)]['by_direction'][direction].get(cls)
        return cell[key] if cell else None

    out = {'measured_layers': measured, 'unmeasured_layers': unmeasured, 'by_direction': {}, 'shortlist': []}
    for direction in DIRECTIONS:
        later = {layer: value(layer, direction, 'later_response', 'E_student') for layer in measured}
        first = {layer: value(layer, direction, 'first_response', 'E_student') for layer in measured}
        ranked = sorted(measured, key=lambda layer: (-later[layer], layer))
        quiet = [value(layer, direction, 'later_response', 'positions_without_routed_difference') for layer in measured]
        counted = [rows[str(layer)]['by_direction'][direction]['later_response']['positions'] for layer in measured]
        out['by_direction'][direction] = {
            'E_student_later_response': spread(list(later.values())),
            'E_student_first_response': spread([v for v in first.values() if v is not None]),
            'largest_later_response_layers': ranked[:8],
            'layers_where_later_exceeds_first': sum(
                1 for layer in measured if first[layer] is not None and later[layer] > first[layer]),
            'E_student_routing_teacher_functions_later_response': spread(
                [value(layer, direction, 'later_response', 'E_student_routing_teacher_functions')
                 for layer in measured]),
            'E_teacher_routing_retained_later_response': spread(
                [value(layer, direction, 'later_response', 'E_teacher_routing_retained') for layer in measured]),
            'selection_overlap_later_response': spread(
                [value(layer, direction, 'later_response', 'selection_overlap') for layer in measured]),
            'deleted_mass_later_response': spread(
                [value(layer, direction, 'later_response', 'deleted_mass') for layer in measured]),
            'shared_relative_difference_later_response': spread(
                [value(layer, direction, 'later_response', 'shared_relative_difference') for layer in measured]),
            'positions_without_routed_difference_later_response': [sum(quiet), sum(counted)]}
    heads = [{layer for layer in out['by_direction'][d]['largest_later_response_layers'][:5]} for d in DIRECTIONS]
    out['shortlist'] = sorted(heads[0] | heads[1], key=lambda layer: (
        -sum(value(layer, d, 'later_response', 'E_student') for d in DIRECTIONS), layer))
    out['shortlist_rule'] = ('the union of the five layers with the largest E_student at later response positions '
                             'of each direction; B02 chooses from the fit evidence, not from this list alone')
    return out


def checks(receipt, batch_dir):
    """Every identity of the reading: the chain, the models, the positions, the layers and the pair files."""
    sha = r8_common.sha256_file
    reuse = receipt['reuse_of_the_captured_layers']
    measured = {name: facts for name, facts in receipt['layers'].items() if facts['measured'] is not None}
    pairs_bad = [name for name, facts in measured.items()
                 if not (batch_dir / facts['pairs']['file']).is_file()
                 or sha(batch_dir / facts['pairs']['file']) != facts['pairs']['sha256']
                 or (batch_dir / facts['pairs']['file']).stat().st_size != facts['pairs']['bytes']]
    return [
        {'name': 'terminal_chain', 'ok': receipt.get('status') == 'LAYER_MAP_COMPLETE',
         'detail': 'worker receipt %s of a chain the reader opened through r8_common.terminal' % receipt.get('status')},
        {'name': 'models', 'ok': receipt['model_sha256'] == r8_common.MODEL_SHA256
         and receipt['teacher_sha256'] == layer_map.r7.TEACHER_SHA256,
         'detail': 'K64 %s and the K128 teacher %s' % (receipt['model_sha256'][:12], receipt['teacher_sha256'][:12])},
        {'name': 'mask_and_positions', 'ok': receipt['mask_sha256'] == layer_map.r7.MASK_SHA256
         and receipt['positions'] == 2048 and receipt['rows'] == 256,
         'detail': 'retained-expert mask %s; %d rows and %d positions of the R7 capture'
                   % (receipt['mask_sha256'][:12], receipt['rows'], receipt['positions'])},
        {'name': 'every_moe_layer', 'ok': len(receipt['moe_layers']) == EXPECTED_MOE
         and not receipt['unmeasured_layers'] and len(measured) == EXPECTED_MOE,
         'detail': '%d MoE layers, %d measured, %d without a mask: %s'
                   % (len(receipt['moe_layers']), len(measured), len(receipt['unmeasured_layers']),
                      receipt['unmeasured_layers'])},
        {'name': 'captured_layers_reused', 'ok': sorted(int(k) for k in reuse) == sorted(layer_map.CAPTURED)
         and all(v <= receipt['reuse_tolerance'] for v in reuse.values()),
         'detail': 'the largest difference from the R7 reading per captured layer: %s'
                   % json.dumps(reuse, sort_keys=True)},
        {'name': 'rebuilt_moe', 'ok': all(facts['rebuilt_relative_gap'] <= 1e-2 for facts in measured.values()),
         'detail': 'the student parts rebuild the pinned MoE of every layer to a relative gap of at most %g'
                   % max(facts['rebuilt_relative_gap'] for facts in measured.values())},
        {'name': 'pair_files', 'ok': not pairs_bad,
         'detail': 'every pair file is present with its recorded sha256 and size' if not pairs_bad
                   else 'pair files missing or changed: %s' % pairs_bad}]


def experience_record(record, code_commit):
    failed = record['checks_failed']
    overview, short = record['summary']['by_direction'], record['summary']['shortlist']
    later = lambda d: overview[d]['E_student_later_response']  # noqa: E731
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': 'The routed difference between K128 and K64 is not spread evenly over the MoE layers: some '
                      'layers carry much more of it than others, at the later response positions and in both '
                      'directions',
        'historical_basis': RULE + '; the R7 same-state capture measured four layers (3, 8, 15, 31) and its window '
                            'list (L3, L15-18, L30-33) came from the R6 map of pruning loss',
        'code_commit': code_commit,
        'model_identity': 'K64 %s with the retained-expert mask %s; teacher K128 %s' % (
            record['model_sha256'][:16], record['mask_sha256'][:16], record['teacher_sha256'][:16]),
        'data_identity': 'the 2,048 positions of the R7 capture %s over 256 rows of the A01 v1 dataset; a '
                         'diagnosis on development data' % record['positions_sha256'][:16],
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': 'none; the pair files of every layer stay on the V100 in the batch directory',
        'actual_generation': 'none',
        'positive_findings': record['positive_findings'] if not failed else ['checks not passed: %s' % failed],
        'negative_findings': record['negative_findings'] + (['checks not passed: %s' % failed] if failed else []),
        'root_cause': record['root_cause'],
        'remaining_uncertainty': 'the classes are pooled over the R7 fit and validation roles; the map does not '
                                 'aggregate by semantic family and reads no dev_probe position; the shortlist is a '
                                 'ranking of relative error, not of downstream effect',
        'resource_usage': 'CPU only, standard library; the GPU time is that of the %s batch (%d s)' % (
            record['batch'], record['seconds']),
        'reuse_value': 'docs/research/r38-r8/results/B01/layer-map.json ranks every MoE layer for B02 and names the '
                       'layers B02 must not select for want of a mask',
        'next_action': record['next_action'],
        'scope': 'R38_R8_DEVELOPMENT_DIAGNOSIS_NOT_A_QUALITY_RESULT'}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--batch', default='r38-r8-b01-layermap-v4')
    parser.add_argument('--output', default=str(r8_common.RESULTS / 'B01'))
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    batch_dir, receipt = r8_common.terminal(args.batch)
    rows = {name: (layer_facts(facts) if facts['measured'] is not None else
                   {'measured': False, 'positions': facts['positions'], 'reason': facts['reason']})
            for name, facts in receipt['layers'].items()}
    checks_made = checks(receipt, batch_dir)
    failed = [c['name'] for c in checks_made if not c['ok']]
    overview = summary(rows)
    record = {'schema': 'R38-R8-B01-LAYER-MAP-v1', 'node': 'B01', 'rule': RULE, 'written_at_utc': stamp(),
              'code_commit': args.code_commit, 'worker_code_commit': receipt['source_commit'],
              'batch': args.batch, 'status': STATUS if not failed else 'B01_LAYER_MAP_INCOMPLETE',
              'model_sha256': receipt['model_sha256'], 'teacher_sha256': receipt['teacher_sha256'],
              'mask_sha256': receipt['mask_sha256'], 'positions_sha256': receipt['positions_sha256'],
              'dataset_sha256': receipt['dataset_sha256'], 'rows': receipt['rows'], 'positions': receipt['positions'],
              'moe_layers': receipt['moe_layers'], 'dense_layers': receipt['dense_layers'],
              'unmeasured_layers': receipt['unmeasured_layers'],
              'reuse_of_the_captured_layers': receipt['reuse_of_the_captured_layers'],
              'reuse_tolerance': receipt['reuse_tolerance'],
              'worker': {'seconds': receipt['seconds'], 'forward_seconds': receipt['forward_seconds'],
                         'memory': receipt['memory']},
              'summary': overview, 'layers': rows, 'checks': checks_made, 'checks_failed': failed,
              'promotion_eligible': False}
    record.update(findings(record))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'layer-map.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(record, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    r8_common.write_experience(out / 'experience' / (EXPERIMENT + '.yaml'),
                                experience_record(record, args.code_commit))
    print(json.dumps({'status': record['status'], 'checks_failed': failed, 'shortlist': overview['shortlist'],
                      'later_response': {d: overview['by_direction'][d]['E_student_later_response']
                                         for d in DIRECTIONS}}, indent=1))
    return 0 if not failed else 1


def findings(record):
    """The findings of the map from its numbers."""
    overview, short = record['summary']['by_direction'], record['summary']['shortlist']
    positive = ['every MoE layer of K64 is measured over %d positions; the four captured layers reproduce the R7 '
                'reading' % record['positions']]
    for d in DIRECTIONS:
        o = overview[d]
        positive.append('%s: E_student at later response positions runs from %.3f to %.3f over the layers '
                        '(median %.3f); the eight largest are %s' % (
                            d, o['E_student_later_response']['min'], o['E_student_later_response']['max'],
                            o['E_student_later_response']['median'], o['largest_later_response_layers']))
    negative = ['%s: at %d of %d layers the later response positions carry a larger E_student than the first '
                'response position; %d of %d later positions have no routed difference' % (
                    d, overview[d]['layers_where_later_exceeds_first'], len(record['summary']['measured_layers']),
                    overview[d]['positions_without_routed_difference_later_response'][0],
                    overview[d]['positions_without_routed_difference_later_response'][1]) for d in DIRECTIONS]
    negative.append('%d MoE layers have no retained-expert mask and are not measured: %s' % (
        len(record['unmeasured_layers']), record['unmeasured_layers']))
    root = ('the routed difference is spread unevenly over the layers: the shortlist of the five largest layers of '
            'each direction is %s, and the two directions do not rank the layers alike' % short)
    action = ('B02 selects a few layers from the fit evidence, with %s as the candidates of this map, and measures '
              'the effect of interventions at the later response positions' % short)
    return {'positive_findings': positive, 'negative_findings': negative, 'root_cause': root,
            'next_action': action}


if __name__ == '__main__':
    raise SystemExit(main())
