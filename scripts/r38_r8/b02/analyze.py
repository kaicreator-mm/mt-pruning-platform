"""R38-R8 B02, step 2b: the reading of the fixed-prefix interventions. CPU, numpy only.

Reads the terminal chain of the prefix batch and applies the rule registered in the selection:
per layer, arm and direction, the change of the cross entropy of the reference token at the
later response positions against the zero pass, its family bootstrap, its two family halves,
and the argmax repairs and regressions. A cell passes only when all of them agree. The fixed
prefix is reported here; free generation is a separate step for a cell that passes. A diagnosis
on development rows, not a quality result.

  python -I -B scripts/r38_r8/b02/analyze.py [--batch r38-r8-b02-prefix-v1] [--output DIR] [--code-commit SHA]
"""
import argparse
import datetime
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[0], HERE.parents[0] / 'a01', HERE.parents[0] / 'a02', HERE.parents[1],
           HERE.parents[1] / 'r38_r7', HERE.parents[1] / 'r38_r7' / 'a01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r8_common  # noqa: E402

import numpy as np  # noqa: E402

DIRECTIONS = r8_common.DIRECTIONS
COLUMNS = {'first_response': [0], 'later_response': [1, 2, 3]}
FOUND, EMPTY = 'B02_FIXED_PREFIX_GAIN_FOUND', 'B02_NO_DOWNSTREAM_GAIN'
EXPERIMENT = 'r38-r8-b02-prefix-20261219'


def half_of(family):
    """The half of a family: the parity of its id."""
    return int(hashlib.sha256(family.encode()).hexdigest(), 16) % 2


def interval(values, families, spec):
    """The family bootstrap of a pooled mean: families are drawn with replacement."""
    by_family = {}
    for value, family in zip(values, families):
        by_family.setdefault(family, []).append(value)
    names = sorted(by_family)
    rng, drawn = random.Random(spec['seed']), []
    for _ in range(spec['resamples']):
        pooled = [v for _ in names for v in by_family[rng.choice(names)]]
        drawn.append(sum(pooled) / len(pooled))
    drawn.sort()
    tail = (1 - spec['level']) / 2
    pick = lambda share: drawn[min(len(drawn) - 1, int(share * len(drawn)))]  # noqa: E731
    return {'lower': pick(tail), 'upper': pick(1 - tail)}


def verdict(mean, bounds, halves, repairs, regressions):
    """The registered rule; the names of what it fails are kept."""
    failed = [name for name, ok in (
        ('mean', mean < 0), ('bootstrap', bounds['upper'] < 0), ('halves', all(h < 0 for h in halves.values())),
        ('argmax', repairs > regressions)) if not ok]
    return {'pass': not failed, 'failed': failed}


def cell(delta, hit, zero_hit, change, families, rows, columns, spec):
    """One layer, arm and direction at one position class. `rows` selects the rows of the
    direction; every selected position weighs the same."""
    take = np.nonzero(rows)[0]
    values = [float(v) for r in take for v in delta[r, columns]]
    family = [families[r] for r in take for _ in columns]
    pooled = sum(values) / len(values) if values else 0.0
    halves = {}
    for half in (0, 1):
        side = [v for v, f in zip(values, family) if half_of(f) == half]
        halves[str(half)] = sum(side) / len(side) if side else 0.0
    repairs = int(sum(not zero_hit[r, c] and hit[r, c] for r in take for c in columns))
    regressions = int(sum(zero_hit[r, c] and not hit[r, c] for r in take for c in columns))
    return {'positions': len(values), 'mean_change': pooled, 'interval': interval(values, family, spec),
            'halves': halves, 'repairs': repairs, 'regressions': regressions,
            'hit_rate_zero': float(np.mean([zero_hit[r, c] for r in take for c in columns])) if len(take) else 0.0,
            'hit_rate_arm': float(np.mean([hit[r, c] for r in take for c in columns])) if len(take) else 0.0,
            'logit_change': float(np.mean([change[r, c] for r in take for c in columns])) if len(take) else 0.0}


def read_layer(cells, direction_of, families, spec, arms, columns=COLUMNS):
    """Every cell of one layer: delta and hit per arm come from the arrays of the batch."""
    out = {}
    for direction in DIRECTIONS:
        rows = [d == direction for d in direction_of]
        out[direction] = {}
        for index, arm in enumerate(arms):
            delta, hit, change = cells['delta'][index], cells['hit'][index], cells['change'][index]
            out[direction][arm] = {}
            for name, cols in columns.items():
                reading = cell(delta, hit, cells['zero_hit'], change, families, rows, cols, spec)
                if name == 'later_response':
                    reading.update(verdict(reading['mean_change'], reading['interval'], reading['halves'],
                                           reading['repairs'], reading['regressions']))
                out[direction][arm][name] = reading
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--batch', default='r38-r8-b02-prefix-v1')
    parser.add_argument('--output', default=str(r8_common.RESULTS / 'B02'))
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    import dataset_factory
    batch_dir, receipt = r8_common.terminal(args.batch)
    if receipt['status'] != 'B02_PREFIX_COMPLETE':
        raise RuntimeError('not a complete prefix batch')
    selection_raw = (r8_common.RESULTS / 'B02/selection.json').read_bytes()
    if hashlib.sha256(selection_raw).hexdigest() != receipt['selection_sha256']:
        raise RuntimeError('the batch did not run the committed selection')
    selection = json.loads(selection_raw)
    rows, _ = dataset_factory.load_dataset(1)
    by_key = {row['token_record_sha256']: row for row in rows}
    problems = []
    if [(r['key'], r['direction']) for r in receipt['rows']] != [
            (r['key'], r['direction']) for r in selection['rows']]:
        problems.append('the batch read other rows than the selection names')
    with np.load(batch_dir / receipt['zero']['file']) as zero:
        zero_nll, zero_hit = zero['nll'], zero['hit']
    if len(zero_nll) != len(receipt['rows']):
        problems.append('the zero pass has %d rows, the selection %d' % (len(zero_nll), len(receipt['rows'])))
    families = [by_key[r['key']]['semantic_family_id'] for r in receipt['rows']]
    direction_of = [r['direction'] for r in receipt['rows']]
    spec, layers = selection['registration']['bootstrap'], {}
    for layer in receipt['layers']:
        facts = receipt['per_layer'][layer]
        path = batch_dir / facts['file']
        if r8_common.sha256_file(path) != facts['sha256']:
            problems.append('layer %s: its file changed' % layer)
            continue
        with np.load(path) as handle:
            layers[layer] = read_layer({'delta': handle['nll'] - zero_nll[None], 'hit': handle['hit'],
                                        'change': handle['change'], 'zero_hit': zero_hit},
                                       direction_of, families, spec, receipt['arms'])
    if receipt['hook_check']['relative'] > receipt['hook_check']['tolerance']:
        problems.append('a zero pad through the hook changed the logits')
    checks = [{'name': 'committed_selection', 'ok': not problems, 'detail': '; '.join(problems) or
               'the batch ran the committed selection %s on its %d rows' % (receipt['selection_sha256'][:16],
                                                                           len(receipt['rows']))},
              {'name': 'zero_pad_equals_plain', 'ok': receipt['hook_check']['relative'] <= receipt['hook_check']['tolerance'],
               'detail': 'relative logit change %g over %d rows' % (receipt['hook_check']['relative'],
                                                                    receipt['hook_check']['rows'])}]
    failed = [c['name'] for c in checks if not c['ok']]
    passing = [(layer, d, arm) for layer, by_layer in layers.items() for d in DIRECTIONS
               for arm in by_layer[d] if by_layer[d][arm]['later_response']['pass']]
    record = {'schema': 'R38-R8-B02-INTERVENTIONS-v1', 'node': 'B02', 'batch': args.batch,
              'written_at_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
              'code_commit': args.code_commit, 'worker_code_commit': receipt['source_commit'],
              'selection_sha256': receipt['selection_sha256'], 'model_sha256': receipt['model_sha256'],
              'worker_seconds': receipt['seconds'], 'hook_check': receipt['hook_check'],
              'layers': receipt['layers'], 'arms': receipt['arms'], 'rows': len(receipt['rows']),
              'families': len(set(families)), 'registration': selection['registration'],
              'fixed_prefix': layers, 'status': FOUND if passing else EMPTY,
              'passing_cells': ['layer %s, %s, %s' % c for c in passing],
              'free_generation': ('to run for %s' % passing if passing else
                                  'not run: no cell passes the fixed prefix'),
              'checks': checks, 'checks_failed': failed, 'promotion_eligible': False}
    record.update(findings(record))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'interventions.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(record, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    r8_common.write_experience(out / 'experience' / (EXPERIMENT + '.yaml'), experience_record(record, args.code_commit))
    later = {layer: {d: {arm: round(by[arm]['later_response']['mean_change'], 4) for arm in by}
                     for d, by in cells.items()} for layer, cells in layers.items()}
    print(json.dumps({'status': record['status'], 'passing': record['passing_cells'], 'checks_failed': failed,
                      'later_response_mean_change': later}, indent=1))
    return 0 if not failed else 1


def findings(record):
    """The findings of the fixed prefix from its numbers."""
    cells = record['fixed_prefix']
    order = [(layer, d, arm) for layer, by_layer in cells.items() for d in DIRECTIONS for arm in by_layer[d]]
    later = lambda c: cells[c[0]][c[1]][c[2]]['later_response']  # noqa: E731
    line = lambda c: ('layer %s, %s, %s: %d later response positions, mean change %+.4f, family bootstrap '
                      '[%+.4f, %+.4f], halves %+.4f and %+.4f, repairs %d, regressions %d, logit change %.3f, %s'
                      % (c[0], c[1], c[2], later(c)['positions'], later(c)['mean_change'], later(c)['interval']['lower'],
                         later(c)['interval']['upper'], later(c)['halves']['0'], later(c)['halves']['1'],
                         later(c)['repairs'], later(c)['regressions'], later(c)['logit_change'],
                         'passes' if later(c)['pass'] else 'no gain'))  # noqa: E731
    passing = [c for c in order if later(c)['pass']]
    worse = [c for c in order if later(c)['interval']['lower'] > 0]
    repairs, regressions = sum(later(c)['repairs'] for c in order), sum(later(c)['regressions'] for c in order)
    changes = [later(c)['logit_change'] for c in order]
    positive = ['a zero pad through the hook gives the plain forward: relative logit change %g over %d rows' % (
        record['hook_check']['relative'], record['hook_check']['rows'])]
    positive += ['layer %s, %s, %s passes: mean change %+.4f' % (c[0], c[1], c[2], later(c)['mean_change'])
                 for c in passing]
    positive.append('the interventions reach the logits: the mean relative logit change at the later response '
                    'positions is %.3f at the smallest cell and %.3f at the largest' % (min(changes), max(changes)))
    negative = [line(c) for c in order if c not in passing]
    negative.append('across the %d cells the argmax repairs %d positions and regresses %d' % (
        len(order), repairs, regressions))
    if worse:
        negative.append('%d cells raise the cross entropy with a family bootstrap above zero: %s' % (
            len(worse), ', '.join('layer %s %s %s' % c for c in worse)))
    if passing:
        root = ('at %s the oracle of one layer lowers the cross entropy of the later response positions' % (
            ', '.join('layer %s (%s, %s)' % c for c in passing)))
        action = 'free generation runs for %s' % ['layer %s, %s, %s' % c for c in passing]
    else:
        best = min(order, key=lambda c: later(c)['mean_change'])
        root = ('the true routed or shared difference of one layer, placed on the response positions, does not '
                'lower the cross entropy of the later response positions in a repeatable way: the best cell '
                '(layer %s, %s, %s: %+.4f) fails on %s, %d cells are worse with an interval above zero, and the '
                'argmax regresses %d positions against %d repairs' % (
                    best[0], best[1], best[2], later(best)['mean_change'], ', '.join(later(best)['failed']),
                    len(worse), regressions, repairs))
        action = ('the fixed prefix selects no cell: the set of layers and positions with a repeatable downstream '
                  'gain is empty, and free generation does not run')
    return {'positive_findings': positive, 'negative_findings': negative, 'root_cause': root,
            'next_action': action}


def experience_record(record, code_commit):
    failed = record['checks_failed']
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': record['registration']['hypothesis'],
        'historical_basis': record['registration']['historical_difference'] + '. Rule: ' + record['registration']['verdict'],
        'code_commit': code_commit,
        'model_identity': 'K64 %s running teacher-forced; the oracle comes from the captured pairs of B01' % (
            record['model_sha256'][:16]),
        'data_identity': 'the %d cal rows of the selection %s (%d families); no dev_probe row' % (
            record['rows'], record['selection_sha256'][:16], record['families']),
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': 'none',
        'actual_generation': 'none in this step; free generation is a separate step for a passing cell',
        'positive_findings': record['positive_findings'] if not failed else ['checks not passed: %s' % failed],
        'negative_findings': record['negative_findings'] + (['checks not passed: %s' % failed] if failed else []),
        'root_cause': record['root_cause'],
        'remaining_uncertainty': 'four layers and the four response positions of each row are read; an oracle at '
                                 'the prompt positions, other layers and free generation are not measured here',
        'resource_usage': 'one GPU batch of %d s on the shared lease; the reading is CPU only' % record[
            'worker_seconds'],
        'reuse_value': 'docs/research/r38-r8/results/B02/interventions.json holds every cell of the fixed prefix '
                       'with its interval, halves and repairs',
        'next_action': record['next_action'],
        'scope': 'R38_R8_DEVELOPMENT_DIAGNOSIS_NOT_A_QUALITY_RESULT'}


if __name__ == '__main__':
    raise SystemExit(main())
