"""Analyze actual per-visit cache evidence; never infer causation or approval."""
import json
import math
import sys
from pathlib import Path

STAGES = ('input', 'attention_residual', 'normalized', 'output')


def finite_nonnegative(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0:
        raise ValueError('invalid metric')
    return float(x)


def compare_trace(rows, tolerance=.002):
    if not rows:
        raise ValueError('empty trace')
    seen = set()
    first = None
    first_route = None
    stage_max = dict.fromkeys(STAGES, 0.)
    for row in rows:
        k = (row['layer'], row['visit'])
        if k in seen or not (type(k[0]) is int and 0 <= k[0] < 48 and k[1] in (0, 1)):
            raise ValueError('duplicate or invalid logical visit')
        seen.add(k)
        if set(row['metrics']) != set(STAGES):
            raise ValueError('incomplete stage evidence')
        for stage in STAGES:
            v = finite_nonnegative(row['metrics'][stage]['max_abs'])
            stage_max[stage] = max(stage_max[stage], v)
            if v > tolerance and first is None:
                first = dict(layer=k[0], visit=k[1], stage=stage, max_abs=v)
        if k[0] != 0:
            eq, overlap = row['route_set_equal'], row['route_overlap']
            if type(eq) is not bool or type(overlap) is not int or not 0 <= overlap <= 8 or eq != (overlap == 8):
                raise ValueError('inconsistent route evidence')
            finite_nonnegative(row['weight_max_abs'])
            for m in ('margin_full','margin_other'):
                finite_nonnegative(row[m])
            if not eq and first_route is None:
                first_route = dict(layer=k[0], visit=k[1], overlap=overlap, margin_full=row['margin_full'], margin_other=row['margin_other'])
    return dict(logical_visits=len(seen), first_stage_over_tolerance=first, first_route_set_change=first_route, stage_max_abs=stage_max)


def analyze(record, tolerance=.002):
    if tolerance != .002:
        raise ValueError('original tolerance must remain fixed')
    observer = finite_nonnegative(record['observer_parity']['max_abs'])
    if type(record.get('observer_argmax')) is not bool:
        raise ValueError('observer argmax missing')
    if observer > tolerance or not record['observer_argmax']:
        return dict(status='HOLD_OBSERVER_DRIFT', observer_max_abs=observer, formal_pass=False)
    full = finite_nonnegative(record['full_split']['max_abs'])
    replay = finite_nonnegative(record['split_rewind_replay']['max_abs'])
    for key in ('full_split_argmax','rewind_argmax'):
        if type(record[key]) is not bool:
            raise ValueError('argmax evidence missing')
    traces = compare_trace(record['per_visit'], tolerance)
    rewinds = compare_trace(record['rewind_per_visit'], tolerance)
    if type(record['repeat']) is not bool:
        raise ValueError('repeat policy')
    sequence = [(i,j) for i in range(48) for j in range(2 if record['repeat'] and i==3 else 1)]
    for key in ('per_visit','rewind_per_visit'):
        if [(x['layer'],x['visit']) for x in record[key]] != sequence:
            raise ValueError('invalid physical/logical sequence')
    expected = len(sequence)
    if traces['logical_visits'] != expected or rewinds['logical_visits'] != expected:
        raise ValueError('incomplete expected layer-3 visit trace')
    if [(x['layer'], x['visit']) for x in record['per_visit']] != [(x['layer'],x['visit']) for x in record['rewind_per_visit']]:
        raise ValueError('logical visit sequence mismatch')
    if replay > tolerance or not record['rewind_argmax']:
        status = 'REWIND_REPLAY_DIVERGENCE'
    elif full > tolerance or not record['full_split_argmax']:
        status = 'FULL_SPLIT_DIVERGENCE'
    else:
        status = 'SCOPED_NUMERICAL_MATCH'
    return dict(status=status, observer_max_abs=observer, full_split_max_abs=full, rewind_max_abs=replay, full_split_trace=traces, rewind_trace=rewinds, formal_pass=False, interpretation='First divergence and routing changes are observations, not proof of causation; no product/native acceptance.')


def main():
    if len(sys.argv) < 2:
        raise SystemExit('usage: trace_analysis.py <actual per-visit result.json> ...')
    records=[]
    for path in sys.argv[1:]:
        result=analyze(json.loads(Path(path).read_bytes()))
        records.append(dict(file=Path(path).name, **result))
    print(json.dumps(records, sort_keys=True, indent=2))

if __name__ == '__main__':
    main()
