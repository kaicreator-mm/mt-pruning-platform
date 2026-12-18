"""R38-R7 B01: the direction-specific swap reading of the same-state capture (numpy only).

Usage: same_state_direction.py OUT_NAME VERSION [SOURCE_COMMIT]

The frozen reading (same_state_analyze.py) proposes a swap only when the same-state error
falls by at least two percent in each direction. Its result of 2026-12-18 holds, in layer 31,
deleted experts whose restoration is specific to zh-my, which a rule for both directions
cannot propose. This second reading searches the same terminal batch r38-r7-b01-same-state-vVERSION
for the target direction zh-my: every swap of one K64 slot for one deleted K128 expert,
simulated as in the frozen reading, ranked by its fit gain in the target direction. A layer
proposes the best-ranked swap whose validation error falls by at least MIN_GAIN in the
target direction, while the error of the other direction rises by at most one percent of
its own value (where it is zero it may not rise); at most one swap per layer and PER_MODEL
per model form one candidate, E2.

The rule was registered in README section 5 on 2026-12-18, after the restoration gains of
the first reading were seen and before any swap was evaluated here. Its test is the
R7-GATE-v1 screen of B03, unchanged. The same-state error is a local proxy; nothing is
adopted here and no text is read. One no-replay output r38-r7-b01-same-state-directional-vN.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common
import same_state_analyze as base

np = base.np
ROOT = base.ROOT
STATUS = 'R38_R7_B01_DIRECTIONAL_SWAP_DIAGNOSIS_SEE_FROZEN_READING'
OUT = 'r38-r7-b01-same-state-directional-v%d'
TARGET, OTHER = 'zh-my', 'my-zh'
MIN_GAIN, MIN_OTHER, SHORTLIST, PER_MODEL = 0.05, -0.01, 50, 2
RULE = ('for the target direction zh-my, a swap of one slot for one deleted expert ranked by '
        'its fit gain in the target direction is proposed when the validation error falls by '
        'at least five percent in the target direction and rises by at most one percent in '
        'my-zh; at most one swap per layer and two per model; one candidate E2; its test is '
        'paired native generation on SCREEN-64 under R7-GATE-v1')


def capture(version, source_commit=None):
    """The terminal capture and its receipt, checked as in the frozen reading."""
    source, chain = base.terminal(base.BATCHES['same-state'] % version)
    if source_commit is not None and chain['source_commit'] != source_commit:
        raise SystemExit('the batch belongs to another commit')
    receipt = json.loads((source / 'worker_receipt.json').read_bytes())
    meta = json.loads((source / 'positions.json').read_bytes())['rows']
    if (receipt['status'] != 'COMPLETE' or receipt['positions'] != sum(len(m['positions']) for m in meta)
            or common.mw.l02_worker.sha256_file(source / 'positions.json') != receipt['positions_sha256']):
        raise SystemExit('the capture receipt does not describe its positions')
    return source, chain, receipt, meta


def swap_search(layer, select):
    """Every swap of one slot for one deleted expert, ranked by its fit gain in the target
    direction; the layer proposes the best-ranked swap whose validation gain passes MIN_GAIN
    in the target direction and MIN_OTHER in the other."""
    errors = {name: {d: layer.error(layer.arms['student'], select[name][d]) for d in base.DIRECTIONS}
              for name in base.SPLITS}

    def measure(value, name):
        error = {d: layer.error(value, select[name][d]) for d in base.DIRECTIONS}
        return error, {d: base.gain(errors[name][d], error[d]) for d in base.DIRECTIONS}

    ranked = []
    for expert in layer.deleted:
        for slot in range(64):
            _, fit = measure(layer.swapped(slot, expert), 'fit')
            ranked.append((fit[TARGET], slot, expert, fit))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
    proposal = None
    for _, slot, expert, fit in ranked[:SHORTLIST]:
        error, validation = measure(layer.swapped(slot, expert), 'validation')
        if validation[TARGET] >= MIN_GAIN and error[OTHER] <= errors['validation'][OTHER] * (1 - MIN_OTHER):
            proposal = {'slot': slot, 'retained_expert': int(layer.mask[slot]), 'expert': expert,
                        'fit_gain': fit, 'validation_gain': validation, 'validation_error': error}
            break
    return {'target': TARGET, 'evaluated': len(ranked),
            'best_fit': [{'slot': slot, 'expert': expert, 'fit_gain': fit}
                         for _, slot, expert, fit in ranked[:10]],
            'proposal': proposal}


def derive(version, source_commit=None):
    source, chain, receipt, meta = capture(version, source_commit)
    split, direction, _, _ = base.position_table(meta)
    select = base.selections(split, direction)
    layers = {}
    for name in sorted(receipt['layers'], key=int):
        facts, floats = receipt['layers'][name], {}
        for array in base.ARRAYS:
            path = source / ('layer-%02d-%s.npy' % (int(name), array))
            if common.mw.l02_worker.sha256_file(path) != facts['files'][path.name]['sha256']:
                raise SystemExit('array drift: ' + path.name)
            floats[array] = np.load(path).astype(np.float32)
        state = base.Layer(floats, facts['mask'])
        layers[name] = {'E_student': {name_: {d: state.error(state.arms['student'], select[name_][d])
                                              for d in base.DIRECTIONS} for name_ in base.SPLITS},
                        'swaps': swap_search(state, select)}
        print(json.dumps({'layer': name, 'swap': layers[name]['swaps']['proposal'] is not None}), flush=True)
        del state, floats
    proposed = sorted(((name, facts['swaps']['proposal']) for name, facts in layers.items()
                       if facts['swaps']['proposal'] is not None),
                      key=lambda item: -item[1]['validation_gain'][TARGET])
    return {'status': STATUS, 'batch': chain['batch'], 'source_commit': chain['source_commit'],
            'rows': receipt['rows'], 'positions': receipt['positions'],
            'target': TARGET, 'rule': RULE,
            'thresholds': {'min_gain': MIN_GAIN, 'min_other': MIN_OTHER, 'shortlist': SHORTLIST,
                           'per_model': PER_MODEL},
            'layers': layers,
            'replacement_candidate': {
                'proposed': bool(proposed),
                'layers': [{'layer': name, **{k: p[k] for k in ('slot', 'retained_expert', 'expert')}}
                           for name, p in proposed[:PER_MODEL]],
                'rule': RULE},
            'router_calibration': {'proposed': False, 'layers': []},
            'promotion_eligible': False,
            'note': 'Same-state errors are local proxies on the state of K64, not translation quality; '
                    'the rule was fixed for the target direction after the first reading was seen'}, layers


def main():
    if len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)
    if np is None:
        raise SystemExit('numpy is required for this analysis')
    out_name, version = sys.argv[1], int(sys.argv[2])
    out = ROOT / out_name
    if out.exists():
        raise SystemExit('output exists; no replay')
    result, _ = derive(version, sys.argv[3] if len(sys.argv) == 4 else None)
    out.mkdir(mode=0o700)
    common.mw.write_new(out / 'actual-results.json', result)
    print(json.dumps({'replacement': result['replacement_candidate']}, sort_keys=True, indent=1))


if __name__ == '__main__':
    sys.exit(main())
