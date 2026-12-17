"""R38-R7 B01: the frozen reading of the same-state expert capture (numpy only, torch-free).

Usage: same_state_analyze.py OUT_NAME VERSION [SOURCE_COMMIT]

Reads the terminal batch r38-r7-b01-same-state-vVERSION and applies the reading that README
section 5 froze on 2026-12-18, before the batch ran. On the state X that K64 presented to its
MoE, the teacher target T is the K128 routing and the K128 experts applied to X; an error is
the mean of |T - R| / |T| over the positions of one split and direction.

  reported      the deleted share of the teacher routing weight, the overlap of the student
                selection with the teacher selection in K128 ids, the error of the K64 layer,
                the same under the teacher routing restricted to the retained ids with the K128
                expert functions, the drift of every retained expert from its K128 original, and
                the restoration gain of every deleted expert;
  replacement   a swap of one K64 slot for one deleted K128 expert, simulated with the router
                row and the expert function the swapped model would hold, ranked on the fit
                split; proposed for a layer when the validation error falls by at least two
                percent of the K64 error in each direction and rises in neither; at most two
                layers per model;
  router        a shift of one routing bias by +0.02 or -0.02, greedy on the fit split in at
                most four steps per layer; proposed when the validation error falls by at least
                one percent in each direction and rises in neither.

The same-state error is a local proxy. Nothing is adopted here and no text is read.
"""
import json
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:               # the usage message must still print on a host without numpy
    np = None

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent, HERE.parent / 'b02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common
from b02_worker import terminal
from same_state_worker import BATCHES, SCALE, TOP_K

ROOT = common.mw.ROOT
STATUS = 'R38_R7_B01_SAME_STATE_DIAGNOSIS_SEE_FROZEN_READING'
ARRAYS = ('Ps', 'Pt', 'Ys', 'Yt', 'Ws', 'bs', 'Wt', 'bt')
BIAS_SHIFTS, BIAS_STEPS, BIAS_MIN_GAIN = (0.02, -0.02), 4, 0.01
SWAP_MIN_GAIN, SWAP_SHORTLIST, SWAPS_PER_MODEL = 0.02, 50, 2
DIRECTIONS, SPLITS = ('my-zh', 'zh-my'), ('fit', 'validation')


def routing(score, probability, allowed, top_k=TOP_K):
    """The pinned routing decision of `score` over the allowed experts, with the weights taken
    from `probability`, renormalized: (positions, top_k) indices and weights."""
    masked = np.where(np.asarray(allowed)[None, :], score, -np.inf)
    ids = np.argpartition(-masked, top_k - 1, axis=1)[:, :top_k]
    weights = np.take_along_axis(probability, ids, axis=1).astype(np.float64)
    return ids, weights / (weights.sum(1, keepdims=True) + 1e-20) * SCALE


def weights_matrix(ids, weights, experts):
    """The routing decision as one row of weights per position."""
    out = np.zeros((ids.shape[0], experts), np.float32)
    np.put_along_axis(out, ids, weights.astype(np.float32), axis=1)
    return out


def reconstruct(weights, table, replace=None):
    """The routed sum: for every position the sum of weight times expert output. `table` holds
    one output row per expert; `replace` is (expert, row) and stands in for that expert."""
    out = np.zeros(weights.shape[:1] + table.shape[2:], np.float32)
    for expert in np.nonzero(weights.any(0))[0]:
        rows = np.nonzero(weights[:, expert])[0]
        row = table[expert] if replace is None or expert != replace[0] else replace[1]
        out[rows] += weights[rows, expert:expert + 1] * row[rows]
    return out


def relative_error(target, rebuilt, selection):
    """Mean of |T - R| / |T| over the selected positions."""
    gap = np.linalg.norm((target - rebuilt)[selection], axis=1)
    return float(np.mean(gap / np.maximum(np.linalg.norm(target[selection], axis=1), 1e-30)))


def gain(before, after):
    """Relative fall of an error; 0 where there was no error."""
    return (before - after) / before if before > 0 else 0.0


def position_table(meta):
    """One row per captured position, in capture order: the split, the direction, the pool and
    whether the position predicts a response token. Rows sorted by token-record hash inside
    each direction alternate between the fit and the validation split."""
    rows = [(row['row'], row['direction'], row['pool'], predicts)
            for row in meta for predicts in row['predicts_response']]
    split = np.empty(len(rows), dtype=object)
    direction = np.array([r[1] for r in rows], dtype=object)
    pool = np.array([r[2] for r in rows], dtype=object)
    response = np.array([bool(r[3]) for r in rows])
    positions = {}
    for at, row in enumerate(rows):
        positions.setdefault((row[1], row[0]), []).append(at)
    for name in sorted({row[1] for row in rows}):
        for rank, key in enumerate(sorted(key for d, key in positions if d == name)):
            for at in positions[(name, key)]:                 # every position of a row shares its split
                split[at] = 'fit' if rank % 2 == 0 else 'validation'
    return split, direction, pool, response


def selections(split, direction):
    """{split: {direction or 'both': boolean positions}}."""
    out = {}
    for name in SPLITS:
        out[name] = {d: (split == name) & (direction == d) for d in DIRECTIONS}
        out[name]['both'] = split == name
    return out


class Layer:
    """The captured arrays of one layer and the reconstructions the reading compares."""

    def __init__(self, floats, mask):
        self.f, self.mask = floats, np.asarray(mask)
        self.retained = np.zeros(128, bool)
        self.retained[self.mask] = True
        self.deleted = [int(e) for e in np.nonzero(~self.retained)[0]]
        self.student_score = floats['Ps'] + floats['bs'][None, :]
        self.teacher_score = floats['Pt'] + floats['bt'][None, :]
        self.student = weights_matrix(*routing(self.student_score, floats['Ps'], np.ones(64, bool)), 64)
        teacher_ids, _ = routing(self.teacher_score, floats['Pt'], np.ones(128, bool))
        self.teacher = weights_matrix(*routing(self.teacher_score, floats['Pt'], np.ones(128, bool)), 128)
        self.target = reconstruct(self.teacher, floats['Yt'])
        self.original = floats['Yt'][self.mask]            # the K128 expert of every K64 slot
        restricted = weights_matrix(*routing(self.teacher_score, floats['Pt'], self.retained), 128)
        self.arms = {'student': reconstruct(self.student, floats['Ys']),
                     'student_routing_teacher_functions': reconstruct(self.student, self.original),
                     'teacher_routing_retained': reconstruct(restricted, floats['Yt'])}
        self.chosen = np.zeros((len(floats['Ps']), 128), bool)
        np.put_along_axis(self.chosen, teacher_ids, True, axis=1)
        self.same = np.zeros((len(floats['Ps']), 128), bool)
        np.put_along_axis(self.same, self.mask[np.argpartition(-self.student_score, TOP_K - 1, axis=1)[:, :TOP_K]],
                          True, axis=1)

    def error(self, rebuilt, take):
        return relative_error(self.target, rebuilt, take)

    def routed(self, score, probability, table, replace=None):
        """The K64 layer under one routing decision of its 64 slots."""
        decision = weights_matrix(*routing(score, probability, np.ones(64, bool)), 64)
        return reconstruct(decision, table, replace=replace)

    def swapped(self, slot, expert):
        """The K64 layer after slot `slot` holds the router row and the expert of the deleted
        K128 expert `expert`: the swapped model, simulated on the same state."""
        score, probability = self.student_score.copy(), self.f['Ps'].copy()
        score[:, slot], probability[:, slot] = self.teacher_score[:, expert], self.f['Pt'][:, expert]
        return self.routed(score, probability, self.f['Ys'], replace=(slot, self.f['Yt'][expert]))

    def biased(self, shifts):
        """The K64 layer under routing biases moved by `shifts` [(slot, delta)]."""
        score = self.student_score.copy()
        for slot, delta in shifts:
            score[:, slot] += delta
        return self.routed(score, self.f['Ps'], self.f['Ys'])


def report(layer, select):
    """The measurements of one layer by split and direction, the retained-expert drift and the
    restoration gain of every deleted expert."""
    by_split = {}
    for name in SPLITS:
        by_split[name] = {}
        for direction in DIRECTIONS + ('both',):
            take = select[name]['both'] if direction == 'both' else select[name][direction]
            if not take.any():                                  # a direction without positions here
                by_split[name][direction] = {'positions': 0}
                continue
            by_split[name][direction] = dict(
                positions=int(take.sum()),
                deleted_mass=float(layer.teacher[:, ~layer.retained][take].sum(1).mean() / SCALE),
                selection_overlap=float((layer.chosen & layer.same)[take].sum(1).mean() / TOP_K),
                **{'E_' + key: layer.error(value, take) for key, value in layer.arms.items()})
    norms = np.linalg.norm(layer.f['Ys'], axis=2) * np.linalg.norm(layer.original, axis=2)
    drift = {}
    for slot in range(64):
        rows = np.nonzero(layer.student[:, slot])[0]
        drift[str(slot)] = {
            'expert': int(layer.mask[slot]), 'mean_weight': float(layer.student[:, slot].mean() / SCALE),
            'cosine_to_k128': (float(np.mean((layer.f['Ys'][slot, rows] * layer.original[slot, rows]).sum(1)
                                             / np.maximum(norms[slot, rows], 1e-30))) if len(rows) else None),
            'relative_difference': (float(np.mean(np.linalg.norm(layer.f['Ys'][slot, rows] - layer.original[slot, rows], axis=1)
                                                 / np.maximum(np.linalg.norm(layer.original[slot, rows], axis=1), 1e-30)))
                                    if len(rows) else None)}
    restoration = {}
    for expert in layer.deleted:
        allowed = layer.retained.copy()
        allowed[expert] = True
        value = reconstruct(weights_matrix(*routing(layer.teacher_score, layer.f['Pt'], allowed), 128), layer.f['Yt'])
        restoration[str(expert)] = {
            name: {d: gain(by_split[name][d]['E_teacher_routing_retained'], layer.error(value, select[name][d]))
                   if by_split[name][d]['positions'] else None for d in DIRECTIONS} for name in SPLITS}
    return by_split, drift, restoration


def swap_search(layer, select):
    """Every swap of one slot for one deleted expert, ranked by its fit gain in the weaker
    direction; the layer proposes the best-ranked swap whose validation error falls by at
    least SWAP_MIN_GAIN in each direction and rises in neither."""
    base = {name: {d: layer.error(layer.arms['student'], select[name][d]) for d in DIRECTIONS} for name in SPLITS}

    def gains(value, name):
        return {d: gain(base[name][d], layer.error(value, select[name][d])) for d in DIRECTIONS}

    ranked = []
    for expert in layer.deleted:
        for slot in range(64):
            value = gains(layer.swapped(slot, expert), 'fit')
            ranked.append((min(value.values()), slot, expert, value))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
    proposal = None
    for _, slot, expert, fit in ranked[:SWAP_SHORTLIST]:
        validation = gains(layer.swapped(slot, expert), 'validation')
        if all(v >= SWAP_MIN_GAIN for v in validation.values()):
            proposal = {'slot': slot, 'retained_expert': int(layer.mask[slot]), 'expert': expert,
                        'fit_gain': fit, 'validation_gain': validation,
                        'mean_validation_gain': sum(validation.values()) / len(DIRECTIONS)}
            break
    return {'evaluated': len(ranked),
            'best_fit': [{'slot': slot, 'expert': expert, 'fit_gain': fit} for _, slot, expert, fit in ranked[:10]],
            'proposal': proposal}


def bias_search(layer, select):
    """Greedy single-bias shifts on the fit split, at most BIAS_STEPS; proposed when the
    validation error falls by at least BIAS_MIN_GAIN in each direction and rises in neither."""
    base = {name: {d: layer.error(layer.arms['student'], select[name][d]) for d in DIRECTIONS} for name in SPLITS}
    shifts, current = [], dict(base['fit'])
    for _ in range(BIAS_STEPS):
        best = None
        for slot in range(64):
            for delta in BIAS_SHIFTS:
                value = layer.biased(shifts + [(slot, delta)])
                fit = {d: gain(current[d], layer.error(value, select['fit'][d])) for d in DIRECTIONS}
                if min(fit.values()) > 0 and (best is None or min(fit.values()) > best[0]):
                    best = (min(fit.values()), slot, delta, {d: layer.error(value, select['fit'][d]) for d in DIRECTIONS})
        if best is None:
            break
        shifts.append((best[1], best[2]))
        current = best[3]
    validation = {d: gain(base['validation'][d], layer.error(layer.biased(shifts), select['validation'][d]))
                  for d in DIRECTIONS} if shifts else {d: 0.0 for d in DIRECTIONS}
    return {'shifts': [{'slot': slot, 'expert': int(layer.mask[slot]), 'delta': delta} for slot, delta in shifts],
            'validation_gain': validation,
            'proposed': bool(shifts) and all(v >= BIAS_MIN_GAIN for v in validation.values())}


def derive(version, source_commit=None):
    source, chain = terminal(BATCHES['same-state'] % version)
    if source_commit is not None and chain['source_commit'] != source_commit:
        raise SystemExit('the batch belongs to another commit')
    receipt = json.loads((source / 'worker_receipt.json').read_bytes())
    if (receipt['status'] != 'COMPLETE' or receipt['positions'] != sum(
            len(m['positions']) for m in json.loads((source / 'positions.json').read_bytes())['rows'])
            or common.mw.l02_worker.sha256_file(source / 'positions.json') != receipt['positions_sha256']):
        raise SystemExit('the capture receipt does not describe its positions')
    split, direction, _, _ = position_table(json.loads((source / 'positions.json').read_bytes())['rows'])
    select = selections(split, direction)
    layers = {}
    for name in sorted(receipt['layers'], key=int):
        facts, floats = receipt['layers'][name], {}
        for array in ARRAYS:
            path = source / ('layer-%02d-%s.npy' % (int(name), array))
            if common.mw.l02_worker.sha256_file(path) != facts['files'][path.name]['sha256']:
                raise SystemExit('array drift: ' + path.name)
            floats[array] = np.load(path).astype(np.float32)
        state = Layer(floats, facts['mask'])
        by_split, drift, restoration = report(state, select)
        layers[name] = {'rebuilt_relative_gap': facts['rebuilt_relative_gap'], 'by_split': by_split,
                        'retained_expert_drift': drift, 'restoration_gain': restoration,
                        'swaps': swap_search(state, select), 'bias': bias_search(state, select)}
        print(json.dumps({'layer': name, 'E_student': layers[name]['by_split']['validation']['both']['E_student'],
                          'swap': layers[name]['swaps']['proposal'] is not None,
                          'bias': layers[name]['bias']['proposed']}), flush=True)
        del state, floats
    proposed = sorted(((name, facts['swaps']['proposal']) for name, facts in layers.items()
                       if facts['swaps']['proposal'] is not None),
                      key=lambda item: -item[1]['mean_validation_gain'])
    biased = [name for name in sorted(layers, key=int) if layers[name]['bias']['proposed']]
    return {'status': STATUS, 'batch': chain['batch'], 'source_commit': chain['source_commit'],
            'rows': receipt['rows'], 'positions': receipt['positions'],
            'split_rule': 'rows sorted by token-record hash inside each direction alternate between fit and validation',
            'positions_by_split': {name: {d: int(select[name][d].sum()) for d in DIRECTIONS} for name in SPLITS},
            'layers': layers,
            'replacement_candidate': {
                'proposed': bool(proposed),
                'layers': [{'layer': name, **{k: p[k] for k in ('slot', 'retained_expert', 'expert')}}
                           for name, p in proposed[:SWAPS_PER_MODEL]],
                'rule': 'at most one validated swap per layer and two per model; one whole-model candidate '
                        'may be built; its test is paired native generation on SCREEN-64'},
            'router_calibration': {'proposed': bool(biased),
                                   'layers': [{'layer': name, 'shifts': layers[name]['bias']['shifts'],
                                               'validation_gain': layers[name]['bias']['validation_gain']}
                                              for name in biased]},
            'promotion_eligible': False,
            'note': 'Same-state errors are local proxies on the state of K64, not translation quality; '
                    'the teacher trajectory itself was not recorded.'}, layers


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
    print(json.dumps({'replacement': result['replacement_candidate'], 'router': result['router_calibration']},
                     sort_keys=True, indent=1))


if __name__ == '__main__':
    sys.exit(main())
