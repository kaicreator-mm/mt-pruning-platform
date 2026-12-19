"""R38-R8 D01: the shared harness of the three offline experiments. CPU, numpy only.

The capture of R7 holds, per captured position, the state x that K64 presented to a MoE layer
and the output of every expert of both models on x. The D nodes fit, on the fit rows of the A02
split only, a map of x to the routed difference dr = routed_T0(x) - routed_S0(x); they read the
cal rows to choose among registered candidates and the dev_probe rows once, after that choice
is committed. The features are x alone: no teacher mask, no answer, no future token.

A captured row holds eight positions: four prompt positions and four positions that predict a
response token. The first of those four is `first_response`; the other three are
`later_response`, where the D nodes are judged.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[0], HERE.parents[0] / 'a01', HERE.parents[0] / 'a02', HERE.parents[1],
           HERE.parents[1] / 'r38_r7', HERE.parents[1] / 'r38_r7' / 'a01', HERE.parents[1] / 'r38_r7' / 'b01',
           HERE.parents[1] / 'r38_r7' / 'b02', HERE.parents[1] / 'r38_r6_1'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r8_common  # noqa: E402

import capture  # noqa: E402

DIRECTIONS = r8_common.DIRECTIONS
LAYERS = r8_common.LAYERS
WIDTH = r8_common.WIDTH
PUBLISHED_SPLITS_SHA256 = 'db5cc8ba1e982f55a29fddebb263bc8fa99f24aa21685a2185c2a735170750e5'
GROUPS = ('fit', 'cal', 'dev_probe')
CLASSES = ('prompt', 'first_response', 'later_response')
BOOTSTRAP = {'resamples': 1000, 'seed': 20261218, 'unit': 'semantic family', 'level': 0.95}
MIN_FAMILIES = 20
NEAR_ZERO = 1e-3                 # a target norm below this share of the student routed norm
FAMILY_FLOOR = 1e-8              # a family target below this share of one mean position has no ratio
CAPTURE_NOISE = 1e-6              # squared-error ratio of the float16 storage noise (A01 tolerance basis)
PROMPT_KEYS = 'prompt', 'first_response', 'later_response'


def sha256_array(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def position_facts(meta, split, dataset):
    """One entry per captured position, in capture order."""
    by_key = {row['token_record_sha256']: row for row in dataset}
    facts = {'key': [], 'direction': [], 'family': [], 'group': [], 'cls': [], 'r7_split': [], 'pool': [], 'at': []}
    for row_index, row in enumerate(meta['rows']):
        flags = [bool(x) for x in row['predicts_response']]
        if len(flags) != 8 or flags != [False] * 4 + [True] * 4 or len(row['positions']) != 8:
            raise RuntimeError('a captured row is not four prompt and four response positions')
        training = by_key[row['token_record_sha256'] if 'token_record_sha256' in row else row['row']]
        assigned = split['rows'][training['token_record_sha256']]
        if not assigned['captured'] or training['direction'] != row['direction']:
            raise RuntimeError('the capture row %s is not the dataset row of its group' % row['row'][:12])
        seen_first = False
        for offset, predicts in enumerate(flags):
            cls = 'prompt'
            if predicts:
                cls = 'first_response' if not seen_first else 'later_response'
                seen_first = True
            facts['key'].append(training['token_record_sha256'])
            facts['direction'].append(row['direction'])
            facts['family'].append(training['semantic_family_id'])
            facts['group'].append(assigned['group'])
            facts['cls'].append(cls)
            facts['r7_split'].append(assigned['r7_split'])
            facts['pool'].append(row['pool'])
            facts['at'].append(row['positions'][offset])
    return {name: np.asarray(values, dtype=object) for name, values in facts.items()}


def load(layer, facts):
    """x, the routed difference, the student routed output and the S0 routing of one layer, beside
    the position facts."""
    state = capture.read_layer(layer)
    student = capture.student(state)
    target = capture.target(state)
    return {'layer': int(layer), 'x': state['f']['X'], 'student': student, 'dr': target - student,
            'target': target, 'facts': facts, 'shared_dr': capture.delta_shared(state),
            'weights': state['student_weights'], 'ids': state['student_ids']}


def split_of():
    """The published assignment, rebuilt and verified, with the capture positions and the dataset rows."""
    import dataset_factory
    import splits as split_module
    rows, manifest = dataset_factory.load_dataset(1)
    meta = capture.positions_meta()
    split = split_module.build(rows, meta)
    if split_module.digest(split) != PUBLISHED_SPLITS_SHA256:
        raise RuntimeError('the split built on this host is not the published one')
    return meta, split, rows


def select(facts, group, cls=None, direction=None):
    """The positions of one fit group, optionally of one position class and one direction."""
    mask = facts['group'] == group
    if cls is not None:
        mask &= facts['cls'] == cls
    if direction is not None:
        mask &= facts['direction'] == direction
    return np.nonzero(mask)[0]


def ridge(x, y, ratio):
    """The full ridge map W (out x in), without an intercept; the ratio scales the mean diagonal
    of x^T x. Returns W, the gram matrix and the ridge factor."""
    width = x.shape[1]
    gram = x.T @ x
    if len(x) == 0 or not np.trace(gram) > 0:
        raise RuntimeError('the fit positions are empty or carry no energy')
    lam = float(ratio * np.trace(gram) / width)
    return np.linalg.solve(gram + lam * np.eye(width, dtype=np.float64), x.T @ y).T, gram, lam


def reduced_basis(w, gram, lam):
    """The singular decomposition of W (x^T x + lam I)^(1/2) and the inverse root: what the
    reduced-rank ridge solution of every rank is cut from."""
    width = w.shape[1]
    values, vectors = np.linalg.eigh(gram + lam * np.eye(width, dtype=np.float64))
    if values.min() <= 0:
        raise RuntimeError('the ridge factor is not positive definite')
    root = (vectors * np.sqrt(values)) @ vectors.T            # (x^T x + lam I)^(1/2), symmetric
    inverse = (vectors / np.sqrt(values)) @ vectors.T
    left, singular, right = np.linalg.svd(w @ root, full_matrices=False)
    return left, singular, right, inverse


def truncate(left, singular, right, inverse, rank):
    """The rank-r map nearest to W in the metric of its ridge problem: V (r x in) and U (out x r)."""
    scale = np.sqrt(singular[:rank])
    return (scale[:, None] * right[:rank]) @ inverse, left[:, :rank] * scale


def low_rank(w, gram, lam, rank):
    """Reduced-rank ridge regression in one call."""
    return truncate(*reduced_basis(w, gram, lam), rank)


def predict(x, down, up):
    """U (V x): (n, out)."""
    return (x @ down.T) @ up.T


def effective_rank(matrix):
    """exp of the entropy of the normalized singular values."""
    singular = np.linalg.svd(np.asarray(matrix, dtype=np.float64), compute_uv=False)
    share = singular[singular > 0] ** 2
    share = share / share.sum()
    return float(np.exp(-(share * np.log(share)).sum()))


def family_values(residual, target, families):
    """The error ratio of every family: sum of squared residuals over sum of squared targets. A
    family whose whole target in the subset is below FAMILY_FLOOR of the energy of one mean
    position has no ratio and is left out (a position where the two models routed alike)."""
    unique, inverse = np.unique(families, return_inverse=True)
    resid = np.bincount(inverse, weights=(residual ** 2).sum(1), minlength=len(unique))
    total = np.bincount(inverse, weights=(target ** 2).sum(1), minlength=len(unique))
    keep = total >= FAMILY_FLOOR * max(float((target ** 2).sum()) / max(len(target), 1), 1e-300)
    return unique[keep], resid[keep] / total[keep]


def interval(values, seed=BOOTSTRAP['seed'], resamples=BOOTSTRAP['resamples']):
    """The percentile interval of the mean over resampled families; None below three families."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 3:
        return None
    draw = np.random.default_rng(seed).integers(0, len(values), (resamples, len(values)))
    means = values[draw].mean(1)
    tail = (1 - BOOTSTRAP['level']) / 2
    return [float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))]


def scores(y_true, predictions, idx, facts, references=('zero', 'constant')):
    """Per predictor, on the positions idx: pooled and family-mean error ratios, absolute
    errors, and the paired difference to each reference with its family interval. A predictor
    given as None is the zero compensation."""
    target = y_true[idx]
    total = float((target ** 2).sum())
    families = facts['family'][idx]
    if not len(idx):
        return {'positions': 0, 'families': 0, 'families_averaged': 0, 'target_norm2_mean': 0.0, 'predictors': {}}
    out = {'positions': int(len(idx)), 'families': int(len(set(families.tolist()))),
           'target_norm2_mean': total / max(len(idx), 1), 'predictors': {}}
    table = {}
    for name, value in predictions.items():
        resid = (value[idx] - target) if value is not None else target
        names, ratios = family_values(resid, target, families)
        table[name] = (names, ratios)
        if name == 'zero' or 'families_averaged' not in out:
            out['families_averaged'] = int(len(names))
        out['predictors'][name] = {
            'ratio': float((resid ** 2).sum() / total) if total > 0 else None,
            'family_mean_ratio': float(ratios.mean()), 'residual_norm2_mean': float((resid ** 2).sum()) / max(len(idx), 1)}
    for name in predictions:
        for reference in references:
            if reference not in table or name == reference or not np.array_equal(table[name][0], table[reference][0]):
                continue
            difference = table[name][1] - table[reference][1]
            out['predictors'][name]['minus_' + reference] = {
                'family_mean': float(difference.mean()), 'interval': interval(difference)}
    return out


def perturbation(value, student, mask):
    """What a predictor adds where the target is near zero: |prediction| / |student output|."""
    if not mask.any():
        return {'positions': 0}
    share = np.linalg.norm(value[mask], axis=1) / np.maximum(np.linalg.norm(student[mask], axis=1), 1e-30)
    return {'positions': int(mask.sum()), 'mean': float(share.mean()), 'max': float(share.max())}


def near_zero(dr, student):
    return np.linalg.norm(dr, axis=1) < NEAR_ZERO * np.maximum(np.linalg.norm(student, axis=1), 1e-30)


def by_subset(y_true, predictions, facts, group, directions=DIRECTIONS, references=('zero', 'constant')):
    """scores for every direction and position class of one fit group, and for all its positions."""
    table = {}
    for cls in (None,) + CLASSES:
        for direction in (None,) + tuple(directions):
            idx = select(facts, group, cls, direction)
            if len(idx):
                table['%s:%s' % (cls or 'all', direction or 'both')] = scores(
                    y_true, predictions, idx, facts, references)
    return table


def facts_summary(facts, group):
    idx = select(facts, group)
    return {'positions': int(len(idx)), 'rows': int(len(set(facts['key'][idx].tolist()))),
            'families': int(len(set(facts['family'][idx].tolist()))),
            'by_direction': {d: int((facts['direction'][idx] == d).sum()) for d in DIRECTIONS},
            'by_class': {c: int((facts['cls'][idx] == c).sum()) for c in CLASSES},
            'families_by_direction': {d: len(set(facts['family'][select(facts, group, None, d)].tolist()))
                                      for d in DIRECTIONS}}


def groups_are_disjoint(facts):
    """No semantic family and no row in two fit groups (the A02 audit, read on the capture)."""
    problems = []
    for name in ('family', 'key'):
        seen = {}
        for value, group in zip(facts[name].tolist(), facts['group'].tolist()):
            if value in seen and seen[value] != group:
                problems.append('%s %s in %s and %s' % (name, str(value)[:16], seen[value], group))
            seen.setdefault(value, group)
    return problems


def clear(value):
    """numpy scalars and arrays as JSON values."""
    if isinstance(value, dict):
        return {str(k): clear(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clear(v) for v in value]
    if isinstance(value, np.ndarray):
        return clear(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError('a nonfinite value would be written')
    return value


def dump(value):
    return json.dumps(clear(value), sort_keys=True, indent=1, allow_nan=False) + '\n'
