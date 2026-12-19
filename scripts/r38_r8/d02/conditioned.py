"""R38-R8 D02: channel gates driven by a linear read-out of S0 features. CPU, numpy only.

A frozen rank-8 map U (V x) of D01 is conditioned by gates on its channels:

    U (g * (V x)),   g = 1 + F A^T

F (n x m) holds one feature vector per position, taken from the S0 routing of that position and
of nothing else; A (r x m) is fitted on the fit rows by ridge regression while U and V stay
frozen, which keeps the fit linear and closed-form:

    sum_n B_n^T B_n = (Z^T Z) * kron(U^T U, 1),  Z_n = (V x_n) tensor F_n
    sum_n B_n^T e_n = vec( sum_n ((V x_n) * (U^T e_n)) tensor F_n ),  e = the residual target.

With m = 6 summary features of the routing weights this is D02; with the 64 routing weights
themselves as features it is the per-expert coefficient map of D03.
"""
import numpy as np

RIDGE_RATIOS = (1e-4, 1e-3, 1e-2)
FEATURES = ('concentration', 'entropy', 'top1', 'gap12', 'gap23', 'log_ratio_top1_top8')


def routing_features(weights):
    """(n, 6) from the normalized S0 routing weights (n, 64, eight nonzero): concentration
    (sum of squared shares), entropy over ln 8, the top weight, the first two gaps and the log
    ratio of the first and the eighth weight."""
    top = -np.sort(-np.asarray(weights, dtype=np.float64), axis=1)[:, :8]
    share = top / top.sum(1, keepdims=True)
    return np.stack([
        (share ** 2).sum(1),
        -(share * np.log(np.maximum(share, 1e-12))).sum(1) / np.log(8),
        share[:, 0], share[:, 0] - share[:, 1], share[:, 1] - share[:, 2],
        np.log(share[:, 0] + 1e-6) - np.log(share[:, 7] + 1e-6)], 1)


def standardize(features, fit):
    """Features with the mean and the spread of the fit positions removed; a constant feature keeps unit scale."""
    mean, spread = features[fit].mean(0), features[fit].std(0)
    return (features - mean) / np.maximum(spread, 1e-6)


def gate_ridge(d, e, up, feats, ratio):
    """A (r x m) and the ridge factor: the gates 1 + F A^T of the map U (g * d) that best
    predict the residual target e on the rows given."""
    d, e, up, feats = (np.asarray(v, dtype=np.float64) for v in (d, e, up, feats))
    rank, m = d.shape[1], feats.shape[1]
    if not len(d) or not np.trace(up.T @ up) > 0:
        raise RuntimeError('the gate fit needs rows and a map of nonzero energy')
    z = (d[:, :, None] * feats[:, None, :]).reshape(len(d), rank * m)
    normal = (z.T @ z) * np.kron(up.T @ up, np.ones((m, m)))
    right = ((d * (e @ up)).T @ feats).reshape(-1)
    lam = float(ratio * np.trace(normal) / normal.shape[0])
    return np.linalg.solve(normal + lam * np.eye(rank * m), right).reshape(rank, m), lam


def gates(feats, coefficients):
    return 1.0 + np.asarray(feats, dtype=np.float64) @ coefficients.T


def gated(x, down, up, g):
    """U (g * (V x)) in float32; g is (n, r)."""
    return (((x @ down.T) * g) @ up.T).astype(np.float32)


def permuted(feats, facts, seed):
    """The features of another position of the same fit group under a seeded permutation."""
    out = np.array(feats, copy=True)
    for group in sorted(set(facts['group'].tolist())):
        idx = np.nonzero(facts['group'] == group)[0]
        out[idx] = feats[np.random.default_rng(seed).permutation(idx)]
    return out
