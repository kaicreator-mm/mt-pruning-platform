"""Fixed two-step FFN budget partition; pure CPU math, no model access."""
import numpy as np


def split_budget(h0, x0, ids, weights, routed, shared, normalize):
    h0, x0, ids, weights = map(np.asarray, (h0, x0, ids, weights))
    assert h0.shape == x0.shape and h0.ndim == 2 and h0.shape[0] > 0
    assert ids.shape == weights.shape == (h0.shape[0], 8)
    assert np.issubdtype(ids.dtype, np.integer) and (ids >= 0).all()
    assert all(len(set(row)) == 8 for row in ids)
    assert np.isfinite(h0).all() and np.isfinite(x0).all()
    assert np.isfinite(weights).all() and (weights >= 0).all()
    assert np.allclose(weights.sum(1), 2.826, atol=1e-6, rtol=1e-6)
    a, b = ids[:, :4], ids[:, 4:]
    wa, wb = weights[:, :4], weights[:, 4:]
    s0 = shared(x0)
    first = routed(x0, a, wa) + .5 * s0
    x1 = normalize(h0 + first)
    candidate = first + routed(x1, b, wb) + .5 * shared(x1)
    control = routed(x0, a, wa) + routed(x0, b, wb) + s0
    assert all(t.shape == x0.shape and np.isfinite(t).all()
               for t in (s0, first, x1, candidate, control))
    return candidate, control


def proxy_gate(dev, protected):
    """Strict historical-cohort screen, not deployment admission."""
    assert set(dev) == {'zh-my', 'my-zh'} and set(protected) == {'my-zh'}
    assert all(x['n'] == 16 for x in dev.values())
    assert protected['my-zh']['n'] == 8
    all_stats = list(dev.values()) + list(protected.values())
    assert all(np.isfinite([x['relative_gain'], x['max_relative_worsening']]).all()
               for x in all_stats)
    return bool(all(x['relative_gain'] >= .01 and x['max_relative_worsening'] <= .05
                    for x in dev.values())
                and protected['my-zh']['relative_gain'] >= 0
                and protected['my-zh']['max_relative_worsening'] <= .05)


def self_test():
    rng = np.random.default_rng(127)
    n, width = 12, 9
    h0 = rng.normal(size=(n, width))
    norm = lambda h: h / np.sqrt(np.mean(h*h, axis=1, keepdims=True) + 1e-5)
    x0 = norm(h0)
    ids = np.array([rng.choice(16, 8, replace=False) for _ in range(n)])
    w = rng.uniform(.1, 1, (n, 8)); w = w / w.sum(1, keepdims=True) * 2.826
    matrices = rng.normal(size=(16, width, width)) * .1
    shared_matrix = rng.normal(size=(width, width)) * .1
    calls = []
    def routed(x, i, v):
        calls.append((x.copy(), i.copy(), v.copy()))
        return np.einsum('ni,nkij,nk->nj', x, matrices[i], v)
    shared = lambda x: x @ shared_matrix
    cand, control = split_budget(h0, x0, ids, w, routed, shared, norm)
    expected = np.einsum('ni,nkij,nk->nj', x0, matrices[ids], w) + shared(x0)
    assert np.allclose(control, expected, atol=1e-12)
    assert len(calls) == 4 and np.array_equal(calls[0][1], ids[:, :4])
    assert np.array_equal(calls[1][1], ids[:, 4:])
    assert np.array_equal(calls[0][2], w[:, :4]) and np.array_equal(calls[1][2], w[:, 4:])
    assert np.allclose(calls[1][0], norm(h0 + routed(x0, ids[:, :4], w[:, :4]) + .5 * shared(x0)))
    assert not np.allclose(cand, control)
    def reject(fn):
        try: fn()
        except AssertionError: return
        raise AssertionError('invalid fixture admitted')
    dup = ids.copy(); dup[:, 4] = dup[:, 0]
    reject(lambda: split_budget(h0, x0, dup, w, routed, shared, norm))
    reject(lambda: split_budget(h0, x0, ids, w*2, routed, shared, norm))
    nan = h0.copy(); nan[0, 0] = np.nan
    reject(lambda: split_budget(nan, x0, ids, w, routed, shared, norm))
    stats = lambda n, gain, worst: dict(n=n, relative_gain=gain, max_relative_worsening=worst)
    dev = {'zh-my': stats(16,.02,.04), 'my-zh': stats(16,.01,.05)}
    protect = {'my-zh': stats(8,0,.05)}
    assert proxy_gate(dev, protect)
    assert not proxy_gate(dict(dev, **{'my-zh':stats(16,.009,.04)}), protect)
    assert not proxy_gate(dict(dev, **{'my-zh':stats(16,.02,.051)}), protect)
    assert not proxy_gate(dev, {'my-zh':stats(8,-.001,.04)})
    reject(lambda: proxy_gate({}, protect))
    reject(lambda: proxy_gate(dev, {'my-zh':stats(0,.2,0)}))
    reject(lambda: proxy_gate(dev, {'my-zh':stats(8,np.nan,0)}))
    print('PASS: split identity, mass/IDs, state update, invalid inputs; gate positive, 3 negative, 3 malformed')


if __name__ == '__main__':
    self_test()
