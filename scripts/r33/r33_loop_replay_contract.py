"""L06 trace/route contracts. No model I/O except supplied capture path."""
import struct
import numpy as np


def read_trace(path, q, layers, selected):
    """Read the existing R32 capture format, rejecting incomplete or malformed states."""
    data = path.read_bytes()
    n, prefix = len(q['prompt_ids']), q['prefix']
    assert n > 0 and prefix and all(0 <= t < 120832 for t in prefix)
    assert len(set(layers)) == len(layers) > 0
    assert selected and list(selected) == sorted(set(selected))
    assert all(0 <= t < len(prefix) for t in selected)
    selected = set(selected)
    off = 0
    def take(count):
        nonlocal off
        assert count >= 0 and off + count <= len(data), 'truncated capture'
        start = off
        off += count
        return start
    def ints(count):
        return struct.unpack_from('<' + str(count) + 'i', data, take(4*count))
    assert ints(6) == (0x52333231, 120832, n, n+len(prefix), 64, 1)
    dims = {'ffn_norm':2048, 'ffn_moe_out':2048, 'ffn_moe_topk':8,
            'ffn_moe_weights_scaled':8, 'l_out':2048}
    want = {f'{tag}-{l}':width for l in layers for tag,width in dims.items()}
    pos, out, losses = 0, [], []
    while True:
        a, = ints(1)
        if a == -1:
            break
        k, nt = ints(2)
        assert a == pos and nt == 378 and pos < n + len(prefix)
        assert k == (min(32,n-pos) if pos<n else 1)
        pos += k
        step = pos-n
        logits = np.frombuffer(data, dtype='<f4', count=120832, offset=take(120832*4))
        if 0 <= step < len(prefix):
            assert np.isfinite(logits).all()
            m = float(logits.max())
            losses.append(float(np.log(np.exp(logits-m).sum())+m-logits[prefix[step]]))
        z = {}
        for _ in range(nt):
            ln, = ints(1)
            assert 0 < ln <= 1024
            start = take(ln)
            tag = data[start:start+ln].decode('ascii')
            cnt, = ints(1)
            start = take(4*cnt)
            if step in selected and tag in want:
                assert tag not in z and cnt == want[tag], (tag,cnt)
                z[tag] = np.frombuffer(data,dtype='<f4',count=cnt,offset=start).copy()
        if step in selected:
            assert z.keys() == want.keys() and all(np.isfinite(v).all() for v in z.values())
            out.append((step,z))
    assert off == len(data) and pos == n+len(prefix)
    assert len(losses)==len(prefix) and {step for step,_ in out} == selected
    return out,float(np.mean(losses))


def route_weight_bridge(ids, weights, captured_ids, captured_weights):
    """Compare paired IDs and scaled weights irrespective of slot order."""
    ids, weights, ci, cw = map(np.asarray,(ids,weights,captured_ids,captured_weights))
    assert ids.ndim == 2 and ids.shape[0] > 0 and ids.shape[1] == 8
    assert ids.shape == weights.shape == ci.shape == cw.shape
    assert np.issubdtype(ids.dtype,np.integer)
    assert np.isfinite(ci).all() and np.equal(ci,np.floor(ci)).all()
    assert ((ci>=0)&(ci<64)).all() and ((ids>=0)&(ids<64)).all()
    assert all(len(set(row))==8 for row in ci) and all(len(set(row))==8 for row in ids)
    assert np.isfinite(weights).all() and np.isfinite(cw).all()
    assert (weights>=0).all() and (cw>=0).all()
    assert np.allclose(weights.sum(1),2.826,rtol=1e-6,atol=1e-6)
    assert np.allclose(cw.sum(1),2.826,rtol=1e-4,atol=1e-5)
    a,b=np.argsort(ids,axis=1),np.argsort(ci,axis=1)
    assert np.array_equal(np.take_along_axis(ids,a,1),np.take_along_axis(ci,b,1))
    w,c=np.take_along_axis(weights,a,1),np.take_along_axis(cw,b,1)
    err=np.linalg.norm(w-c,axis=1)/np.maximum(np.linalg.norm(c,axis=1),1e-30)
    assert np.isfinite(err).all() and float(err.max())<=.02, ('route weight bridge',float(err.max()))
    return float(err.max())


def cost_contract():
    """Nominal per-position mechanism counts, not measured device latency/FLOPs."""
    return {
        'top8':dict(routed=8,shared=1,router=1,ffn_norm=1),
        'top4':dict(routed=4,shared=1,router=1,ffn_norm=1),
        'old_loop':dict(routed=8,shared=2,router=2,ffn_norm=2),
        'split_budget':dict(routed=8,shared=2,router=1,ffn_norm=2),
    }
