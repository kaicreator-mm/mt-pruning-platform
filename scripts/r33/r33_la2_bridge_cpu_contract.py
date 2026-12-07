"""CPU-only synthetic contract for L12 serialized factors and L13 graph equations.
Not a GGML execution, native admission, model inference or translation result.
Run from repository: python scripts/r33/r33_la2_bridge_cpu_contract.py
"""
import ast
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def bridge_class():
    # Execute only the existing trainer class, changing explicit CUDA device
    # keywords to CPU; no training entry point, packed model or data accessed.
    tree = ast.parse(Path(__file__).with_name('r33_l11_gradient_preflight.py').read_text())
    cls, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Bridge']
    count = 0
    for node in ast.walk(cls):
        if isinstance(node, ast.keyword) and node.arg == 'device' and isinstance(node.value, ast.Constant) and node.value.value == 'cuda':
            node.value.value = 'cpu'
            count += 1
    assert count == 4
    scope = dict(torch=torch, nn=nn, F=F, math=math, checkpoint=checkpoint)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), '<trainer-Bridge-cpu>', 'exec'), scope)
    return scope['Bridge']


def reference(raw, first, base):
    # Independent FP32 row-major view of exact L12 little-endian sidecar.
    assert len(raw) == 73732
    p = np.frombuffer(raw, dtype='<f4')
    assert np.isfinite(p).all()
    a, b = p[:8192].reshape(4,2048), p[8192:16384].reshape(2048,4)
    g, bias = p[16384:18432], p[18432]
    u = first / np.sqrt(np.mean(first**2, axis=-1, keepdims=True)+np.float32(1e-5))
    d = (u @ a.T) @ b.T
    lim = .1*np.linalg.norm(base,axis=-1,keepdims=True)
    d *= np.minimum(1,lim/np.maximum(1e-12,np.linalg.norm(d,axis=-1,keepdims=True)))
    gate = .5/(1+np.exp(-(u@g+bias)))
    return d,gate[...,None]


def main():
    torch.set_num_threads(1)
    torch.manual_seed(127)
    b = bridge_class()()
    assert sum(x.numel() for x in b.parameters()) == 18433
    h0=torch.randn(1,5,2048,dtype=torch.float16)
    # Deterministic synthetic block, not Hy-V3: repeated identical state gives identical output.
    def block(x): return (x.float()+.125*torch.tanh(x.float())).to(x.dtype)
    blocks=[block]*19
    h1=h0
    for _ in range(4): h1=block(h1)
    for arm in ('single','loop'):
        assert torch.equal(b.apply_bridge(h0,h1,blocks,arm,False),h1)
    with torch.no_grad():
        b.B.normal_(0,.2);b.g.normal_(0,.01);b.b.fill_(.1)
    raw=b''.join(getattr(b,n).detach().numpy().astype('<f4').tobytes(order='C') for n in ('A','B','g','b'))
    f=h1.float().numpy(); entry=h0.float().numpy(); error={}
    for name,base in [('single',h1),('loop',h0),('zero_base',torch.zeros_like(h0))]:
        d,g=reference(raw,f,base.float().numpy())
        td=b.delta(h1,base).detach().numpy();tg=b.gate(h1).detach().numpy()
        np.testing.assert_allclose(d,td,rtol=2e-4,atol=2e-6)
        np.testing.assert_allclose(g,tg,rtol=2e-6,atol=2e-7)
        assert np.all(np.linalg.norm(d,axis=-1)<=.1*np.linalg.norm(base.float().numpy(),axis=-1)+2e-6)
        assert np.all((g>0)&(g<.5))
        error[name]=float(np.max(np.abs(d-td)))
    d,g=reference(raw,f,f)
    s=f+g*d
    ts=b.apply_bridge(h0,h1,blocks,'single',False).detach().numpy()
    # Compare after the trainer's FP16 cast; quantify FP32-vs-rounded boundary separately.
    np.testing.assert_allclose(s.astype(np.float16),ts,rtol=1e-3,atol=1e-5)
    d,g=reference(raw,f,entry)
    x=torch.from_numpy((entry+d).astype(np.float16))
    for _ in range(4):x=block(x)
    l=f+g*(x.float().numpy()-f)
    tl=b.apply_bridge(h0,h1,blocks,'loop',False).detach().numpy()
    np.testing.assert_allclose(l.astype(np.float16),tl,rtol=1e-3,atol=1e-5)
    print(json.dumps(dict(status='CPU_SYNTHETIC_CONTRACT_PASS',sidecar_bytes=len(raw),tokens=5,delta_max_abs_error=error,single_fp16_rounding_max=float(np.max(np.abs(s-s.astype(np.float16).astype(np.float32)))),loop_fp16_rounding_max=float(np.max(np.abs(l-l.astype(np.float16).astype(np.float32)))),scope='Independent NumPy vs trainer CPU math, synthetic block, no GGML/model/quality evidence'),sort_keys=True))

if __name__=='__main__':main()
