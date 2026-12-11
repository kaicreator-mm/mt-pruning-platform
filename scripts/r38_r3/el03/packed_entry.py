"""Actual packed loader/resource entry core, not a launcher or authority issuer.

External controller must authenticate the independent exact JIT/Claim and live
lease before calling this module. No model/data access or CUDA on import.
"""
import hashlib
import importlib
import math
import sys
import time
from pathlib import Path

RUNTIME_PINS={
    'i61_gguf_model.py':'a432080fcd56e76435f8d69edf62044aa75e618c39b15a5e42bfd1f83359dd35',
    'i60_gguf_linear.py':'f36d237e38492f80fa64632998bc81aa0582f37cfb9e589c0f55fabfb28ba7c6'}
TENSOR_COUNT=766
PAYLOAD_BYTES=11288874752

def need(ok,reason):
    if not ok:raise ValueError(reason)

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(8<<20),b''):h.update(data)
    return h.hexdigest()

def pin_file(path,expected,*,size=None):
    p=Path(path)
    need(p.is_file() and not p.is_symlink(),'regular pinned file')
    st=p.stat()
    need(size is None or st.st_size==size,'asset byte count')
    need(digest(p)==expected,'asset hash')
    end=p.stat()
    need((st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)==(end.st_dev,end.st_ino,end.st_size,end.st_mtime_ns),'asset changed during hash')
    return p.resolve()

def verify_parser(root,pins):
    root=Path(root).resolve()
    pkg=root/'gguf'
    need(pkg.is_dir() and type(pins) is dict and bool(pins),'parser manifest')
    actual={str(p.relative_to(root)) for p in pkg.rglob('*.py')}
    need(actual==set(pins),'parser manifest coverage')
    for n,h in sorted(pins.items()):pin_file(root/n,h)
    return root

class ResourceGuard:
    def __init__(self,cuda,lease_check,*,reserved_limit_mib,deadline_monotonic):
        need(type(reserved_limit_mib) is int and 0<reserved_limit_mib<=15000,'reserved limit')
        need(type(deadline_monotonic) in (int,float) and math.isfinite(deadline_monotonic),'deadline')
        need(callable(lease_check),'lease callback')
        self.cuda=cuda;self.lease_check=lease_check;self.limit=reserved_limit_mib
        self.deadline=deadline_monotonic;self.samples=[];self.arm=None;self.global_peak=dict(peak_allocated_mib=0.,peak_reserved_mib=0.)
    def precheck(self):
        need(time.monotonic()<self.deadline,'deadline exceeded')
        need(self.lease_check() is True,'live lease lost')
    def __call__(self):
        self.precheck()
        self.cuda.synchronize()
        r=self.cuda.max_memory_reserved()/2**20
        a=self.cuda.max_memory_allocated()/2**20
        need(math.isfinite(a) and math.isfinite(r) and 0<=a<=r<=self.limit,'peak memory bound')
        self.samples.append(dict(peak_allocated_mib=a,peak_reserved_mib=r))
        for k,v in self.samples[-1].items():self.global_peak[k]=max(self.global_peak[k],v)
        self.precheck()
        return self.samples[-1]

    def begin_arm(self,arm):
        need(self.arm is None,'overlapping arm')
        self()
        self.cuda.reset_peak_memory_stats()
        self.arm=arm
    def end_arm(self,arm):
        need(self.arm==arm,'arm identity')
        peak=self()
        self.arm=None
        return dict(peak)
    def overall(self):
        self()
        return dict(self.global_peak)

def load_packed(assets,*,authenticate,lease_check,reserved_limit_mib,deadline_monotonic):
    """Load the same frozen GGUF geometry as the inherited L01 reference.

    No fallback or optimizer. The caller supplies authenticated current asset
    pins, including the parser manifest. No positive receipt is issued here.
    Run in a fresh isolated process to prevent import-cache substitution.
    """
    need(callable(authenticate) and authenticate() is True,'external admission missing')
    need(callable(lease_check) and lease_check() is True,'live lease missing')
    need(type(reserved_limit_mib) is int and 0<reserved_limit_mib<=15000,'reserved limit')
    need(type(deadline_monotonic) in (int,float) and math.isfinite(deadline_monotonic) and time.monotonic()<deadline_monotonic,'deadline')
    need(set(assets)=={'runtime_dir','parser_dir','parser_pins','model_path','model_sha256','model_bytes'},'asset schema')
    runtime=Path(assets['runtime_dir']).resolve()
    for n,h in RUNTIME_PINS.items():pin_file(runtime/n,h)
    parser=verify_parser(assets['parser_dir'],assets['parser_pins'])
    model_path=pin_file(assets['model_path'],assets['model_sha256'],size=assets['model_bytes'])
    need(authenticate() is True and lease_check() is True,'authority drift after asset verification')
    need(not any(n=='gguf' or n.startswith('gguf.') or n in ('i61_gguf_model','i60_gguf_linear') for n in sys.modules),'fresh runtime import required')
    import torch
    g=ResourceGuard(torch.cuda,lease_check,reserved_limit_mib=reserved_limit_mib,deadline_monotonic=deadline_monotonic)
    g.precheck()
    need(torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(7,0),'V100 device identity')
    torch.set_num_threads(4)
    sys.path[:0]=[str(runtime),str(parser)]
    try:
        gguf=importlib.import_module('gguf')
        i61=importlib.import_module('i61_gguf_model')
        i60=importlib.import_module('i60_gguf_linear')
        need(Path(gguf.__file__).resolve().is_relative_to(parser/'gguf'),'parser origin')
        need(Path(i61.__file__).resolve()==runtime/'i61_gguf_model.py' and Path(i60.__file__).resolve()==runtime/'i60_gguf_linear.py','runtime import origin')
        g.precheck()
        torch.cuda.reset_peak_memory_stats()
        store=i61.Store(gguf.GGUFReader(model_path).tensors)
        m=i61.Model(store,adapt=False).eval()
        need(len(store.used)==TENSOR_COUNT and store.bytes==PAYLOAD_BYTES and not list(m.parameters()),'frozen model inventory')
        g()
        # Recheck the physical file after loading, before any fit computation.
        pin_file(model_path,assets['model_sha256'],size=assets['model_bytes'])
        g.precheck()
        return m,i60.decode,g
    finally:
        del sys.path[:2]
