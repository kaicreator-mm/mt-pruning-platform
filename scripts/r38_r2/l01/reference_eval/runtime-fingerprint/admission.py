"""Compatibility shim for the original read-only fingerprint module only.
No admission function, no old KV controller or GPU invocation.
"""
import hashlib
from pathlib import Path
STAGE=Path.home()/'.cache/mt-pruning/r38-r2-l01-matched-v1'
def require(x,msg):
    if not x:raise ValueError(msg)
def hash_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
