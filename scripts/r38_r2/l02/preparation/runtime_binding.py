"""Prepared L02 artifact binding; no model load or GPU reservation here."""
import hashlib
import io
import re
from pathlib import Path
import torch

RUNTIME_PINS = {
    'i61_gguf_model.py': 'a432080fcd56e76435f8d69edf62044aa75e618c39b15a5e42bfd1f83359dd35',
    'i60_gguf_linear.py': 'f36d237e38492f80fa64632998bc81aa0582f37cfb9e589c0f55fabfb28ba7c6',
}


def require_sha(value):
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError('invalid SHA256 pin')


def verify_file(path, expected_sha, *, expected_bytes=None, gguf=False):
    require_sha(expected_sha)
    path = Path(path)
    if expected_bytes is not None and (type(expected_bytes) is not int or expected_bytes < 1):
        raise ValueError('invalid size pin')
    h = hashlib.sha256(); count = 0
    with path.open('rb') as f:
        if gguf and f.read(4) != b'GGUF':
            raise ValueError('GGUF magic')
        f.seek(0)
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk); count += len(chunk)
    if (expected_bytes is not None and count != expected_bytes) or h.hexdigest() != expected_sha:
        raise ValueError('artifact bytes or digest mismatch')
    return {'sha256': expected_sha, 'bytes': count}


def verify_runtime(runtime_dir, student):
    """Use the exact L01 runtime hashes, plus the authenticated student pin.

    Caller must separately verify the JIT contract, GGUF reader/import custody,
    and lease, then use the existing qualified L01 model loader. This is an
    artifact check, not proof of actual model loading or runtime parity.
    """
    runtime_dir = Path(runtime_dir)
    runtimes = {name: verify_file(runtime_dir/name, pin) for name,pin in RUNTIME_PINS.items()}
    model = verify_file(student['host_path'], student['sha256'], expected_bytes=student['bytes'], gguf=True)
    return {'status':'ARTIFACT_BINDING_ONLY_NOT_AUTHORIZATION','runtime':runtimes,'student':model}


def restore_l01_adapter(path, *, checkpoint_sha, plan_sha, arm, update):
    """Return CPU FP32 rank-4 state only; discard predecessor optimizer/RNG.

    Trusted pins must be obtained from the approved L01 terminal receipt.
    The original L01 checkpoint schema is used without inventing a winner.
    """
    require_sha(checkpoint_sha); require_sha(plan_sha)
    if arm not in ('L3_LOOP','L15_18_LOOP') or type(update) is not int or update != 22:
        raise ValueError('unqualified predecessor arm or update')
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != checkpoint_sha:
        raise ValueError('checkpoint digest')
    state = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
    if not isinstance(state,dict) or state.get('plan_sha256') != plan_sha or state.get('arm') != arm or state.get('update') != update:
        raise ValueError('checkpoint identity')
    adapter = state['adapter']
    shapes = {'A':(4,2048),'B':(2048,4),'g':(2048,),'b':()}
    if set(adapter) != set(shapes) or any(not isinstance(adapter[k],torch.Tensor) or tuple(adapter[k].shape)!=s or adapter[k].dtype!=torch.float32 or not torch.isfinite(adapter[k]).all() for k,s in shapes.items()):
        raise ValueError('adapter state geometry or dtype')
    return {k:v.detach().clone() for k,v in adapter.items()}
