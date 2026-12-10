"""Verify private segmented reference receipts against an externally trusted pin.
No authority, generation, model import, or automatic recovery. The controller
must obtain each pin from actual successful lease-bound source readback.
"""
import hashlib
from segments import read,require,sha
def file_hash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def manifest(seg):
    state=seg.state()
    paths=[seg.root/'request.json']
    for i in range(1,state['segments']+1):
        paths.extend((seg.root/f'{i:03}.attempt.json',seg.root/f'{i:03}.result.json'))
    return dict(request_identity_sha256=sha(seg.identity),segment_count=state['segments'],stop=state['stop'],files={p.name:file_hash(p) for p in paths})
def verify(seg,expected_manifest,*,trusted_manifest_sha256):
    # The pin must be supplied from controller-owned durable evidence, never
    # recomputed from the untrusted current result directory at resume time.
    require(sha(expected_manifest)==trusted_manifest_sha256,'trusted manifest digest drift')
    actual=manifest(seg)
    require(actual==expected_manifest,'sealed request/segment bytes drift')
    return seg.state()
