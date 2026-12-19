"""R38-R8 shared helpers. Torch-free: controllers and analyses run under the system Python.

The lease protocol is that of R38-R7 (`scripts/r38_r7/common.py`), imported unchanged: a batch
identity is claimed once, the GPU work runs inside the shared V100 lease as its own transient
unit, and the chain receipt records exactly one acquire and one release. This module adds the
conventions of the R8 round: batch names, the result tree and the 17-field experience record
(R7 README section 23). It is named `r8_common` because a module called `common` on the path
would shadow the R7 controller for every R7 worker that R8 imports.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for _p in (HERE, SCRIPTS / 'r38_r7', SCRIPTS / 'r38_r6_1', SCRIPTS / 'r38_r6' / 'b01',
           SCRIPTS / 'r38_r5' / 'b01', SCRIPTS / 'r38_r4' / 'l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common as r7  # noqa: E402  the R38-R7 controller

REPO = SCRIPTS.parent
RESULTS = REPO / 'docs' / 'research' / 'r38-r8' / 'results'
ROOT = r7.mw.ROOT                                      # /home/cc/.cache/mt-pruning
EOS = r7.mw.b01_worker.EOS
WIDTH = r7.mw.l02_worker.WIDTH
MODEL_SHA256 = r7.mw.l02_worker.MODEL_SHA256
DIRECTIONS = ('my-zh', 'zh-my')
LAYERS = (3, 8, 15, 31)                                # the four captured layers of R7
controller, worker_shell = r7.controller, r7.worker_shell
write_new = r7.mw.write_new


def sha256_file(path):
    return r7.mw.l02_worker.sha256_file(path)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    """sha256 of a JSON document in its canonical sorted form."""
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def batch(node, kind, version=1):
    """The no-replay identity of a batch: r38-r8-<node>-<kind>-vN. A batch is also the name of
    the transient unit the lease starts for it; the lease lists it as an active MT wave."""
    return 'r38-r8-%s-%s-v%d' % (node.lower(), kind, version)


STAGE_UNIT = re.compile(r'^r[0-9]+-')


def stage_unit(name):
    """The name of a queue stage unit. The shared lease treats every active unit that matches
    `^r[0-9]+-` as an MT wave, so a stage that waits for the GPU must not carry such a name
    (the queue README of R7); the lease then refuses itself."""
    if not name or STAGE_UNIT.match(name) or not re.match(r'^[a-z0-9][a-z0-9-]*$', name):
        raise ValueError('a stage unit name avoids the lease pattern and uses lower case letters: %r' % name)
    return name


def guard(args):
    """Lease liveness of the batch a worker runs in."""
    return r7.mw.stage2_worker.guard(args.batch)


def lease_admits():
    return r7.mw.b01_worker.lease_admits()


def chain(batch_name):
    """The chain receipt of a batch on the host, or None."""
    path = ROOT / (batch_name + '.chain_receipt.json')
    return json.loads(path.read_bytes()) if path.is_file() else None


def terminal(batch_name):
    """A finished batch directory with its worker receipt, after the identity checks."""
    source = ROOT / batch_name
    receipt = chain(batch_name)
    if receipt is None or receipt.get('status') != 'CHAIN_TERMINAL':
        raise RuntimeError('not a terminal chain: %s (%s)' % (
            batch_name, None if receipt is None else receipt.get('status')))
    worker_path = source / 'worker_receipt.json'
    if receipt.get('worker_receipt_sha256') != sha256_file(worker_path):
        raise RuntimeError('worker receipt does not match the chain receipt: ' + batch_name)
    return source, json.loads(worker_path.read_bytes())


def yaml_value(value):
    """A scalar, list or mapping in the YAML flow form (its JSON text is valid YAML)."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def yaml_document(mapping):
    """A flat YAML document of the 17 experience fields; every value is a scalar or a list."""
    lines = []
    for key, value in mapping.items():
        if isinstance(value, list) and value and all(isinstance(item, str) for item in value):
            lines.append('%s:' % key)
            lines.extend('  - %s' % yaml_value(item) for item in value)
        else:
            lines.append('%s: %s' % (key, yaml_value(value)))
    return '\n'.join(lines) + '\n'


EXPERIENCE_FIELDS = (
    'experiment_id', 'hypothesis', 'historical_basis', 'code_commit', 'model_identity', 'data_identity',
    'actual_training_updates', 'actual_training_tokens', 'checkpoint_identity', 'actual_generation',
    'positive_findings', 'negative_findings', 'root_cause', 'remaining_uncertainty', 'resource_usage',
    'reuse_value', 'next_action', 'scope')


def empty(value):
    return value is None or (isinstance(value, str) and not value.strip()) or (isinstance(value, (list, tuple)) and not value)


def experience(record):
    """The record is written once, with exactly the 17 fields and a scope, none of them empty."""
    if tuple(record) != EXPERIENCE_FIELDS or any(empty(v) for v in record.values()):
        missing = [k for k in EXPERIENCE_FIELDS if empty(record.get(k))]
        extra = [k for k in record if k not in EXPERIENCE_FIELDS]
        raise ValueError('experience record: fields %s missing or empty, %s unexpected; got %s' % (
            missing, extra, tuple(record)))
    return yaml_document(record)


def write_experience(path, record):
    text = experience(record)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        handle.write(text)
    return text


def result_path(node, name):
    return RESULTS / node / name
