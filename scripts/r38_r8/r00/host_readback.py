"""R38-R8 R00: identity readback of the V100 assets. CPU, standard library only, no model load.

Run on the V100 with `/usr/bin/python3 -I -B scripts/r38_r8/r00/host_readback.py`. It reads
sizes and SHA-256 of the pinned models, the R5 checkpoint, the R7 same-state capture (every
array against the capture's own worker receipt), the training dataset, the development panels,
the retained-expert mask and the two native runtimes; the terminal state of the R7 batches that
R8 builds on; and the lease, GPU and storage state. Nothing protected is opened, listed or
stat'ed: holdout rows, F01 samples and feedback, Native200 and #13 FINAL_NEW are never named in
a path here. Raw text and token ids stay on the host: the output holds hashes, counts and
labels only, as one JSON document on stdout for `baseline.py`.
"""
import ast
import os
import datetime
import hashlib
import json
import platform
import re
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
CACHE = ROOT
LEASE = Path('/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh')
MODELS = {
    'S0_K64': CACHE / 'r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf',
    'T0_native_K128': CACHE / 'r30-fast-teacher-v1/k128-q4_k_m.gguf',
    'T1_native_K96_swap8': CACHE / 'r28-candidates/swap8-96-q4_k_m.gguf'}
CHECKPOINT_S1 = CACHE / 'r38-r5-b01-train-v8/run/B01/128.pt'
CAPTURE = CACHE / 'r38-r7-b01-same-state-v1'
DATASET = CACHE / 'r38-r7-a01-dataset-v1'
PANELS = CACHE / 'r38-r7-a03-panels-v1'
MASK = CACHE / 'r28-mask-design/out/mask-robust64.json'
NATIVE = {
    'T0_native_K128': {'binary': CACHE / 'r20-r1/build/bin/llama-server', 'libraries': CACHE / 'r20-r1/build/bin',
                       'runtime_path': CACHE / 'r20-r1/conda/lib'},
    'T1_native_K96_swap8__flex_runtime_of_the_A03_arm': {
        'binary': CACHE / 'r28-flex/build/bin/llama-server', 'libraries': CACHE / 'r28-flex/build/bin'}}
PROTOCOL = Path('/opt/mt-pruning/r27-direct-dev156-v1/r21-native-greedy-completion.py')
# R7 batches whose terminal state R8 builds on; none of them is rerun.
R7_BATCHES = (
    'r38-r5-b01-train-v8', 'r38-r7-b01-same-state-v1', 'r38-r7-a03-torch-s0-screen-v3',
    'r38-r7-a03-torch-s1-screen-v3', 'r38-r7-a03-native-t0-v3', 'r38-r7-a03-native-t1-v3',
    'r38-r7-b02-profile-v3', 'r38-r7-b03-native-v3', 'r38-r7-l01-generate-v2')
PYTHONS = {
    'system': Path('/usr/bin/python3'),
    'cpu_torch': Path('/home/cc/venvs/mt-pruning-cuda/bin/python'),
    'gpu_worker': CACHE / 'r29-k64-qlora-feas-v1/venv/bin/python'}
ARCHIVE = 'gdrive:MT-Pruning/R38-R7/B01-capture-v1/r38-r7-b01-capture-v1-raw.tar.zst'
CHUNK = 16 << 20


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(CHUNK), b''):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path, hash_it=True):
    """Exists, bytes and (by choice) the SHA-256 of one file; a missing file is not an error."""
    path = Path(path)
    if not path.is_file():
        return {'path': str(path), 'exists': False}
    record = {'path': str(path), 'exists': True, 'bytes': path.stat().st_size}
    if hash_it:
        record['sha256'] = sha256_file(path)
    return record


NPY_DTYPE = {'f2': 'float16', 'f4': 'float32', 'f8': 'float64', 'i1': 'int8', 'i2': 'int16',
              'i4': 'int32', 'i8': 'int64', 'u1': 'uint8', 'b1': 'bool'}


def npy_header(path):
    """shape, dtype and order of a .npy file from its header, without numpy."""
    with Path(path).open('rb') as handle:
        magic, major = handle.read(6), handle.read(1)[0]
        if magic != b'\x93NUMPY':
            raise RuntimeError('not a numpy array file: %s' % path)
        handle.read(1)
        length = struct.unpack('<H' if major == 1 else '<I', handle.read(2 if major == 1 else 4))[0]
        header = ast.literal_eval(handle.read(length).decode('latin1').strip())
    return {'shape': list(header['shape']), 'dtype': header['descr'], 'fortran_order': bool(header['fortran_order'])}


def load_json(path):
    return json.loads(Path(path).read_bytes())


def command(argv, timeout=60):
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'error': type(exc).__name__}
    return {'returncode': done.returncode, 'stdout': done.stdout.strip()[:4000], 'stderr': done.stderr.strip()[:1000]}


def models():
    return {name: file_identity(path) for name, path in MODELS.items()}


def checkpoint():
    return file_identity(CHECKPOINT_S1)


def capture():
    """The R7 same-state capture: every array against the worker receipt of its own batch."""
    out = {'directory': str(CAPTURE), 'exists': CAPTURE.is_dir()}
    if not out['exists']:
        return out
    chain = load_json(str(CAPTURE) + '.chain_receipt.json')
    receipt_path = CAPTURE / 'worker_receipt.json'
    receipt = load_json(receipt_path)
    out.update(
        chain_status=chain.get('status'), chain_return_code=chain.get('return_code'),
        source_commit=chain.get('source_commit'), release=chain.get('release'),
        worker_receipt=file_identity(receipt_path),
        worker_receipt_matches_chain=chain.get('worker_receipt_sha256') == sha256_file(receipt_path),
        status=receipt.get('status'), rows=receipt.get('rows'), positions=receipt.get('positions'),
        per_row=receipt.get('per_row'), dataset_sha256=receipt.get('dataset_sha256'),
        mask_sha256=receipt.get('mask_sha256'), teacher_sha256=receipt.get('teacher_sha256'),
        model_sha256=receipt.get('model_sha256'), layers={})
    positions_path = CAPTURE / 'positions.json'
    if positions_path.is_file():
        positions = load_json(positions_path)
        rows = positions['rows']
        out['positions_file'] = dict(file_identity(positions_path), rows=len(rows),
                                     matches_receipt=sha256_file(positions_path) == receipt.get('positions_sha256'))
        out['position_rows_by_direction'] = {d: sum(r['direction'] == d for r in rows) for d in ('my-zh', 'zh-my')}
        out['position_rows_by_pool'] = {p: sum(r['pool'] == p for r in rows) for p in sorted({r['pool'] for r in rows})}
        out['positions_per_row'] = sorted({len(r['positions']) for r in rows})
    for layer, facts in receipt['layers'].items():
        files = {}
        for name, expected in facts['files'].items():
            path = CAPTURE / name
            record = file_identity(path)
            header = npy_header(path) if record['exists'] else None
            record['header'] = header
            record['matches_receipt'] = bool(
                header and record.get('sha256') == expected['sha256'] and header['shape'] == expected['shape']
                and NPY_DTYPE.get(header['dtype'].lstrip('<|=')) == expected['dtype'])
            files[name] = record
        out['layers'][layer] = {
            'positions': facts['positions'], 'retained_expert_ids': facts['mask'],
            'student_kinds': facts['student_kinds'], 'teacher_kinds': facts['teacher_kinds'],
            'teacher_shared_kinds': facts['teacher_shared_kinds'],
            'shared_experts_identical': facts['shared_experts_identical'],
            'rebuilt_relative_gap': facts['rebuilt_relative_gap'], 'files': files,
            'all_files_match_receipt': all(f['matches_receipt'] for f in files.values())}
    out['all_layers_match_receipt'] = all(l['all_files_match_receipt'] for l in out['layers'].values())
    out['archive_registered_in_r7'] = ARCHIVE
    return out


def dataset():
    """The A01 v1 training dataset: counts and hashes, no text."""
    out = {'directory': str(DATASET), 'exists': DATASET.is_dir()}
    if not out['exists']:
        return out
    manifest = load_json(DATASET / 'manifest.json')
    train = file_identity(DATASET / 'train.json')
    rows = load_json(DATASET / 'train.json')['rows']
    out.update(
        status=manifest['status'], train_sha256_in_manifest=manifest['train_sha256'],
        train_file=train, train_matches_manifest=train.get('sha256') == manifest['train_sha256'],
        source_hashes_in_manifest=manifest['source_hashes'],
        rows=len(rows), rows_by_direction={d: sum(r['direction'] == d for r in rows) for d in ('my-zh', 'zh-my')},
        pairs=len({r['sample_id'] for r in rows}),
        semantic_families=len({r['semantic_family_id'] for r in rows}),
        pools=sorted({r['capability'] for r in rows}),
        supervised_tokens={d: sum(len(r['response_ids']) for r in rows if r['direction'] == d)
                           for d in ('my-zh', 'zh-my')},
        max_sequence=max(len(r['ids']) for r in rows),
        distinct_token_records=len({r['token_record_sha256'] for r in rows}),
        not_read=manifest.get('not_read'))
    return out


def panels():
    """The A03 v1 development panels: identity, sizes and the screening subset, no text."""
    out = {'directory': str(PANELS), 'exists': PANELS.is_dir()}
    if not out['exists']:
        return out
    preflight = load_json(PANELS / 'preflight.json')
    file = file_identity(PANELS / 'panels.json')
    rows = load_json(PANELS / 'panels.json')['rows']
    screen = [r for r in rows if r['screen']]
    out.update(
        status=preflight['status'], panel_sha256_in_preflight=preflight['panel_sha256'],
        panel_file=file, panel_matches_preflight=file.get('sha256') == preflight['panel_sha256'],
        labels_sha256=preflight['labels_sha256'], source_hashes_in_preflight=preflight['source_hashes'],
        rows=len(rows), screen_rows=len(screen),
        rows_by_panel_direction={('%s:%s' % (p, d)): sum(r['panel'] == p and r['direction'] == d for r in rows)
                                 for p in sorted({r['panel'] for r in rows}) for d in ('my-zh', 'zh-my')},
        screen_by_direction={d: sum(r['direction'] == d for r in screen) for d in ('my-zh', 'zh-my')},
        families=len({r['semantic_family'] for r in rows}),
        train_allowed_rows=sum(bool(r['train_allowed']) for r in rows),
        max_prompt_plus_cap=max(r['start'] + r['generation_cap'] for r in rows),
        screen_token_records=sorted(r['token_record_sha256'] for r in screen))
    return out


def native():
    out = {}
    for arm, spec in NATIVE.items():
        binary = file_identity(spec['binary'])
        record = {'binary': binary}
        if binary['exists']:
            done = command(['ldd', str(spec['binary'])])
            record['ldd_returncode'] = done.get('returncode')
        record['libraries'] = {}
        # the versioned name is the file; the plain .so and .so.N links are not hashed twice
        for pattern in ('libllama*.so.*.*.*', 'libggml*.so.*.*.*'):
            for path in sorted(Path(spec['libraries']).glob(pattern)):
                if not path.is_symlink():
                    record['libraries'][path.name] = file_identity(path)
        if 'runtime_path' in spec:
            record['runtime_path'] = {'path': str(spec['runtime_path']), 'exists': spec['runtime_path'].is_dir(),
                                      'entries': len(list(spec['runtime_path'].glob('*'))) if spec['runtime_path'].is_dir() else 0}
        out[arm] = record
    out['protocol'] = file_identity(PROTOCOL)
    return out


def r7_batches():
    out = {}
    for name in R7_BATCHES:
        chain_path = ROOT / (name + '.chain_receipt.json')
        if not chain_path.is_file():
            out[name] = {'chain_receipt': False}
            continue
        chain = load_json(chain_path)
        worker = ROOT / name / 'worker_receipt.json'
        out[name] = {
            'chain_receipt': True, 'status': chain.get('status'), 'return_code': chain.get('return_code'),
            'phase': chain.get('phase'), 'source_commit': chain.get('source_commit'),
            'worker_receipt_sha256_in_chain': chain.get('worker_receipt_sha256'),
            'worker_receipt_exists': worker.is_file(),
            'worker_receipt_matches_chain': worker.is_file() and sha256_file(worker) == chain.get('worker_receipt_sha256'),
            'release_result': (chain.get('release') or {}).get('result'),
            'release_tree_terminated': (chain.get('release') or {}).get('tree_terminated')}
    return out


def lease_and_gpu():
    out = {}
    status = command([str(LEASE), 'status'], timeout=30)
    out['lease_status_returncode'] = status.get('returncode')
    if status.get('stdout'):
        try:
            out['lease'] = json.loads(status['stdout'].splitlines()[0])
        except ValueError:
            out['lease'] = {'unparsed': status['stdout'][:600]}
    else:
        out['lease'] = status
    gpu = command(['nvidia-smi', '--query-gpu=name,memory.used,memory.total,utilization.gpu,driver_version',
                   '--format=csv,noheader'])
    out['gpu'] = gpu.get('stdout') or gpu
    out['gpu_compute_apps'] = command(
        ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader']).get('stdout')
    units = command(['systemctl', '--user', 'list-units', '--all', '--no-pager', '--no-legend', '--type=service'])
    out['units_matching_lease_pattern_or_r38'] = sorted(
        set(line.split()[0] for line in (units.get('stdout') or '').splitlines()
            if line.split() and (line.split()[0].startswith(('r38-', 'r7', 'r8', 'fullprefix', 'b0', 'same-state',
                                                             'routed', 'single-batch', 'preflight'))
                                 or re.match(r'r[0-9]+-', line.split()[0]))))
    processes = command(['pgrep', '-af', 'r38-r[0-9]|v100_lease.sh run|llama-server'])
    out['processes'] = [line[:200] for line in (processes.get('stdout') or '').splitlines()
                        if 'pgrep' not in line and 'host_readback' not in line]
    return out


def storage():
    done = command(['df', '-B1', '--output=size,avail,target', str(CACHE)])
    lines = (done.get('stdout') or '').splitlines()
    if len(lines) < 2:
        return done
    size, avail, target = lines[1].split()
    return {'target': target, 'bytes': int(size), 'available_bytes': int(avail)}


def pythons():
    out = {}
    for name, path in PYTHONS.items():
        if not path.is_file():
            out[name] = {'path': str(path), 'exists': False}
            continue
        version = command([str(path), '-I', '-c', 'import sys; print(sys.version.split()[0])'])
        record = {'path': str(path), 'version': version.get('stdout') or version}
        if name != 'system':
            # the package versions from the interpreters themselves; the device is hidden so that
            # importing the CUDA build cannot touch the GPU
            hidden = dict(os.environ, CUDA_VISIBLE_DEVICES='')
            try:
                done = subprocess.run([str(path), '-I', '-c', 'import torch, numpy; print(torch.__version__, numpy.__version__)'],
                                      capture_output=True, text=True, timeout=120, env=hidden)
                record['torch'], record['numpy'] = (done.stdout.split() + [None, None])[:2]
            except (OSError, subprocess.TimeoutExpired) as exc:
                record['package_error'] = type(exc).__name__
        out[name] = record
    return out


def drive_archive():
    """Best effort: the registered capture archive on Drive by remote hash, never downloaded."""
    if not command(['which', 'rclone']).get('stdout'):
        return {'status': 'RCLONE_NOT_AVAILABLE'}
    listing = command(['rclone', 'lsjson', '--hash', ARCHIVE.rsplit('/', 1)[0]], timeout=90)
    if listing.get('returncode') != 0:
        return {'status': 'REMOTE_LISTING_FAILED', 'detail': listing}
    try:
        items = json.loads(listing['stdout'])
    except ValueError:
        return {'status': 'REMOTE_LISTING_UNPARSED'}
    name = ARCHIVE.rsplit('/', 1)[1]
    match = [i for i in items if i.get('Name') == name]
    if not match:
        return {'status': 'ARCHIVE_NOT_LISTED', 'items': len(items)}
    item = match[0]
    return {'status': 'ARCHIVE_LISTED', 'path': ARCHIVE, 'bytes': item.get('Size'), 'hashes': item.get('Hashes'),
            'mod_time': item.get('ModTime')}


def main():
    started = time.monotonic()
    readback = {
        'schema': 'R38-R8-R00-HOST-READBACK-v1', 'observed_at_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'host': {'hostname': socket.gethostname(), 'user': Path.home().name, 'platform': platform.platform(),
                 'machine': platform.machine(), 'cpus': __import__('os').cpu_count()},
        'models': models(), 'checkpoint_S1': checkpoint(), 'capture': capture(), 'dataset': dataset(),
        'panels': panels(), 'mask': file_identity(MASK), 'native': native(), 'r7_batches': r7_batches(),
        'lease_and_gpu': lease_and_gpu(), 'storage': storage(), 'pythons': pythons(), 'drive_archive': drive_archive(),
        'readback_source_sha256': sha256_file(__file__), 'seconds': round(time.monotonic() - started, 1),
        'no_model_loaded': True, 'gpu_used': False,
        'not_read': ['holdout rows', 'F01 samples, answers and feedback', 'Native200', '#13 FINAL_NEW', '#95 HOLD data']}
    json.dump(readback, sys.stdout, sort_keys=True, indent=1)
    print()


if __name__ == '__main__':
    main()
