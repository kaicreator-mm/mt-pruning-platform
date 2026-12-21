"""K01C, the first reading: the identity of the 30B-A3B teacher (the original K128) and of the inference chain R38
verified, read again before a single translation is generated. CPU only: the model, the server binary and the
completion protocol are hashed, the head of the GGUF is read for the architecture and the quantization; nothing
is loaded on the GPU and no lease is taken.

  python -I -B scripts/r39_specialization/k01_teacher/k01c_identity.py --out FILE

The pins are those scripts/r38_r6/a02/teacher_panel.py holds, the module of the teacher runs of R38: they are
read from its text, so that what is verified here is the model R38 ran under, or nothing. The file this writes
is the `teacher30b_ready` fact of K01A and the identity block of the receipt of K01C.
"""
import argparse
import ast
import json
import re
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
REPO = NODES.parents[1]
for _p in (NODES, NODES / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import p01_budget  # noqa: E402

NODE = 'K01C'
CODE = ['k01_teacher/k01c_identity.py']
PANEL = REPO / 'scripts' / 'r38_r6' / 'a02' / 'teacher_panel.py'      # the module of the teacher runs of R38
CACHE = Path('/home/cc/.cache/mt-pruning')
R38_RUNS = ('r38-r6-a02-teacher-v1', 'r38-r6-f01-k128-v1', 'r38-r7-a03-native-t0-v3')   # teacher runs on this host
SCALARS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
STRING, ARRAY = 8, 9
GGML = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1', 10: 'Q2_K', 11: 'Q3_K',
        12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS', 30: 'BF16'}


def pins(text):
    """What teacher_panel.py pins, read from its text: the paths, the hashes, the context and the server profile."""
    def line(name):
        found = re.search(r'^%s = (.+)$' % name, text, re.M)
        if not found:
            raise RuntimeError('teacher_panel.py does not pin %s' % name)
        return found.group(1).strip()

    def quoted(expr):
        return re.findall(r"'([^']*)'", expr)

    def digest(expr):
        found = re.search(r"'([0-9a-f]{64})'", expr)
        if not found:
            raise RuntimeError('no sha256 pinned in: %s' % expr)
        return found.group(1)

    values = {
        'model': CACHE.joinpath(*quoted(line('MODEL'))), 'model_sha256': digest(line('MODEL_SHA256')),
        'binary': CACHE.joinpath(*quoted(line('BINARY'))), 'binary_sha256': digest(line('BINARY_SHA256')),
        'protocol': Path(quoted(line('PROTOCOL'))[0]), 'protocol_sha256': digest(line('PROTOCOL_SHA256')),
        'libs': CACHE.joinpath(*quoted(line('LIBS'))), 'context': int(line('CONTEXT')), 'max_predict': int(line('MAX_PREDICT'))}
    body = text[text.index('def server_command(port):'):]
    call = body[body.index('return [') + len('return '):]
    call = call[:call.index(']') + 1]                     # the list holds no list of its own
    for name, key in (('BINARY', 'binary'), ('MODEL', 'model'), ('CONTEXT', 'context'), ('MAX_PREDICT', 'max_predict')):
        call = call.replace('str(%s)' % name, repr(str(values[key])))
    values['server_command'] = ast.literal_eval(call.replace('str(port)', "'0'"))
    return values


def gguf_header(path):
    """The metadata of a GGUF file: its magic and version, the key-value pairs of the header and the types of
    the tensors, counted over the tensor directory. The head of the file is read, never the weights."""
    with Path(path).open('rb') as handle:
        def read(fmt):
            return struct.unpack('<' + fmt, handle.read(struct.calcsize('<' + fmt)))[0]

        def value(kind):
            if kind == STRING:
                return handle.read(read('Q')).decode('utf-8', errors='replace')
            if kind == ARRAY:
                inner = read('I')
                return [value(inner) for _ in range(read('Q'))]
            return read(SCALARS[kind])

        if handle.read(4) != b'GGUF':
            raise RuntimeError('not a GGUF file')
        version, tensors, count = read('I'), read('Q'), read('Q')
        metadata = {}
        for _ in range(count):
            key = value(STRING)
            metadata[key] = value(read('I'))
        alignment = int(metadata.get('general.alignment') or 32)
        handle.seek((alignment - handle.tell() % alignment) % alignment, 1)      # the tensor directory is aligned
        types = Counter()
        for _ in range(tensors):
            value(STRING)
            handle.read(8 * read('I'))
            kind = read('I')
            types[GGML.get(kind, 'type_%d' % kind)] += 1
            read('Q')
    return {
        'version': version, 'tensors': tensors,
        'metadata': {k: v for k, v in metadata.items() if k.startswith('general.') or not k.startswith('tokenizer.')
                     or k in ('tokenizer.ggml.model', 'tokenizer.ggml.pre', 'tokenizer.ggml.token_type_count')},
        'tokenizer_vocabulary': len(metadata.get('tokenizer.ggml.tokens') or []),
        'tensor_types': dict(types.most_common())}


def gpu():
    out = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,memory.used', '--format=csv,noheader'],
                         capture_output=True, text=True)
    if out.returncode != 0 or not out.stdout.strip():
        return None
    name, total, used = [part.strip() for part in out.stdout.strip().splitlines()[0].split(',')]
    return {'name': name, 'memory_total': total, 'memory_used': used}


def earlier_runs():
    """What the teacher runs of R38 recorded on this host: rows and seconds, the speed they ran at."""
    runs = []
    for batch in R38_RUNS:
        for path in (CACHE / batch / 'worker_receipt.json', CACHE / (batch + '.chain_receipt.json')):
            if not path.is_file():
                continue
            value = common.read_json(path)
            rows = value.get('rows') if isinstance(value.get('rows'), int) else \
                sum(v for v in (value.get('rows') or {}).values() if isinstance(v, int))
            runs.append({'batch': batch, 'file': path.name, 'sha256': common.sha256_file(path), 'rows': rows,
                         'seconds': value.get('seconds'), 'system': value.get('system') or value.get('teacher')})
            break
    return runs


def check(model_hash=True):
    text = PANEL.read_text(encoding='utf-8')
    p = pins(text)
    out = {'node': NODE, 'recorded_at': common.now(), 'operator': p01_budget.OPERATOR,
           'code_commit': common.git('rev-parse', 'HEAD'), 'code_sha256': common.code_sha256(CODE), 'host': common.host_facts(),
           'teacher_panel': {'file': PANEL.relative_to(REPO).as_posix(), 'sha256': common.code_sha(PANEL)},
           'pins': {k: (v if not isinstance(v, Path) else str(v)) for k, v in p.items()}}
    for name in ('model', 'binary', 'protocol'):
        path = p[name]
        exists = path.is_file()
        actual = common.sha256_file(path) if exists and (model_hash or name != 'model') else None
        out[name] = {'path': str(path), 'bytes': path.stat().st_size if exists else None, 'sha256': actual,
                     'pinned_sha256': p[name + '_sha256'],
                     'matches': (actual == p[name + '_sha256']) if actual else None}
    out['gguf'] = gguf_header(p['model']) if out['model']['bytes'] else None
    out['libs_present'] = p['libs'].is_dir()
    out['gpu'] = gpu()
    out['earlier_runs'] = earlier_runs()
    out['vram_feasibility'] = ('the server profile of R38 (%s) ran this model on this GPU; a load is the first step '
                               'of the generation, under the lease' % ' '.join(p['server_command'][1:])
                               if out['gpu'] and out['earlier_runs'] else 'not shown: no earlier run or no GPU read')
    out['verified'] = bool(all(out[name]['matches'] for name in ('model', 'binary', 'protocol')) and out['gguf']
                           and out['libs_present'])
    out['scope'] = 'R39_DENSE_R1_K01C_TEACHER_IDENTITY_NOT_A_TEACHER_QUALIFICATION'
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--skip-model-hash', action='store_true', help='a rehearsal: the 18 GB are not hashed, so not verified')
    args = parser.parse_args()
    value = check(model_hash=not args.skip_model_hash)
    digest = common.write_new(args.out, value)
    print(json.dumps({'node': NODE, 'verified': value['verified'], 'sha256': digest,
                      'model': {k: value['model'][k] for k in ('bytes', 'matches')},
                      'binary_matches': value['binary']['matches'], 'protocol_matches': value['protocol']['matches'],
                      'architecture': (value['gguf'] or {}).get('metadata', {}).get('general.architecture'),
                      'tensor_types': (value['gguf'] or {}).get('tensor_types')}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
