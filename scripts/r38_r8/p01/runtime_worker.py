"""R38-R8 P01: the post-MoE compensation interface of the native K64.

The interface is a sidecar (`post_moe.cpp`) linked against the pinned flex libraries: the server
binary, the libraries and the model keep their hashes. The sidecar takes the argument parser, the
model parameters and the context parameters of the server through its own library, so a pass
without a hook is the arithmetic path of llama-server. A pass with a hook adds a gated
correction to block outputs (`l_out-<L>`) through the eval callback of the scheduler:

    out = y + gate(y) * bound(up(rms(y - source)))

One lease runs the pinned server on the check rows (the current native baseline), then the
sidecar: a pass without the hook, a pass with the hook and every weight read as zero, and a
probe pass per module with non-zero weights, forced on the token ids of the pass without the
hook so that every compared step has the same prefix. Raw text, token ids and logits stay on
the V100; the worker receipt holds hashes and counts.

  build       CPU, no lease: compile the sidecar, record the hashes of source, log and program
  smoke       CPU, no lease: the pinned server and the sidecar on a synthetic prompt
  controller  the shared lease (the R7 controller); worker runs inside it
"""
import argparse
import hashlib
import json
import os
import random
import socket
import struct
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE.parents[1] / 'r38_r7', HERE.parents[1] / 'r38_r7' / 'a03',
           HERE.parents[1] / 'r38_r6' / 'a02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r8_common  # noqa: E402
import baseline_worker as b7  # noqa: E402
import panels  # noqa: E402
import teacher_panel  # noqa: E402

common = r8_common.r7

LABEL = 'MT_PRUNING_R38_R8_P01_RUNTIME'
SCOPE = 'R38_R8_RUNTIME_INTERFACE_NOT_A_QUALITY_RESULT'
PHASE = 'runtime'
BATCHES = {'runtime': 'r38-r8-p01-runtime-v%d', 'build': 'r38-r8-p01-build-v%d', 'smoke': 'r38-r8-p01-smoke-v%d'}
LEASE = (30, 1500)
FORWARDED = ('build_version', 'panel_version', 'startup_seconds', 'request_timeout')
DEFAULTS = {'build_version': 1, 'panel_version': 1, 'startup_seconds': 900, 'request_timeout': 300}
SIDECAR = 'post_moe.cpp'
PROGRAM = 'post_moe'

ROOT = r8_common.ROOT
FLEX = ROOT / 'r28-flex'
SOURCE = FLEX / 'llama.cpp'
BIN = FLEX / 'build/bin'
CONDA = ROOT / 'r20-r1/conda'
COMPILER = CONDA / 'bin/x86_64-conda-linux-gnu-g++'
CUDA_STUB = CONDA / 'targets/x86_64-linux/lib/stubs/libcuda.so'
INCLUDES = ('common', 'include', 'ggml/include', 'gguf/include', 'tools/mtmd', 'vendor')
LIBRARIES = ('llama-common', 'llama', 'ggml', 'ggml-cpu', 'ggml-cuda', 'ggml-base')
K64 = common.mw.l02_worker.MODEL
K64_SHA256 = r8_common.MODEL_SHA256
EOS, VOCAB = common.mw.l02_worker.EOS, common.mw.l02_worker.VOCAB
SERVER_ONLY = ('--host', '--port', '--log-verbosity')    # options of the server the sidecar does not take

WIDTH, RANK, GATE_RANK, FIXED_GATE = 2048, 8, 8, 0.1
EPS = 1e-6
MODULES = (
    # a correction that reads the residual after block 15: the additive post-MoE form
    {'name': 'additive', 'layer': 15, 'source': -1, 'rank': RANK, 'gate_rank': 0, 'fixed_gate': FIXED_GATE,
     'bound': 0.0},
    # the L01 window: delta = h1 - h0 reads the residual after block 14 and corrects block 16;
    # a low-rank gate whose weights are zero (its bias decides) and the bound L01 registered
    {'name': 'window', 'layer': 16, 'source': 14, 'rank': RANK, 'gate_rank': GATE_RANK, 'gate_bias': -2.0,
     'bound_from': ('r38-r8-l01-check-v2', 'residual_bound')})
# down keeps the unit-RMS input at unit RMS; up makes the correction about a tenth of the state at most
PROBE = {'seed': 20261219, 'down_std': WIDTH ** -0.5, 'up_std': 0.05}
PASSES = ('off', 'zero', 'probe:15', 'probe:16', 'probe:15+16')
ORDER = (0, 1, 0, 2, 3)                  # the first row returns after another request
CAP = b7.CHECK_STEPS                     # 64: the step cap of the R7 decoder check
DUMP = 6                                 # logit rows kept per row and pass (first three, middle, last two)
TIE = 0.25                               # kv_generate.TIE_EPSILON: about eight float16 steps near 40
TOLERANCE = 2e-4                         # float32 sums in another order
BUFFER = re.compile(r'(\w+) +(model|KV|compute) +buffer size = +([\d.]+) MiB')


def buffers(log_path):
    """The buffers a program reports per backend and kind (MiB); the last value of a line wins."""
    text = Path(log_path).read_text(errors='replace')
    return {'%s %s' % (match.group(1), match.group(2)): float(match.group(3)) for match in BUFFER.finditer(text)}


class MemorySampler:
    """The used memory of the GPU read from nvidia-smi twice a second while a program runs."""

    def __init__(self, gpu):
        self.gpu, self.samples, self.stop_event, self.thread = gpu, [], threading.Event(), None

    def loop(self):
        while not self.stop_event.wait(0.5):
            try:
                done = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                                      capture_output=True, text=True, timeout=20)
                self.samples.append(int(done.stdout.split()[0]))
            except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                pass

    def __enter__(self):
        if self.gpu:
            self.thread = threading.Thread(target=self.loop, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop_event.set()
        if self.thread:
            self.thread.join()

    def peak(self):
        return max(self.samples) if self.samples else None


TOKEN_IDENTICAL, TOP2_TIES, DIVERGENCE = ('KV_CACHE_TOKEN_IDENTICAL_ON_PANEL', 'KV_CACHE_DIVERGES_ONLY_AT_TOP2_TIES',
                                          'KV_CACHE_DIVERGENCE_DO_NOT_USE')
CACHE_RANK = {TOKEN_IDENTICAL: 0, TOP2_TIES: 1, DIVERGENCE: 2}
ACCEPTED = b7.ACCEPTED                      # the two statuses the R7 decoder check admits
REGISTRATION = {
    'interface': 'eval callback of the pinned libllama on l_out-<L>; float32 on the host, written back before '
                 'the next block reads the tensor',
    'form': 'out = y + gate(y) * bound(up(rms(y - source))); the correction of L01, direct arm, in the native path',
    'passes': list(PASSES),
    'zero': 'the hook with every weight read as zero: the state a fresh module of L01 starts from',
    'probe': 'non-zero weights of a registered seed, forced on the token ids of the off pass',
    'modules': [{k: v for k, v in m.items() if k != 'bound_from'} for m in MODULES],
    'rows': 'the four check rows of the R7 decoder check: per direction the shortest and the longest prompt of '
            'the development panel, %d steps; the first row runs again after the second request' % CAP,
    'equivalence': 'generated token ids of the off pass against the pinned server of the same batch (token exact); '
                   'logits and the terminal norm of the zero pass bitwise against the off pass',
    'cache': 'the cached steps against a fresh pass over the same tokens at the kept positions, read with the '
             'statuses of R5 and the tie margin of %s logit units' % TIE,
    'arithmetic': 'every dumped correction recomputed in float32 from the dumped tensors, tolerance %s' % TOLERANCE,
    'tolerances_kept': 'no gate of evaluation is read or changed; no reference text and no score is computed'}

STATUS, FAILED = 'P01_INTERFACE_VERIFIED', 'P01_CHECKS_FAILED'


# ---------------------------------------------------------------- registration and arguments

def modules(bound=None):
    """The probe modules with the bound of L01 from its terminal check."""
    if bound is None:
        source, receipt = r8_common.terminal(MODULES[1]['bound_from'][0])
        bound = receipt[MODULES[1]['bound_from'][1]]
    out = []
    for module in MODULES:
        item = dict(module)
        item.pop('bound_from', None)
        item['bound'] = float(bound) if module['layer'] == 16 else module['bound']
        out.append(item)
    return out


def k64_spec():
    """The native K64 under the flex runtime: the model of S0, the pins of the A03 arm T1."""
    return {'T1': {'model': K64, 'model_sha256': K64_SHA256, 'binary': BIN / 'llama-server',
                   'binary_sha256': b7.NATIVE['T1']['binary_sha256'],
                   'runtime': dict(b7.NATIVE['T1']['runtime']), 'libraries': BIN, 'cpu_moe': 0}}


def compile_command(source, program):
    return ([str(COMPILER), '-std=c++17', '-O2'] + ['-I' + str(SOURCE / part) for part in INCLUDES]
            + [str(source), '-L' + str(BIN), '-Wl,--allow-shlib-undefined']
            + ['-l' + name for name in LIBRARIES]
            + ['-Wl,-rpath-link,' + str(BIN), str(CUDA_STUB), '-ldl', '-o', str(program)])


def environment(spec, gpu=True):
    """The environment of the native server, with the libraries the common library needs."""
    env = b7.native_environment('T1', spec)
    env['LD_LIBRARY_PATH'] = env['LD_LIBRARY_PATH'] + ':' + str(CONDA / 'lib')
    if not gpu:
        env['CUDA_VISIBLE_DEVICES'] = ''
    return env


def with_option(command, flag, value):
    out = list(command)
    if flag not in out:
        raise ValueError('the command has no %s' % flag)
    out[out.index(flag) + 1] = str(value)
    return out


def sidecar_arguments(server_command):
    """The server command without the options only the server has: what the sidecar's parser takes."""
    out, skip = [], 0
    for item in server_command[1:]:
        if skip:
            skip -= 1
        elif item in SERVER_ONLY:
            skip = 1
        else:
            out.append(item)
    return out


def digest_ids(ids):
    """kv_generate.digest_ids; the torch module is not imported for one line."""
    return hashlib.sha256(json.dumps(list(ids), separators=(',', ':')).encode()).hexdigest()


def check_rows(panel_rows):
    chosen = b7.check_rows(panel_rows)
    return [dict(row, name='r%d' % index) for index, row in enumerate(chosen)]


def spec_rows(rows):
    """The rows in the order the sidecar runs them, prompts only."""
    return [{'name': row['name'], 'cap': row['generation_cap'], 'ids': list(row['ids'][:row['start']])}
            for row in (rows[index] for index in ORDER)]


def spec_text(rows):
    lines = ['eos %d' % EOS, 'vocab %d' % VOCAB, 'dump %d' % DUMP]
    for row in rows:
        lines.append('row %s %d %d %s' % (row['name'], row['cap'], len(row['ids']),
                                          ' '.join(str(token) for token in row['ids'])))
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------- weights

def write_weights(path, items, seed):
    """The R8PM1 file: little-endian float32 arrays in the order the sidecar reads them."""
    rng = random.Random(seed)

    def normal(count, std):
        return b''.join(struct.pack('<f', rng.gauss(0.0, std)) for _ in range(count))

    def zeros(count):
        return struct.pack('<f', 0.0) * count

    parts = [b'R8PM1\n', struct.pack('<ii', WIDTH, len(items))]
    for module in items:
        rank, gate_rank = module['rank'], module['gate_rank']
        parts.append(struct.pack('<iiiifff', module['layer'], module['source'], rank, gate_rank,
                                 float(module['bound']), EPS, float(module.get('fixed_gate', 0.0))))
        parts.append(normal(rank * WIDTH, PROBE['down_std']))
        parts.append(normal(WIDTH * rank, PROBE['up_std']))
        # the gate weights stay at zero: the bias of the registered gate decides
        parts.append(zeros(gate_rank * WIDTH) if gate_rank else b'')
        parts.append(zeros(WIDTH * gate_rank) if gate_rank else b'')
        parts.append(struct.pack('<f', module.get('gate_bias', 0.0)) * WIDTH)
    data = b''.join(parts)
    with Path(path).open('xb') as handle:
        handle.write(data)
    return data


def read_weights(path):
    """The modules of a weights file with float32 arrays."""
    import numpy as np
    raw = Path(path).read_bytes()
    if raw[:6] != b'R8PM1\n':
        raise ValueError('weights magic')
    width, count = struct.unpack_from('<ii', raw, 6)
    at, out = 14, []
    for _ in range(count):
        layer, source, rank, gate_rank, bound, eps, fixed = struct.unpack_from('<iiiifff', raw, at)
        at += 28

        def take(elements):
            nonlocal at
            values = np.frombuffer(raw, dtype='<f4', count=elements, offset=at).copy()
            at += 4 * elements
            return values

        out.append({'layer': layer, 'source': source, 'rank': rank, 'gate_rank': gate_rank, 'bound': bound,
                    'eps': eps, 'fixed_gate': fixed, 'down': take(rank * width), 'up': take(width * rank),
                    'gate_down': take(gate_rank * width), 'gate_up': take(width * gate_rank),
                    'gate_bias': take(width)})
    if at != len(raw):
        raise ValueError('weights file has trailing bytes')
    return out


# ---------------------------------------------------------------- the two programs

def run_server(command, env, rows, out, startup_seconds, request_timeout, check=None):
    """The pinned server on the rows with the frozen protocol: token prompts, greedy, raw captures."""
    protocol = teacher_panel.load_protocol()
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    command = with_option(command, '--port', port)
    model = command[command.index('--model') + 1]
    out.mkdir(mode=0o700, exist_ok=False)
    log = out / 'server.log'
    result, started = {}, time.monotonic()
    with log.open('xb') as handle:
        child = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            teacher_panel.wait_for_health(child, port, log, startup_seconds)
            with urlopen('http://127.0.0.1:%d/props' % port, timeout=10) as response:
                props = json.load(response)
            if props.get('model_path') != model:
                raise RuntimeError('the native server loaded another model')
            common.mw.write_new(out / 'props.json', props)
            for index, row in enumerate(rows):
                if check:
                    check()
                if child.poll() is not None:
                    raise RuntimeError('native server exit')
                captured = protocol.request_once(port, protocol.body(row['ids'], row['cap']), log, request_timeout,
                                                 out / ('request-%03d' % index))
                verified = captured['verified']
                result[row['name']] = {'finish': verified['finish'], 'tokens': verified['tokens'],
                                       'generated': len(verified['tokens']),
                                       'ids_sha256': digest_ids(verified['tokens']),
                                       'request_sha256': captured['request_sha256'],
                                       'response_sha256': captured['response_sha256'],
                                       'prompt_ms': verified['timings']['prompt_ms'],
                                       'predicted_ms': verified['timings']['predicted_ms']}
        finally:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
    common.mw.write_new(out / 'raw-v100-only.json', {name: record.pop('tokens') for name, record in result.items()})
    return {'rows': result, 'seconds': time.monotonic() - started, 'command': command,
            'protocol_sha256': teacher_panel.PROTOCOL_SHA256,
            'props': {'model_path': props.get('model_path'), 'total_slots': props.get('total_slots'),
                      'build_info': props.get('build_info'), 'eos_token': props.get('eos_token'),
                      'n_ctx': (props.get('default_generation_settings') or {}).get('n_ctx')}}


def run_sidecar(program, arguments, spec, weights, out, passes, timeout, env, check=None):
    """One run of the sidecar: every pass over every row of the spec, in its own directory."""
    command = [str(program), '--spec', str(spec), '--weights', str(weights), '--out', str(out),
               '--passes', ','.join(passes), '--'] + [str(item) for item in arguments]
    log = Path(str(out) + '.log')
    with log.open('xb') as handle:
        done = subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=timeout)
    receipt = out / 'receipt.json'
    if check:
        check()
    if done.returncode != 0 or not receipt.is_file():
        raise RuntimeError('the sidecar did not finish (rc %d): %s' % (
            done.returncode, log.read_text(errors='replace')[-1500:]))
    return json.loads(receipt.read_bytes()), command


# ---------------------------------------------------------------- reading

def tag(name):
    """A pass name as the sidecar writes it in a directory name."""
    return name.replace(':', '-')


def logits_hashes(raw, sidecar, keep=False):
    """sha256 of every kept logit row (pass, row, position); the rows are removed after hashing."""
    out = {}
    for item in sidecar['passes']:
        for record in item['rows']:
            if 'dumps' not in record:
                continue
            hashes = out.setdefault(item['name'], {}).setdefault(record['name'], {})
            for position, path in record['dumps'].items():
                data = Path(path).read_bytes()
                hashes[position] = {'sha256': r8_common.sha256_bytes(data), 'bytes': len(data)}
                if not keep:
                    os.unlink(path)
    for item in sidecar['passes']:
        folder = raw / item['name']
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
    return out


def hook_accounting(item, hook, active):
    """The calls, tokens and hook applications a pass must show: every generation and every
    fresh pass of a hooked pass. `active` is the number of modules the pass applies."""
    ubatch = item['n_ubatch']
    prompts, totals = {}, {'prefill_calls': 0, 'decode_calls': 0, 'prefill_tokens': 0, 'decode_tokens': 0}
    for record in item['rows']:
        name = record.get('repeat_of', record['name'])
        if 'repeat_of' not in record:
            prompts[name] = record['prompt_tokens']
        prompt = prompts[name]
        fed = record['steps'] - (1 if record['finish'] == 'eog' else 0)
        totals['prefill_calls'] += -(-prompt // ubatch)
        totals['prefill_tokens'] += prompt
        totals['decode_calls'] += fed
        totals['decode_tokens'] += fed
        for recompute in record.get('recompute', []):
            totals['prefill_calls'] += -(-recompute['tokens'] // ubatch)
            totals['prefill_tokens'] += recompute['tokens']
    expected = dict(totals, applied=(totals['prefill_tokens'] + totals['decode_tokens']) * active,
                    applied_calls=(totals['prefill_calls'] + totals['decode_calls']) * active)
    mismatches = {key: [expected[key], hook.get(key)] for key in expected if expected[key] != hook.get(key)}
    return {'active_modules': active, 'expected': expected, 'mismatches': mismatches}


def cache_status(records):
    """The statuses of the R5 decoder check over the fresh passes of one pass."""
    if not records:
        return None
    if all(record['argmax_equal'] for record in records):
        return TOKEN_IDENTICAL
    if all(record['argmax_equal'] or record['cached_margin'] < TIE or record['fresh_margin'] < TIE
           for record in records):
        return TOP2_TIES
    return DIVERGENCE


def module_trace(module, prefix):
    """The correction of one dumped position recomputed in float32; its gaps to the sidecar's."""
    import numpy as np

    def load(name):
        return np.fromfile(str(prefix) + '-' + name + '.f32', dtype='<f4')

    y, delta, n, a, c, g, out = (load(key) for key in ('y', 'delta', 'n', 'a', 'c', 'g', 'out'))
    source = load('source') if module['source'] >= 0 else None
    delta_hat = y - source if source is not None else y
    rms = np.sqrt((delta_hat * delta_hat).sum(dtype=np.float32) / np.float32(len(y)) + np.float32(module['eps']))
    n_hat = delta_hat / rms
    n_hat[~np.isfinite(n_hat)] = 0.0
    a_hat = module['down'].reshape(module['rank'], -1) @ n_hat
    c_hat = module['up'].reshape(-1, module['rank']) @ a_hat
    if module['bound'] > 0:
        bound = np.float32(module['bound'])
        c_hat = bound * np.tanh(c_hat / bound)
    if module['gate_rank'] == 0:
        g_hat = np.full(len(y), module['fixed_gate'], dtype=np.float32)
    else:
        gate_a = module['gate_down'].reshape(module['gate_rank'], -1) @ y
        g_hat = 1.0 / (1.0 + np.exp(-(module['gate_up'].reshape(-1, module['gate_rank']) @ gate_a
                                      + module['gate_bias'])))
    out_hat = y + g_hat * c_hat
    pairs = (('delta', delta_hat, delta), ('n', n_hat, n), ('a', a_hat, a), ('c', c_hat, c), ('g', g_hat, g),
             ('out', out_hat, out))
    return {'trace': str(prefix), 'layer': module['layer'],
            'gaps': {name: float(np.max(np.abs(hat - got))) for name, hat, got in pairs},
            'passed': all(bool(np.allclose(hat, got, rtol=TOLERANCE, atol=TOLERANCE)) for _, hat, got in pairs),
            'state_rms': float(np.sqrt(np.mean(y.astype(np.float64) ** 2))),
            'correction_rms': float(np.sqrt(np.mean((g_hat * c_hat).astype(np.float64) ** 2))),
            'nonfinite_inputs': int(sum(int(np.count_nonzero(~np.isfinite(v))) for v in (y, delta, n, a, c, g, out)))}


def speed(passes, server=None):
    """The time of the first request of every row in every pass; the fresh passes are not in it.
    The server, when given, is read the same way from its own timings."""
    out = {}
    for item in passes:
        rows = [row for row in item['rows'] if 'repeat_of' not in row]
        steps = [row['decode_ms_per_step'] for row in rows if row['decode_ms_per_step'] is not None]
        out[item['name']] = {'prefill_ms_mean': sum(row['prompt_ms'] for row in rows) / len(rows),
                             'prefill_ms_max': max(row['prompt_ms'] for row in rows),
                             'decode_ms_per_step_mean': sum(steps) / len(steps) if steps else None,
                             'decode_ms_per_step_max': max(steps) if steps else None}
    if server is not None:
        rows = [row for row in server.values() if row.get('predicted_ms') is not None]
        out['server'] = {'prefill_ms_mean': sum(row['prompt_ms'] for row in rows) / len(rows),
                         'prefill_ms_max': max(row['prompt_ms'] for row in rows),
                         'decode_ms_per_step_mean': sum(row['predicted_ms'] / row['generated'] for row in rows) / len(rows),
                         'decode_ms_per_step_max': max(row['predicted_ms'] / row['generated'] for row in rows)}
    return out


def analyze(server, sidecar, raw, weights_path):
    """Every check of the batch from the two programs' output. No text, no score."""
    passes = sidecar['passes']
    by_name = {item['name']: item for item in passes}
    off_rows = {record['name']: record for record in by_name['off']['rows'] if 'repeat_of' not in record}
    hooks = {hook['pass']: hook for hook in sidecar['hooks']}
    hashes = logits_hashes(raw, sidecar)
    checks = {}

    equal = {name: digest_ids(record['ids']) == server[name]['ids_sha256']
             for name, record in off_rows.items() if name in server}
    checks['off_equals_server'] = {'ok': len(equal) == len(server) == len(off_rows) and all(equal.values()),
                                   'rows': equal}
    zero = by_name['zero']
    zero_rows = {name: all(hashes['zero'][name][position] == hashes['off'][name][position]
                           for position in hashes['off'][name]) for name in hashes['off'] if name in hashes['zero']}
    all_zero = zero['against_off']['_all']
    # the off pass reads no norm (it has no callback): the zero pass is checked on logits
    checks['zero_equals_off'] = {'ok': bool(zero_rows) and all(zero_rows.values()) and all_zero['logits']['bitwise'],
                                 'kept_rows_bitwise': zero_rows, 'logits': all_zero['logits']}
    repeats = [(item['name'], record['name']) for item in passes for record in item['rows'] if 'repeat_of' in record
               and not (record['ids_equal'] and record['step_count_equal'] and record['logits']['bitwise']
                        and record['norm']['bitwise'])]
    checks['request_reset'] = {'ok': not repeats, 'repeats': sum('repeat_of' in r for p in passes for r in p['rows']),
                               'failed': repeats}
    count = len(sidecar['modules'])
    accounting = {item['name']: hook_accounting(item, hooks[item['name']], len(item['layers']) or count)
                  for item in passes if item['hooked']}
    checks['hook_calls'] = {'ok': all(not value['mismatches'] for value in accounting.values()), 'passes': accounting}
    checks['hook_write'] = {'ok': all(hook['readback_failures'] == 0 and hook['guarded'] == 0
                                      for hook in sidecar['hooks'] if hook['hooked']),
                            'readback_failures': sum(h['readback_failures'] for h in sidecar['hooks']),
                            'guarded': sum(h['guarded'] for h in sidecar['hooks'])}
    probes = {item['name']: {name: value for name, value in item['against_off'].items() if name != '_all'}
              for item in passes if item['hooked'] and not item['zero']}
    checks['probe_reaches_logits_and_terminal_norm'] = {
        'ok': bool(probes) and all(value['logits']['max_abs'] > 0 and value['norm']['max_abs'] > 0
                                   for rows in probes.values() for value in rows.values())}
    weights = {module['layer']: module for module in read_weights(weights_path)}
    # the sidecar keeps the dumped positions of a pass and a row under raw/<pass>-<row>/
    traces = [module_trace(weights[layer], str(raw / ('%s-%s' % (tag(item['name']), record['name']))
                                         / ('%s-L%d' % (moment, layer))))
              for item in passes if item['hooked'] and not item['zero'] for record in item['rows'] if 'recompute' in record
              for moment in ('prefill', 'decode0') for layer in item['layers']]
    checks['module_arithmetic'] = {'ok': bool(traces) and all(trace['passed'] for trace in traces), 'traces': traces}
    cache = {item['name']: cache_status([record for row in item['rows'] for record in row.get('recompute', [])])
             for item in passes}
    # the cached steps of every pass stay in the two statuses the R7 decoder check admits; whether a
    # hooked pass reads worse than the off pass is reported, not hidden
    checks['cache_statuses_accepted'] = {'ok': all(status in ACCEPTED for status in cache.values()), 'statuses': cache,
                                         'worse_than_off': [name for name, status in cache.items()
                                                            if CACHE_RANK[status] > CACHE_RANK[cache['off']]]}
    failed = [name for name, value in checks.items() if not value['ok']]

    summary = []
    for item in passes:
        rows = []
        for record in item['rows']:
            row = {key: record[key] for key in ('name', 'finish', 'steps')}
            if 'repeat_of' in record:
                row.update(repeat_of=record['repeat_of'], ids_equal=record['ids_equal'], logits=record['logits'])
            else:
                row.update(prompt_tokens=record['prompt_tokens'], ids_sha256=digest_ids(record['ids']),
                           first_divergence=record['first_divergence'])
            fed = record['steps'] - (1 if record['finish'] == 'eog' else 0)
            # a repeated request is timed by the sidecar only as a whole
            row.update(prompt_ms=record.get('prompt_ms'), decode_ms=record.get('decode_ms'),
                       decode_ms_per_step=record['decode_ms'] / fed if fed and 'decode_ms' in record else None)
            rows.append(row)
        summary.append({'name': item['name'], 'hooked': item['hooked'], 'zero': item['zero'],
                        'layers': item['layers'], 'rows': rows, 'against_off': item['against_off'],
                        'hook': hooks[item['name']], 'cache': cache[item['name']], 'seconds': item['seconds']})
    return {'status': STATUS if not failed else FAILED, 'checks': checks, 'checks_failed': failed,
            'passes': summary, 'logits_sha256': hashes}


# ---------------------------------------------------------------- modes

def build(args):
    """Compile the sidecar against the pinned libraries; nothing here touches the GPU."""
    os.umask(0o077)
    out = ROOT / (BATCHES['build'] % args.version)
    out.mkdir(mode=0o700, exist_ok=False)
    spec = k64_spec()
    identity = {'binary_sha256': r8_common.sha256_file(BIN / 'llama-server'),
                'runtime_sha256': {name: r8_common.sha256_file(BIN / name) for name in sorted(spec['T1']['runtime'])}}
    if identity['binary_sha256'] != spec['T1']['binary_sha256'] or identity['runtime_sha256'] != spec['T1']['runtime']:
        raise RuntimeError('native runtime drift')
    source = HERE / SIDECAR
    program = out / PROGRAM
    command = compile_command(source, program)
    started = time.monotonic()
    # the compiler writes its intermediate files under the build directory: the shared /tmp of the
    # host has a quota per user (r38-r8-p01-build-v1 stopped on it)
    with (out / 'compile.log').open('xb') as handle:
        done = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, timeout=900,
                              env=dict(os.environ, TMPDIR=str(out)))
    if done.returncode != 0 or not program.is_file():
        raise RuntimeError('the sidecar did not compile: %s' % (out / 'compile.log').read_text(errors='replace')[-2000:])
    receipt = {'schema': 'R38-R8-P01-BUILD-v1', 'status': 'P01_SIDECAR_COMPILED', 'batch': out.name,
               'source_commit': args.source_commit,
               'source': {'path': 'scripts/r38_r8/p01/' + SIDECAR, 'sha256': r8_common.sha256_file(source)},
               'program': {'path': str(program), 'sha256': r8_common.sha256_file(program), 'bytes': program.stat().st_size},
               'compile_log_sha256': r8_common.sha256_file(out / 'compile.log'), 'command': command,
               'compiler': str(COMPILER), 'tree': str(SOURCE), 'identity': identity, 'gpu': 'not used',
               'seconds': time.monotonic() - started}
    common.mw.write_new(out / 'build.json', receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return receipt


def run(args, out, rows, gpu, bound, check=None):
    """The server, the sidecar and the checks; the same code under the lease and in the smoke."""
    build_dir = ROOT / (BATCHES['build'] % args.build_version)
    built = json.loads((build_dir / 'build.json').read_bytes())
    spec = k64_spec()
    if gpu:
        identity = b7.verify_native('T1', spec)
    else:
        identity = {'model_sha256': K64_SHA256, 'model_verified': False,
                    'binary_sha256': r8_common.sha256_file(BIN / 'llama-server')}
    program = Path(built['program']['path'])
    if (r8_common.sha256_file(program) != built['program']['sha256']
            or r8_common.sha256_file(HERE / SIDECAR) != built['source']['sha256']):
        raise RuntimeError('the sidecar or its source changed since the build')
    items = modules(bound)
    weights = out / 'weights.bin'
    weights_sha256 = r8_common.sha256_bytes(write_weights(weights, items, PROBE['seed']))
    ordered = spec_rows(rows)
    spec_path = out / 'spec.txt'
    with spec_path.open('x', encoding='utf-8') as handle:
        handle.write(spec_text(ordered))
    env = environment(spec, gpu)
    threads = getattr(args, 'threads', None)
    command = b7.native_command('T1', 0, spec) if gpu else with_option(
        with_option(b7.native_command('T1', 0, spec), '--n-gpu-layers', 0), '--threads', threads)
    with MemorySampler(gpu) as sampler:
        server = run_server(command, env, ordered, out / 'server', args.startup_seconds, args.request_timeout, check)
    server_memory = {'peak_mib': sampler.peak(), 'samples': len(sampler.samples),
                     'buffers_mib': buffers(out / 'server' / 'server.log')}
    started = time.monotonic()
    with MemorySampler(gpu) as sampler:
        sidecar, sidecar_command = run_sidecar(program, sidecar_arguments(command), spec_path, weights, out / 'sidecar',
                                               PASSES, SIDECAR_TIMEOUT if gpu else 3600, env, check)
    sidecar_memory = {'peak_mib': sampler.peak(), 'samples': len(sampler.samples),
                      'buffers_mib': buffers(str(out / 'sidecar') + '.log')}
    analysis = analyze(server['rows'], sidecar, out / 'sidecar' / 'raw', weights)
    analysis['speed'] = speed(analysis['passes'], server['rows'])
    return {
            'memory': {'server': server_memory, 'sidecar': sidecar_memory},'identity': identity, 'build': built, 'server': server, 'sidecar_command': sidecar_command,
            'weights_sha256': weights_sha256, 'modules': items,
            'sidecar': {'receipt_sha256': r8_common.sha256_file(out / 'sidecar' / 'receipt.json'),
                        'arguments': sidecar['arguments'], 'context': sidecar['context'], 'model': sidecar['model'],
                        'width': sidecar['width'], 'layers': sidecar['layers'], 'vocab': sidecar['vocab'],
                        'seconds': sidecar['seconds']},
            'seconds_sidecar': time.monotonic() - started, 'analysis': analysis}


SIDECAR_TIMEOUT = 900                    # of the 1500 s the lease allows


def worker(args):
    """Inside the lease: the pinned server and the sidecar on the check rows."""
    panel, preflight = panels.load_panels(args.panel_version)
    rows = check_rows(panel['rows'])
    if any(len(row['ids'][:row['start']]) + row['generation_cap'] > teacher_panel.CONTEXT for row in rows):
        raise RuntimeError('a row exceeds the native context')

    def run_batch(args_, folder):
        started = time.monotonic()
        result = run(args_, folder, rows, True, None, lambda: r8_common.guard(args)())
        result.update(batch=args.batch, phase=PHASE, source_commit=args.source_commit,
                      status=result['analysis']['status'], checks_failed=result['analysis']['checks_failed'],
                      panel_sha256=preflight['panel_sha256'], registration=REGISTRATION,
                      rows=[{key: row[key] for key in ('name', 'panel', 'direction', 'group', 'start', 'generation_cap',
                                                        'token_record_sha256')} for row in rows],
                      seconds=time.monotonic() - started, scope=SCOPE, promotion_eligible=False)
        return result

    return common.worker_shell(args, run_batch, args.batch)


def smoke(args):
    """The pinned server and the sidecar on the CPU with a synthetic prompt; no lease, no panel."""
    os.umask(0o077)
    out = ROOT / (BATCHES['smoke'] % args.version)
    out.mkdir(mode=0o700, exist_ok=False)
    rows = [{'name': 'r%d' % index, 'generation_cap': args.steps, 'start': 8 + 4 * index,
             'ids': [1000 + 37 * index + step for step in range(8 + 4 * index)]} for index in range(4)]
    started = time.monotonic()
    result = run(args, out, rows, False, 0.15)
    result.update(batch=out.name, mode='smoke', source_commit=args.source_commit, gpu='not used',
                  seconds=time.monotonic() - started)
    common.mw.write_new(out / 'smoke.json', result)
    view = {'status': result['analysis']['status'], 'checks_failed': result['analysis']['checks_failed'],
            'off_equals_server': result['analysis']['checks']['off_equals_server']['rows'],
            'speed': result['analysis']['speed'], 'memory': result['memory'],
            'cache': result['analysis']['checks']['cache_statuses_accepted']['statuses'],
            'hook': {name: {'mismatches': value['mismatches']} for name, value in
                     result['analysis']['checks']['hook_calls']['passes'].items()},
            'seconds': result['seconds']}
    print(json.dumps(view, sort_keys=True, indent=1), flush=True)
    return 0


def forward(args):
    """The worker arguments after the source commit: phase and version first, so the worker
    resolves the batch the controller reserved."""
    return (['--phase', args.phase, '--version', str(args.version)]
            + [item for name in FORWARDED for item in ('--' + name.replace('_', '-'), str(getattr(args, name)))])


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('controller', 'worker'):
        p = sub.add_parser(name)
        p.add_argument('--source-commit', required=True)
        p.add_argument('--phase', choices=[PHASE], default=PHASE)
        p.add_argument('--version', type=int, default=1)
        for field in FORWARDED:
            p.add_argument('--' + field.replace('_', '-'), type=int, default=DEFAULTS[field])
        if name == 'controller':
            p.add_argument('--max-minutes', type=int)
            p.add_argument('--timeout-s', type=int)
    p = sub.add_parser('build')
    p.add_argument('--source-commit', required=True)
    p.add_argument('--version', type=int, default=1)
    p = sub.add_parser('smoke')
    p.add_argument('--source-commit', required=True)
    p.add_argument('--version', type=int, default=1)
    p.add_argument('--build-version', type=int, default=1)
    for field in ('startup_seconds', 'request_timeout', 'threads', 'steps'):
        p.add_argument('--' + field.replace('_', '-'), type=int, default=DEFAULTS.get(field, 6))
    return parser


def resolve_batch(args):
    return BATCHES[args.phase if args.mode in ('controller', 'worker') else args.mode] % args.version


def main():
    args = build_parser().parse_args()
    args.batch = resolve_batch(args)
    if args.mode == 'controller':
        args.max_minutes = args.max_minutes or LEASE[0]
        args.timeout_s = args.timeout_s or LEASE[1]
        raise SystemExit(common.controller(args, Path(__file__), LABEL, args.phase, forward))
    try:
        if args.mode == 'worker':
            raise SystemExit(worker(args))
        if args.mode == 'build':
            build(args)
            return 0
        raise SystemExit(smoke(args))
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(4)


if __name__ == '__main__':
    main()
