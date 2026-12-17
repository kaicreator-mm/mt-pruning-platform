"""R38-R7 A03: the four baselines on the development panels.

T0 (original K128) and T1 (existing K96) run through the pinned native server with the
frozen greedy protocol; S0 (K64) and S1 (K64 + B01@128) run through the cached decoder,
which this panel's own decoder check must admit first (A02: the cached decoder stays the
research runtime for non-memory arms under its existing rule). Each phase is one no-replay
batch under the shared lease. The controller is torch-free.

Raw text and token ids stay on the V100; receipts hold hashes, counts and scores.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent, HERE.parents[1] / 'r38_r6_1', HERE.parents[1] / 'r38_r6' / 'a02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common
import panels
import memory_worker as mw
import teacher_panel

ROOT = mw.ROOT
LABEL = 'MT_PRUNING_R38_R7_A03_BASELINES'
SCOPE = 'R38_R7_DEVELOPMENT_ONLY_NOT_INDEPENDENT_QUALITY'
BATCHES = {'kvcheck': 'r38-r7-a03-kvcheck-v%d', 'torch': 'r38-r7-a03-torch-v%d',
           'native': 'r38-r7-a03-native-v%d'}
LEASES = {'kvcheck': (60, 3300), 'torch': (175, 10200), 'native': (170, 9900)}
ACCEPTED = ('KV_CACHE_TOKEN_IDENTICAL_ON_PANEL', 'KV_CACHE_DIVERGES_ONLY_AT_TOP2_TIES')
CHECK_STEPS = 64
MAX_FULL_PREFIX_ROWS = 96          # about 75 minutes of full-prefix generation on one lease
START = ('r38-r5-b01-train-v8', 128)          # B01@128, the frozen R5 candidate
TORCH_ARMS = ('S0', 'S1')
NATIVE_ARMS = ('T0', 'T1')
ARM_MEANING = {'S0': 'K64_FUSION_BASE', 'S1': 'K64_PLUS_B01_AT_128',
               'T0': 'ORIGINAL_K128_NATIVE', 'T1': 'EXISTING_K96_SWAP8_NATIVE'}
# Native runtime pins: the K128 teacher profile of R38-R6 A02 and the flex runtime the K96
# candidates were measured with (R37 D04, I55), with every expert layer on the GPU.
NATIVE = {
    'T0': {'model': ROOT / 'r30-fast-teacher-v1/k128-q4_k_m.gguf',
           'model_sha256': teacher_panel.MODEL_SHA256,
           'binary': teacher_panel.BINARY, 'binary_sha256': teacher_panel.BINARY_SHA256,
           'libraries': teacher_panel.LIBS, 'cpu_moe': 40},
    'T1': {'model': ROOT / 'r28-candidates/swap8-96-q4_k_m.gguf',
           'model_sha256': 'adfbede85ca07d13646a5abd835c8974e73a12e23ad07287bec3d3bcc053290d',
           'binary': ROOT / 'r28-flex/build/bin/llama-server',
           'binary_sha256': '5cb0f99a3dd420ef804ce570c76a2e47226497a66f49ec6a3a123753577855cf',
           'runtime': {
               'libllama-server-impl.so': '70daf677dfc2238b9df2b841d1eb6fe541ee86634557b6887cf444fc680719de',
               'libggml-cuda.so.1.1.0': 'a6f737ab6b63d7bb608ddc38517b72fc480801f7fedecbe4d607c78f656e956e',
               'libggml-cpu.so.1.1.0': 'cb4671be500c2c3d80a149f9b08d4334dc4e960e61dcfe669803576b2ff0231f',
               'libggml-base.so.1.1.0': 'f5f23cb9ffd543a2b2571c6a038bf9d279f0a2eb8d0b0008d2e210406dad87bd',
               'libllama.so.1.1.0': '8871ebda57ce6089c71c381579e0062a1c49e9bb2cdf0fd6dfd0cc6616a95110',
               'libllama-common.so.1.1.0': '577b2ac3228862d5901954a6f5df2c8cea2bc279baf58dacfdb3993e0db1c706',
               'libggml.so.1.1.0': '04394e0d8c41c345ba0e2df493fcd8d8bd19acf42cfba334b781e6ad51a81072'},
           'libraries': ROOT / 'r28-flex/build/bin', 'cpu_moe': 0}}
FORWARDED = ('panel_version', 'kvcheck_version', 'probe_steps', 'decoder', 'request_timeout',
             'startup_seconds', 'rows')
DEFAULTS = {'panel_version': 1, 'kvcheck_version': 1, 'probe_steps': 8, 'decoder': 'cached',
            'request_timeout': 900, 'startup_seconds': 900, 'rows': 'all'}
ROW_SETS = ('all', 'screen', 'rest-a', 'rest-b')


def torch_batch(arm, rows, version):
    """One torch arm on one row set: a full-prefix batch of its own."""
    return 'r38-r7-a03-torch-%s-%s-v%d' % (arm.lower(), rows, version)


def resolve_batch(args):
    arms = getattr(args, 'arms', None) or []
    single = len(arms) == 1
    if args.phase == 'native' and single:
        # One native arm per batch: a server failure of one model loses nothing of the other.
        return 'r38-r7-a03-native-%s-v%d' % (arms[0].lower(), args.version)
    if args.phase == 'torch' and single:
        return torch_batch(arms[0], args.rows, args.version)
    return BATCHES[args.phase] % args.version


def row_set(rows, name):
    """The rows of one named set: all, SCREEN-64, or one of the two halves of the other rows."""
    if name == 'all':
        return list(rows)
    rest = [row for row in rows if not row['screen']]
    if name == 'screen':
        return [row for row in rows if row['screen']]
    half = (len(rest) + 1) // 2
    return rest[:half] if name == 'rest-a' else rest[half:]


def check_rows(rows):
    """The rows of the decoder check: per direction the shortest and the longest prompt,
    each cut to the check length so the full-prefix pass stays inside one lease."""
    chosen = []
    for direction in panels.DIRECTIONS:
        subset = sorted((r for r in rows if r['direction'] == direction), key=lambda r: (r['start'], r['group']))
        for row in (subset[0], subset[-1]):
            chosen.append(dict(row, generation_cap=CHECK_STEPS))
    return chosen


def native_command(arm, port, spec=None):
    """The frozen native greedy profile with the model and expert placement of one arm."""
    spec = (NATIVE if spec is None else spec)[arm]
    command = teacher_panel.server_command(port)
    command[0] = str(spec['binary'])
    command[command.index('--model') + 1] = str(spec['model'])
    command[command.index('--n-cpu-moe') + 1] = str(spec['cpu_moe'])
    return command


def native_environment(arm, spec=None):
    spec = (NATIVE if spec is None else spec)[arm]
    return dict(HOME='/home/cc', PATH=str(spec['binary'].parent) + ':/usr/bin:/bin', LANG='C.UTF-8',
                CUDA_VISIBLE_DEVICES='0', LD_LIBRARY_PATH=str(spec['libraries']),
                NO_PROXY='127.0.0.1,localhost')


def verify_native(arm, spec=None):
    """Model, server binary and runtime libraries match their pins."""
    spec = (NATIVE if spec is None else spec)[arm]
    if mw.l02_worker.sha256_file(spec['binary']) != spec['binary_sha256']:
        raise RuntimeError('native server binary drift: ' + arm)
    for name, expected in spec.get('runtime', {}).items():
        if mw.l02_worker.sha256_file(spec['binary'].parent / name) != expected:
            raise RuntimeError('native runtime drift: ' + name)
    if mw.l02_worker.sha256_file(spec['model']) != spec['model_sha256']:
        raise RuntimeError('native model drift: ' + arm)
    return {'model_path': str(spec['model']), 'model_sha256': spec['model_sha256'],
            'model_bytes': spec['model'].stat().st_size, 'binary_sha256': spec['binary_sha256'],
            'runtime_sha256': dict(spec.get('runtime', {})), 'n_cpu_moe': spec['cpu_moe'],
            'protocol_sha256': teacher_panel.PROTOCOL_SHA256}


def score_factory():
    return mw.b01_worker.score_factory(mw.b01_worker.load_tokenizer(mw.b01_worker.load_panel()[1]))


def summarize(records, rows, native=False):
    """Counts, chrF++ and speed by panel and direction. No text."""
    groups = {}
    for panel in panels.PANELS:
        for direction in panels.DIRECTIONS:
            subset = [(row, r) for row, r in zip(rows, records)
                      if row['panel'] == panel and row['direction'] == direction]
            if not subset:
                continue
            done = [r for _, r in subset]
            item = {'rows': len(done),
                    'eos': sum((r['finish'] == 'eos') if native else r['eos'] for r in done),
                    'capped': sum((r['finish'] == 'length') if native else r['capped'] for r in done),
                    'chrfpp_mean': sum(r['chrfpp'] for r in done) / len(done),
                    'generated_tokens': sum(r['generated_tokens'] for r in done),
                    'number_errors': sum((r['digit_multiset_diff'] or 0) > 0 for r in done)}
            groups['%s:%s' % (panel, direction)] = item
    return groups


def worker_kvcheck(args, out):
    """GPU: full-prefix outputs of the check rows, then the cached decoder against them."""
    import torch
    import b01_driver
    import kv_generate
    panel, preflight = panels.load_panels(args.panel_version)
    state, start = mw.eval_worker.load_checkpoint(*START)
    model = mw.stage2_worker.build_model(args.grouped)
    rows = check_rows(panel['rows'])

    def check():
        mw.stage2_worker.guard(args.batch)()

    adapters = {'S0': None, 'S1': mw.eval_worker.loaded_adapter(state)}
    reference = {arm: {} for arm in adapters}
    (out / 'full').mkdir(mode=0o700)        # generate_panel creates its target, not the parent
    for arm, adapter in adapters.items():
        records = b01_driver.generate_panel(
            rows, adapter, model['hidden'], model['logits'], score_factory(), check=check,
            frozen_identity=model['frozen_identity'], eos=mw.b01_worker.EOS, device='cuda',
            target=out / 'full' / arm, name=arm, cache=None)
        for row, result in zip(rows, records):
            reference[arm][row['token_record_sha256']] = result['generated_ids_sha256']

    def full_logits(candidate, ids):
        with torch.no_grad():
            tokens = torch.tensor(ids, device='cuda', dtype=torch.long)
            return model['logits'](model['hidden'](candidate, tokens, False)[:, -1:])

    started = time.monotonic()
    report = kv_generate.validate_decoder(
        kv_generate.KVDecoder(model['model'], mw.b01_worker.LAYERS), rows, reference,
        adapters=adapters, full_logits=full_logits, eos=mw.b01_worker.EOS, check=check,
        probe={arm: [0, 2] for arm in adapters}, probe_steps=args.probe_steps)
    report.update(batch=args.batch, source_commit=args.source_commit,
                  panel_sha256=preflight['panel_sha256'], model_sha256=mw.l02_worker.MODEL_SHA256,
                  checkpoint_batch=start['batch'], checkpoint_step=start['step'],
                  checkpoint_sha256=start['sha256'], check_steps=CHECK_STEPS,
                  kv_generate_sha256=mw.l02_worker.sha256_file(mw.R5 / 'kv_generate.py'),
                  seconds_cached=time.monotonic() - started, promotion_eligible=False)
    mw.write_new(out / 'kvcheck.json', report)
    return {'batch': args.batch, 'phase': 'kvcheck', 'source_commit': args.source_commit,
            'status': report['status'], 'arms': report['arms'], 'divergences': report['divergences'],
            'logit_probe_steps': len(report['logit_probes']),
            'max_abs_logit_diff': max((p['max_abs_logit_diff'] for p in report['logit_probes']),
                                      default=None),
            'kv_generate_sha256': report['kv_generate_sha256'],
            'kvcheck_sha256': mw.l02_worker.sha256_file(out / 'kvcheck.json'),
            'panel_sha256': preflight['panel_sha256'], 'checkpoint_sha256': start['sha256'],
            'check_rows': [{k: row[k] for k in ('panel', 'group', 'direction', 'start')} for row in rows],
            'check_steps': CHECK_STEPS, 'seconds': time.monotonic() - started,
            'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                       'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
            'promotion_eligible': False}


def worker_torch(args, out):
    """GPU: one arm on one row set with the full-prefix path. The cached decoder is not used:
    the kvcheck of these panels ended KV_CACHE_DIVERGENCE_DO_NOT_USE (not a tie)."""
    import torch
    import b01_driver
    panel, preflight = panels.load_panels(args.panel_version)
    state, start = mw.eval_worker.load_checkpoint(*START)
    model = mw.stage2_worker.build_model(args.grouped)
    rows = row_set(panel['rows'], args.rows)
    arms = args.arms or list(TORCH_ARMS)
    if not rows or len(rows) * len(arms) > MAX_FULL_PREFIX_ROWS:
        raise RuntimeError('one lease holds at most %d full-prefix rows, not %d' % (
            MAX_FULL_PREFIX_ROWS, len(rows) * len(arms)))

    def check():
        mw.stage2_worker.guard(args.batch)()

    summaries, seconds = {}, {}
    for arm in arms:
        adapter = mw.eval_worker.loaded_adapter(state) if arm == 'S1' else None
        started = time.monotonic()
        records = b01_driver.generate_panel(
            rows, adapter, model['hidden'], model['logits'], score_factory(), check=check,
            frozen_identity=model['frozen_identity'], eos=mw.b01_worker.EOS, device='cuda',
            target=out / arm, name=arm, cache=None)
        mw.write_new(out / arm / 'rows.json', [
            {key: row[key] for key in ('panel', 'group', 'direction', 'start', 'token_record_sha256')}
            for row in rows])
        summaries[arm] = dict(summarize(records, rows),
                              seconds=time.monotonic() - started, arm_meaning=ARM_MEANING[arm],
                              generated_ids_sha256={r['group']: r['generated_ids_sha256'] for r in records})
        seconds[arm] = time.monotonic() - started
    return {'batch': args.batch, 'phase': 'torch', 'source_commit': args.source_commit,
            'model_sha256': mw.l02_worker.MODEL_SHA256, 'panel_sha256': preflight['panel_sha256'],
            'decoder': 'full_prefix', 'row_set': args.rows,
            'kvcheck_version': args.kvcheck_version,
            'kv_generate_sha256': mw.l02_worker.sha256_file(mw.R5 / 'kv_generate.py'),
            'checkpoint_batch': start['batch'], 'checkpoint_step': start['step'],
            'checkpoint_sha256': start['sha256'], 'rows': len(rows), 'arms': summaries,
            'row_keys': [row['token_record_sha256'] for row in rows],
            'grouped_experts': args.grouped,
            'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                       'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
            'seconds': seconds, 'scope': SCOPE, 'promotion_eligible': False}


def worker_native(args, out, spec=None, meaning=None, rows=None):
    """GPU: the native arms through the pinned server. By default T0 and T1 on every row;
    `spec`, `meaning` and `rows` replace the model set and the rows for another stage."""
    import l02_eval
    import kv_generate
    from urllib.request import urlopen
    spec = NATIVE if spec is None else spec
    meaning = ARM_MEANING if meaning is None else meaning
    panel, preflight = panels.load_panels(args.panel_version)
    protocol = teacher_panel.load_protocol()
    rows = panel['rows'] if rows is None else rows
    if any(len(row['ids']) + row['generation_cap'] > teacher_panel.CONTEXT for row in rows):
        raise RuntimeError('a row exceeds the native context')

    def check():
        mw.stage2_worker.guard(args.batch)()

    summaries, identities = {}, {}
    for arm in [a for a in spec if a in (args.arms or list(spec))]:
        identities[arm] = verify_native(arm, spec)
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        (out / arm).mkdir(mode=0o700, exist_ok=False)
        log = out / arm / 'server.log'
        raw, started = [], time.monotonic()
        with log.open('xb') as handle:
            child = subprocess.Popen(native_command(arm, port, spec), env=native_environment(arm, spec),
                                     stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                teacher_panel.wait_for_health(child, port, log, args.startup_seconds)
                with urlopen('http://127.0.0.1:%d/props' % port, timeout=10) as response:
                    props = json.load(response)
                if props.get('model_path') != str(spec[arm]['model']):
                    raise RuntimeError('the native server loaded another model')
                mw.write_new(out / arm / 'props.json', props)
                records = []
                for index, row in enumerate(panel['rows']):
                    check()
                    if child.poll() is not None:
                        raise RuntimeError('native server exit')
                    request = protocol.body(row['ids'][:row['start']], row['generation_cap'])
                    captured = protocol.request_once(port, request, log, args.request_timeout,
                                                     out / arm / ('request-%03d' % index))
                    verified = captured['verified']
                    record = {
                        'index': index, 'arm': arm, 'panel': row['panel'], 'direction': row['direction'],
                        'group': row['group'], 'token_record_sha256': row['token_record_sha256'],
                        'prompt_tokens': row['start'], 'cap': row['generation_cap'],
                        'finish': verified['finish'], 'generated_tokens': len(verified['tokens']),
                        'generated_ids_sha256': kv_generate.digest_ids(verified['tokens']),
                        'text_sha256': captured_text_sha(verified['text']),
                        'native_request_sha256': captured['request_sha256'],
                        'response_sha256': captured['response_sha256'],
                        'prompt_ms': verified['timings']['prompt_ms'],
                        'predicted_ms': verified['timings']['predicted_ms']}
                    record.update(l02_eval.score_texts(verified['text'], row['reference']))
                    records.append(record)
                    raw.append({'index': index, 'group': row['group'], 'tokens': verified['tokens'],
                                'text': verified['text']})
                    print(json.dumps({'native_row': arm, 'index': index, 'finish': record['finish'],
                                      'tokens': record['generated_tokens']}), flush=True)
            finally:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=5)
        mw.write_new(out / arm / 'raw-v100-only.json', raw)
        mw.write_new(out / arm / 'records.json', records)
        summaries[arm] = dict(summarize(records, rows, native=True),
                              seconds=time.monotonic() - started, identity=identities[arm],
                              arm_meaning=meaning[arm],
                              server_command=native_command(arm, port, spec))
    return {'batch': args.batch, 'phase': 'native', 'source_commit': args.source_commit,
            'panel_sha256': preflight['panel_sha256'], 'rows': len(rows),
            'row_keys': [row['token_record_sha256'] for row in rows],
            'arms': summaries, 'protocol_sha256': teacher_panel.PROTOCOL_SHA256,
            'scope': SCOPE, 'promotion_eligible': False}


def captured_text_sha(text):
    import hashlib
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def worker(args):
    run = {'kvcheck': worker_kvcheck, 'torch': worker_torch, 'native': worker_native}[args.phase]
    return common.worker_shell(args, run, resolve_batch(args))


def forward(args):
    """The worker arguments after the source commit: phase and version first, so the worker
    resolves the batch the controller reserved."""
    extra = (['--grouped'] if args.grouped else []) + ((['--arms'] + list(args.arms)) if args.arms else [])
    return (['--phase', args.phase, '--version', str(args.version)]
            + [item for name in FORWARDED
               for item in ('--' + name.replace('_', '-'), str(getattr(args, name)))] + extra)


def build_parser():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('controller', 'worker'):
        p = sub.add_parser(name)
        p.add_argument('--source-commit', required=True)
        p.add_argument('--phase', choices=sorted(BATCHES), required=True)
        p.add_argument('--version', type=int, default=1)
        for field in FORWARDED:
            kind = str if field in ('decoder', 'rows') else int
            if field == 'rows':
                p.add_argument('--rows', choices=ROW_SETS, default=DEFAULTS[field])
            else:
                p.add_argument('--' + field.replace('_', '-'), type=kind, default=DEFAULTS[field])
        p.add_argument('--grouped', action='store_true')
        p.add_argument('--arms', nargs='*', choices=list(NATIVE_ARMS) + list(TORCH_ARMS), default=[])
        if name == 'controller':
            p.add_argument('--max-minutes', type=int)
            p.add_argument('--timeout-s', type=int)
    return parser


def main():
    args = build_parser().parse_args()
    args.batch = resolve_batch(args)
    if args.mode == 'controller':
        args.max_minutes = args.max_minutes or LEASES[args.phase][0]
        args.timeout_s = args.timeout_s or LEASES[args.phase][1]
        raise SystemExit(common.controller(args, Path(__file__), LABEL, args.phase, forward))
    try:
        raise SystemExit(worker(args))
    except SystemExit:
        raise
    except Exception:
        print(traceback.format_exc(), flush=True)
        raise SystemExit(4)


if __name__ == '__main__':
    main()
