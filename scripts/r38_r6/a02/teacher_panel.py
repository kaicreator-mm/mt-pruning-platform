"""R38-R6 A02: original K128 teacher outputs for the development panel and the ALT110 rows.

One no-replay batch. The controller (CPU, outside the shared V100 lease) starts the worker
inside the lease. The worker runs the pinned native llama.cpp server on the K128 Q4_K_M
GGUF with the frozen R21 greedy protocol (token-id prompts, raw server-log evidence),
captures every request and response, and scores the development rows with the student's
chrF++ implementation. Teacher outputs on development rows are diagnostic only and are
never trained on; raw text stays on V100 and the Drive research space.
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path
from urllib.request import urlopen

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / 'r38_r4' / 'l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import l02_worker

PANEL = ROOT / 'r38-r5-b01-panel-v1' / 'panel.json'
PANEL_SHA256 = '70336858f092ee186cbc1be18cfb11baaa55ebdb4030d2f37df3b417aa3c1088'
MODEL = ROOT / 'r30-fast-teacher-v1' / 'k128-q4_k_m.gguf'
MODEL_SHA256 = '5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619'
BINARY = ROOT / 'r20-r1' / 'build' / 'bin' / 'llama-server'
BINARY_SHA256 = 'cf2b8861dc6e1de1205bbd32770885d6212bdecf977cb186e78e4c703a86972f'
PROTOCOL = Path('/opt/mt-pruning/r27-direct-dev156-v1/r21-native-greedy-completion.py')
PROTOCOL_SHA256 = 'f1e766db6df1335185ea37f531f4d0fc1f22fca8069d0faa60d32a3a6be383b4'
LIBS = ROOT / 'r20-r1' / 'conda' / 'lib'
HOLDER = 'mt-r38r6-a02-local'
PROJECT = 'mt-pruning-platform'
BATCH = 'r38-r6-a02-teacher-v1'
DIRECTIONS = ('my-zh', 'zh-my')
MAX_PREDICT = 640
CONTEXT = 2048


def development_cap(reference_tokens):
    """The cap rule of the student's generation panel."""
    return min(192, max(64, reference_tokens + 48))


def build_rows(panel):
    """Development rows first (the 32 evaluation rows, prompts only), then the unique
    ALT110 training rows (distillation material). References of training rows are not
    read here; their teacher outputs are unscored text."""
    development, training, seen = [], [], set()
    for row in panel['rows']['probe']:
        development.append({
            'kind': 'dev', 'direction': row['direction'], 'group': row['group'],
            'token_record_sha256': row['token_record_sha256'],
            'prompt_ids': list(row['ids'][:row['start']]), 'reference': row['reference'],
            'reference_tokens': row['reference_tokens'],
            'cap': development_cap(row['reference_tokens'])})
    for row in panel['rows']['train']:
        if row['token_record_sha256'] in seen:
            continue
        seen.add(row['token_record_sha256'])
        prompt = list(row['ids'][:row['start']])
        training.append({
            'kind': 'train', 'direction': row['direction'], 'group': row['group'],
            'token_record_sha256': row['token_record_sha256'], 'prompt_ids': prompt,
            'reference': None, 'reference_tokens': None,
            'cap': min(MAX_PREDICT, len(row['ids']) - row['start'] + 64)})
    for row in development + training:
        if not row['prompt_ids'] or len(row['prompt_ids']) + row['cap'] > CONTEXT:
            raise ValueError('teacher row exceeds the native context')
    return development, training


def load_protocol():
    raw = PROTOCOL.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROTOCOL_SHA256:
        raise RuntimeError('native completion protocol drift')
    spec = importlib.util.spec_from_file_location('r21_native_greedy_completion', PROTOCOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def server_command(port):
    """The frozen native server profile of the earlier K128 teacher runs."""
    return [str(BINARY), '--model', str(MODEL), '--n-gpu-layers', '99', '--n-cpu-moe', '40',
            '--ctx-size', str(CONTEXT), '--batch-size', '512', '--threads', '16', '--parallel', '1',
            '--cache-type-k', 'f16', '--cache-type-v', 'f16', '--no-warmup', '--host', '127.0.0.1',
            '--port', str(port), '--log-verbosity', '2147483647', '--temp', '0', '--top-k', '1',
            '--top-p', '1', '--seed', '0', '--n-predict', str(MAX_PREDICT)]


def summarize(records):
    summary = {}
    for kind in ('dev', 'train'):
        for direction in DIRECTIONS:
            rows = [r for r in records if r['kind'] == kind and r['direction'] == direction]
            if not rows:
                continue
            item = {'rows': len(rows), 'eos': sum(r['finish'] == 'eos' for r in rows),
                    'capped': sum(r['finish'] == 'length' for r in rows),
                    'generated_tokens': sum(r['generated_tokens'] for r in rows)}
            if kind == 'dev':
                item.update(chrfpp_mean=sum(r['chrfpp'] for r in rows) / len(rows),
                            digit_errors=sum(r['digit_multiset_diff'] for r in rows))
            summary[kind + ':' + direction] = item
    return summary


def redact(records):
    return [{k: v for k, v in record.items() if k not in ('text', 'tokens')} for record in records]


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())


def guard():
    def check():
        state = l02_worker.LEASE_DIR / 'lease.json'
        if not state.is_file():
            raise RuntimeError('shared lease state missing')
        lease = l02_worker.parse_legacy_json(state.read_text())
        if lease.get('batch') != BATCH or lease.get('holder') != HOLDER:
            raise RuntimeError('shared lease held by another batch')
        deadline = datetime.datetime.fromisoformat(lease['deadline_utc'].replace('Z', '+00:00')).timestamp()
        if time.time() > deadline:
            raise RuntimeError('shared lease expired')
    return check


def wait_for_health(child, port, log, deadline_seconds):
    deadline = time.monotonic() + deadline_seconds
    while True:
        if child.poll() is not None:
            raise RuntimeError('native server exit: ' + log.read_text(errors='replace')[-1500:])
        try:
            with urlopen('http://127.0.0.1:%d/health' % port, timeout=2) as response:
                if response.status == 200:
                    return
        except Exception:
            pass
        if time.monotonic() > deadline:
            raise RuntimeError('native server startup timeout')
        time.sleep(0.25)


def worker(args):
    import l02_eval
    os.umask(0o077)
    out = ROOT / BATCH
    out.mkdir(mode=0o700, exist_ok=False)
    check = guard()
    check()
    if l02_worker.sha256_file(BINARY) != BINARY_SHA256:
        raise RuntimeError('native server binary drift')
    panel_raw = PANEL.read_bytes()
    if hashlib.sha256(panel_raw).hexdigest() != PANEL_SHA256:
        raise RuntimeError('panel drift')
    panel = json.loads(panel_raw)
    development, training = build_rows(panel)
    protocol = load_protocol()
    model_sha256 = l02_worker.sha256_file(MODEL)
    if model_sha256 != MODEL_SHA256:
        raise RuntimeError('teacher model drift')
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    environment = dict(HOME='/home/cc', PATH=str(BINARY.parent) + ':/usr/bin:/bin', LANG='C.UTF-8',
                       CUDA_VISIBLE_DEVICES='0', LD_LIBRARY_PATH=str(LIBS),
                       NO_PROXY='127.0.0.1,localhost')
    rows = development + training
    records, started = [], time.monotonic()
    log = out / 'server.log'
    with log.open('xb') as handle:
        child = subprocess.Popen(server_command(port), env=environment, stdout=handle,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_for_health(child, port, log, args.startup_seconds)
            with urlopen('http://127.0.0.1:%d/props' % port, timeout=10) as response:
                props = json.load(response)
            if props.get('model_path') != str(MODEL):
                raise RuntimeError('native server loaded another model')
            write_new(out / 'props.json', props)
            check()
            for index, row in enumerate(rows):
                check()
                if child.poll() is not None:
                    raise RuntimeError('native server exit')
                request = protocol.body(row['prompt_ids'], row['cap'])
                captured = protocol.request_once(port, request, log, args.request_timeout,
                                                 out / ('request-%03d' % index))
                verified = captured['verified']
                record = {
                    'index': index, 'kind': row['kind'], 'direction': row['direction'],
                    'group': row['group'], 'token_record_sha256': row['token_record_sha256'],
                    'prompt_tokens': len(row['prompt_ids']), 'cap': row['cap'],
                    'finish': verified['finish'], 'generated_tokens': len(verified['tokens']),
                    'tokens': verified['tokens'], 'text': verified['text'],
                    'text_sha256': hashlib.sha256(verified['text'].encode('utf-8')).hexdigest(),
                    'request_sha256': captured['request_sha256'],
                    'response_sha256': captured['response_sha256'],
                    'prompt_ms': verified['timings']['prompt_ms'],
                    'predicted_ms': verified['timings']['predicted_ms'],
                    'wall_seconds': captured['wall_seconds']}
                if row['kind'] == 'dev':
                    record.update(l02_eval.score_texts(verified['text'], row['reference']))
                records.append(record)
                print(json.dumps({'teacher_row': index, 'kind': row['kind'],
                                  'direction': row['direction'], 'finish': record['finish'],
                                  'tokens': record['generated_tokens'],
                                  'chrfpp': record.get('chrfpp')}), flush=True)
        finally:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
    dev = [r for r in records if r['kind'] == 'dev']
    receipt = {
        'batch': BATCH, 'phase': 'teacher', 'source_commit': args.source_commit,
        'teacher': {'name': 'K128 Q4_K_M native llama.cpp, greedy (temp 0, top-k 1)',
                    'model_path': str(MODEL), 'model_sha256': model_sha256,
                    'binary_sha256': BINARY_SHA256, 'protocol_sha256': PROTOCOL_SHA256,
                    'server_command': server_command(port)},
        'panel_sha256': PANEL_SHA256,
        'rows': {'dev': len(development), 'train': len(training)},
        'summary': summarize(records),
        'dev_caps_follow_the_student_rule': all(
            development_cap(r['reference_tokens']) == r['cap'] for r in development),
        'seconds': time.monotonic() - started,
        'dev_rows_scored': sum('chrfpp' in r for r in dev),
        'promotion_eligible': False,
        'dev_teacher_outputs_are_diagnostic_only': True,
    }
    write_new(out / 'teacher-panel-v100-only.json', {'records': records})
    write_new(out / 'teacher-panel.json', {'records': redact(records), 'receipt': receipt})
    write_new(out / 'worker_receipt.json', receipt)
    return receipt


def fresh_release(before):
    identity, prefix = before
    current_identity, raw = l02_worker.lease_history()
    if (identity is not None and identity != current_identity) or not raw.startswith(prefix):
        return None
    records = l02_worker.batch_records(raw[len(prefix):], BATCH)
    if len(records) != 2:
        return None
    acquire, release = records
    for record in records:
        if (record.get('holder'), record.get('project'), record.get('kind')) != (HOLDER, PROJECT, 'gpu'):
            return None
    if (acquire.get('event') != 'acquire' or release.get('event') != 'release'
            or not acquire.get('unit') or acquire.get('unit') != release.get('unit')
            or release.get('rc') != 0 or release.get('result') != 'success'
            or release.get('tree_terminated') is not True):
        return None
    return release


def controller(args):
    os.umask(0o077)
    out = ROOT / BATCH
    receipt_path = out.with_name(out.name + '.chain_receipt.json')
    claim = out.with_name(out.name + '.controller_claim')
    if any(p.exists() or p.is_symlink() for p in (out, receipt_path, claim)):
        raise SystemExit('run or receipt identity exists; no replay')
    status = l02_worker.lease_status()
    if status['gpu_used_mib'] != 0 or not status['locks_all_free']:
        raise SystemExit('GPU or shared locks busy; defer without acquiring')
    before = l02_worker.lease_history()
    if l02_worker.batch_records(before[1], BATCH):
        raise SystemExit('batch identity exists; no replay')
    receipt = {'label': 'MT_PRUNING_R38_R6_A02_TEACHER_PANEL', 'batch': BATCH, 'phase': 'teacher',
               'status': 'CONTROLLER_RESERVED', 'source_commit': args.source_commit}
    with claim.open('x', encoding='utf-8') as handle:
        handle.write(BATCH + '\n')
    write_new(receipt_path, receipt)
    command = [str(l02_worker.LEASE), 'run', '--holder', HOLDER, '--project', PROJECT,
               '--batch', BATCH, '--kind', 'gpu', '--max-minutes', str(args.max_minutes),
               '--unit', BATCH, '--hold-akg-lock', '--', '/usr/bin/timeout', '--signal=TERM',
               '--kill-after=10s', '%ds' % args.timeout_s, str(l02_worker.WORKER_PY_GPU), '-B',
               str(Path(__file__).resolve()), 'worker', '--source-commit', args.source_commit,
               '--request-timeout', str(args.request_timeout),
               '--startup-seconds', str(args.startup_seconds)]
    try:
        rc = subprocess.run(command).returncode
        release = fresh_release(before)
        worker_path = out / 'worker_receipt.json'
        complete = rc == 0 and release is not None and worker_path.is_file()
        receipt.update(return_code=rc, release=release,
                       worker_receipt_sha256=l02_worker.sha256_file(worker_path) if worker_path.is_file() else None,
                       status='CHAIN_TERMINAL' if complete else 'CHAIN_FAILED_NO_REPLAY')
    except Exception as exc:
        complete = False
        receipt.update(return_code=rc if 'rc' in locals() else 4, error=type(exc).__name__,
                       reason=str(exc), status='CHAIN_FAILED_NO_REPLAY')
    l02_worker.write_receipt(receipt_path, receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return 0 if complete else (receipt['return_code'] or 4)


def preflight():
    """CPU-only check before any lease: pinned inputs and the rows the worker will request."""
    os.umask(0o077)
    report = {'label': 'MT_PRUNING_R38_R6_A02_PREFLIGHT', 'batch': BATCH}
    for name, path, expected in (('panel', PANEL, PANEL_SHA256), ('binary', BINARY, BINARY_SHA256),
                                 ('protocol', PROTOCOL, PROTOCOL_SHA256)):
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit('%s drift: %s' % (name, actual))
        report[name + '_sha256'] = actual
    load_protocol()
    if not (MODEL.is_file() and MODEL.stat().st_size > 1 << 30):
        raise SystemExit('teacher model missing')
    development, training = build_rows(json.loads(PANEL.read_bytes()))
    rows = development + training
    report.update(
        status='A02_PREFLIGHT_PASS', model_path=str(MODEL), model_bytes=MODEL.stat().st_size,
        model_sha256_expected=MODEL_SHA256,  # the worker hashes the 18 GB file inside the lease
        rows={'dev': len(development), 'train': len(training)},
        directions={kind + ':' + direction: sum(r['kind'] == kind and r['direction'] == direction
                                                for r in rows)
                    for kind in ('dev', 'train') for direction in DIRECTIONS},
        max_prompt_tokens=max(len(r['prompt_ids']) for r in rows),
        max_prompt_plus_cap=max(len(r['prompt_ids']) + r['cap'] for r in rows),
        context=CONTEXT, max_predict=MAX_PREDICT,
        dev_caps={str(cap): sum(r['kind'] == 'dev' and r['cap'] == cap for r in rows)
                  for cap in sorted({r['cap'] for r in development})})
    print(json.dumps(report, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('preflight')
    for name in ('controller', 'worker'):
        p = sub.add_parser(name)
        p.add_argument('--source-commit', required=True)
        p.add_argument('--max-minutes', type=int, default=120)
        p.add_argument('--timeout-s', type=int, default=6600)
        p.add_argument('--request-timeout', type=int, default=600)
        p.add_argument('--startup-seconds', type=int, default=600)
    args = parser.parse_args()
    if args.mode == 'preflight':
        preflight()
        return
    if args.mode == 'controller':
        raise SystemExit(controller(args))
    try:
        raise SystemExit(0 if worker(args) else 4)
    except SystemExit:
        raise
    except Exception:
        tb = traceback.format_exc()
        try:
            (ROOT / BATCH / 'worker_error.log').write_text(tb, encoding='utf-8')
        except OSError:
            pass
        print(tb, flush=True)
        raise SystemExit(4)


if __name__ == '__main__':
    main()
