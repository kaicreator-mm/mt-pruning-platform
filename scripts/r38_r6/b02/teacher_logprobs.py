"""R38-R6 B02: per-token probabilities of the original K128 teacher on the ALT110 training sources.

One no-replay batch. The controller (CPU, outside the shared V100 lease) starts the worker
inside the lease. The worker runs the pinned native llama.cpp server on the K128 Q4_K_M
GGUF with the frozen greedy protocol of the teacher panel (r38-r6-a02-teacher-v1) and asks
for the top-k log-probabilities of every generated token. The output is the cache of an
output-distillation term (scripts/r38_r6/b02/response_kd.py): for every unique ALT110
training source, the teacher's tokens and its distribution over its top-k tokens at every
position. No development row is requested: nothing of the evaluation panel is cached or
trained on. Raw text stays on V100 and the Drive research space.
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import math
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
for _p in (HERE.parent / 'a02', HERE.parents[1] / 'r38_r4' / 'l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import l02_worker
import teacher_panel

BATCH = 'r38-r6-b02-teacher-logprobs-v3'   # v1 and v2 failed; see the R6 README
HOLDER = 'mt-r38r6-b02-local'
PROJECT = 'mt-pruning-platform'
LABEL = 'MT_PRUNING_R38_R6_B02_TEACHER_LOGPROBS'
TOP_K = 8
MINUS_INF = float('-inf')
TEACHER_PANEL = ROOT / 'r38-r6-a02-teacher-v1'
# As the stage panel recorded them (r38-r6-b01-stage-panel-v1/preflight.json).
TEACHER_RAW_SHA256 = '8b7a3fbb3bbf3520f66ba0b0f79ab339efff7c2e165f39018c278df497ee620d'
TEACHER_RECEIPT_SHA256 = 'ed533f70daabc475096d0da4c85fd8703447c9a1294e63bcfab89390a5edd77e'
DIRECTIONS = ('my-zh', 'zh-my')


def teacher_tokens():
    """The teacher panel's tokens of the training rows, by token record; the panel file is
    checked against the hash the stage panel was built from."""
    raw_path = TEACHER_PANEL / 'teacher-panel-v100-only.json'
    if l02_worker.sha256_file(raw_path) != TEACHER_RAW_SHA256:
        raise RuntimeError('teacher panel drift')
    if l02_worker.sha256_file(TEACHER_PANEL / 'worker_receipt.json') != TEACHER_RECEIPT_SHA256:
        raise RuntimeError('teacher panel receipt drift')
    records = json.loads(raw_path.read_bytes())['records']
    rows = {r['token_record_sha256']: r for r in records if r['kind'] == 'train'}
    if len(rows) != 110:
        raise RuntimeError('the teacher panel does not hold 110 unique training rows')
    return rows


def distribution(response, tokens, top_k=TOP_K):
    """The teacher's candidates at every generated position: (ids, logprobs, mass, measured).

    The server lists a probability entry for a generated token only when the text is complete
    UTF-8 after it; a token that ends inside a multi-byte character is in `tokens` but not in
    `completion_probabilities` (a Chinese or Burmese character built from byte fragments leaves
    out every fragment but the last). The entries keep the generation order, so each belongs
    to the next generated token with the same id. At a position without an entry the teacher's
    token is all that is known: it stands alone with all the mass. Every position is padded to
    the same number of candidates with the teacher's token at log-probability None (no mass).
    Under the greedy protocol the first candidate of an entry is the generated token; the
    teacher's distribution is renormalized over the candidates (what response_kd.py validates).
    """
    entries = response.get('completion_probabilities')
    if (not isinstance(entries, list) or not entries or len(entries) > len(tokens) or not tokens
            or any(not isinstance(e, dict) for e in entries)):
        raise RuntimeError('the server returned probabilities that do not belong to the generated tokens')
    rows = []
    for entry in entries:
        top = entry.get('top_logprobs')
        if (not isinstance(top, list) or not 1 <= len(top) <= top_k
                or top[0].get('id') != entry.get('id') or len({c['id'] for c in top}) != len(top)):
            raise RuntimeError('token probabilities do not match the generated tokens')
        values = [c['logprob'] for c in top]
        if any(not isinstance(v, (int, float)) or (not math.isfinite(v) and v != MINUS_INF)
               or v > 1e-6 for v in values):
            raise RuntimeError('invalid log-probability')
        # A candidate the server lists with no probability carries no mass.
        values = [None if v == MINUS_INF else v for v in values]
        if all(v is None for v in values):
            raise RuntimeError('an entry without a candidate of positive probability')
        rows.append(([c['id'] for c in top], values, sum(math.exp(v) for v in values if v is not None)))
    width = max(len(candidates) for candidates, _, _ in rows)
    ids, logprobs, mass, measured, pending = [], [], [], [], 0
    for token in tokens:
        if pending < len(rows) and rows[pending][0][0] == token:
            candidates, values, weight = rows[pending]
            measured.append(1)
            pending += 1
        else:
            candidates, values, weight = [token], [0.0], 1.0
            measured.append(0)
        # The padding repeats the first candidate with no mass.
        ids.append(candidates + candidates[:1] * (width - len(candidates)))
        logprobs.append(values + [None] * (width - len(values)))
        mass.append(weight)
    if pending != len(rows):
        raise RuntimeError('the server returned probabilities for a token that was not generated')
    return ids, logprobs, mass, measured


def renormalized(logprobs, mass):
    """The candidates' probabilities renormalized to sum to one at every position; padding
    has none."""
    return [[(math.exp(v) / m if v is not None else 0.0) for v in row] for row, m in zip(logprobs, mass)]


def record_of(index, row, captured, protocol, known):
    """One captured training row: the teacher's tokens (EOS included), the candidates at every
    position and the flags of the positions that have a distribution."""
    verified = captured['verified']
    tokens = list(verified['tokens']) + ([protocol.EOS] if verified['finish'] == 'eos' else [])
    ids, logprobs, mass, measured = distribution(captured['response'], tokens)
    return {
        'index': index, 'direction': row['direction'], 'group': row['group'],
        'token_record_sha256': row['token_record_sha256'],
        'prompt_tokens': len(row['prompt_ids']), 'cap': row['cap'],
        'finish': verified['finish'], 'generated_tokens': len(tokens), 'tokens': tokens,
        'ids': ids, 'logprobs': logprobs, 'top_k_mass': mass, 'measured': measured,
        'positions_with_a_distribution': sum(measured),
        'text_sha256': hashlib.sha256(verified['text'].encode('utf-8')).hexdigest(),
        'request_sha256': captured['request_sha256'],
        'response_sha256': captured['response_sha256'],
        'prompt_ms': verified['timings']['prompt_ms'],
        'predicted_ms': verified['timings']['predicted_ms'],
        # The teacher panel lists the tokens without EOS; here EOS is the last target.
        'same_tokens_as_teacher_panel': list(verified['tokens']) == known[row['token_record_sha256']]['tokens']}


def cache_and_summary(records):
    """The cache of the complete rows ({tokens, ids, probs, measured} as lists) and the
    summary of the capture. Every number in both is finite and JSON-compliant."""
    complete = [r for r in records if r['finish'] == 'eos']
    cache = {r['token_record_sha256']: {
        'tokens': list(r['tokens']), 'ids': [list(v) for v in r['ids']],
        'probs': renormalized(r['logprobs'], r['top_k_mass']), 'measured': list(r['measured'])}
        for r in complete}
    # The mass of the listed candidates, at the positions that have a distribution.
    masses = [m for r in complete for m, flag in zip(r['top_k_mass'], r['measured']) if flag]
    summary = {
        'eos': len(complete), 'capped': len(records) - len(complete),
        'generated_tokens': sum(r['generated_tokens'] for r in records),
        'same_tokens_as_teacher_panel': sum(r['same_tokens_as_teacher_panel'] for r in records),
        'cached_rows': len(cache),
        'positions': sum(r['generated_tokens'] for r in complete),
        'positions_with_a_distribution': sum(r['positions_with_a_distribution'] for r in complete),
        'rows_with_every_position_measured': sum(r['positions_with_a_distribution'] == r['generated_tokens']
                                                 for r in complete),
        'mean_top_k_mass': sum(masses) / len(masses) if masses else None,
        'min_top_k_mass': min(masses) if masses else None}
    return cache, summary


def as_tensors(cache):
    import torch
    return {key: {'tokens': torch.tensor(v['tokens'], dtype=torch.long),
                  'ids': torch.tensor(v['ids'], dtype=torch.long),
                  'probs': torch.tensor(v['probs'], dtype=torch.float32),
                  'measured': torch.tensor(v['measured'], dtype=torch.long)} for key, v in cache.items()}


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


def worker(args):
    import torch
    os.umask(0o077)
    out = ROOT / BATCH
    out.mkdir(mode=0o700, exist_ok=False)
    check = guard()
    check()
    if l02_worker.sha256_file(teacher_panel.BINARY) != teacher_panel.BINARY_SHA256:
        raise RuntimeError('native server binary drift')
    panel_raw = teacher_panel.PANEL.read_bytes()
    if hashlib.sha256(panel_raw).hexdigest() != teacher_panel.PANEL_SHA256:
        raise RuntimeError('panel drift')
    protocol = teacher_panel.load_protocol()
    model_sha256 = l02_worker.sha256_file(teacher_panel.MODEL)
    if model_sha256 != teacher_panel.MODEL_SHA256:
        raise RuntimeError('teacher model drift')
    _, training = teacher_panel.build_rows(json.loads(panel_raw))
    known = teacher_tokens()
    if {r['token_record_sha256'] for r in training} != set(known):
        raise RuntimeError('the training rows are not those of the teacher panel')
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    environment = dict(HOME='/home/cc', PATH=str(teacher_panel.BINARY.parent) + ':/usr/bin:/bin',
                       LANG='C.UTF-8', CUDA_VISIBLE_DEVICES='0', LD_LIBRARY_PATH=str(teacher_panel.LIBS),
                       NO_PROXY='127.0.0.1,localhost')
    records, started = [], time.monotonic()
    log = out / 'server.log'
    with log.open('xb') as handle:
        child = subprocess.Popen(teacher_panel.server_command(port), env=environment, stdout=handle,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            teacher_panel.wait_for_health(child, port, log, args.startup_seconds)
            with urlopen('http://127.0.0.1:%d/props' % port, timeout=10) as response:
                props = json.load(response)
            if props.get('model_path') != str(teacher_panel.MODEL):
                raise RuntimeError('native server loaded another model')
            teacher_panel.write_new(out / 'props.json', props)
            check()
            for index, row in enumerate(training):
                check()
                if child.poll() is not None:
                    raise RuntimeError('native server exit')
                # The frozen greedy request, plus the teacher's top-k probabilities of each token.
                request = dict(protocol.body(row['prompt_ids'], row['cap']), logprobs=TOP_K)
                captured = protocol.request_once(port, request, log, args.request_timeout,
                                                 out / ('request-%03d' % index))
                record = record_of(index, row, captured, protocol, known)
                records.append(record)
                print(json.dumps({'teacher_row': index, 'direction': row['direction'],
                                  'finish': record['finish'], 'tokens': record['generated_tokens'],
                                  'measured': record['positions_with_a_distribution'],
                                  'same_as_panel': record['same_tokens_as_teacher_panel']}), flush=True)
        finally:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
    cache, summary = cache_and_summary(records)
    with (out / 'teacher-logprobs.pt').open('xb') as handle:
        torch.save(as_tensors(cache), handle)
    receipt = {
        'batch': BATCH, 'phase': 'teacher_logprobs', 'source_commit': args.source_commit,
        'teacher': {'name': 'K128 Q4_K_M native llama.cpp, greedy (temp 0, top-k 1), top-k log-probabilities',
                    'model_path': str(teacher_panel.MODEL), 'model_sha256': model_sha256,
                    'binary_sha256': teacher_panel.BINARY_SHA256, 'protocol_sha256': teacher_panel.PROTOCOL_SHA256,
                    'top_k': TOP_K, 'server_command': teacher_panel.server_command(port)},
        'panel_sha256': teacher_panel.PANEL_SHA256,
        'teacher_panel': {'batch': TEACHER_PANEL.name, 'raw_sha256': TEACHER_RAW_SHA256,
                          'receipt_sha256': TEACHER_RECEIPT_SHA256},
        'rows': len(records),
        'summary': summary,
        'seconds': time.monotonic() - started,
        'cache_sha256': l02_worker.sha256_file(out / 'teacher-logprobs.pt'),
        'development_rows_requested': 0, 'promotion_eligible': False}
    redacted = [{k: v for k, v in r.items() if k not in ('ids', 'logprobs', 'tokens')} for r in records]
    teacher_panel.write_new(out / 'teacher-logprobs-v100-only.json', {'records': records})
    teacher_panel.write_new(out / 'teacher-logprobs.json', {'records': redacted, 'receipt': receipt})
    teacher_panel.write_new(out / 'worker_receipt.json', receipt)
    return receipt


def fresh_release(before):
    """The lease history of this batch: one acquire and one successful release."""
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
    receipt = {'label': LABEL, 'batch': BATCH, 'phase': 'teacher_logprobs',
               'status': 'CONTROLLER_RESERVED', 'source_commit': args.source_commit}
    with claim.open('x', encoding='utf-8') as handle:
        handle.write(BATCH + '\n')
    teacher_panel.write_new(receipt_path, receipt)
    command = [str(l02_worker.LEASE), 'run', '--holder', HOLDER, '--project', PROJECT,
               '--batch', BATCH, '--kind', 'gpu', '--max-minutes', str(args.max_minutes),
               '--unit', BATCH, '--hold-akg-lock', '--', '/usr/bin/timeout', '--signal=TERM',
               '--kill-after=10s', '%ds' % args.timeout_s, str(l02_worker.WORKER_PY_GPU), '-B',
               str(Path(__file__).resolve()), 'worker', '--source-commit', args.source_commit,
               '--request-timeout', str(args.request_timeout),
               '--startup-seconds', str(args.startup_seconds)]
    rc = None
    try:
        rc = subprocess.run(command).returncode
        release = fresh_release(before)
        worker_path = out / 'worker_receipt.json'
        complete = rc == 0 and release is not None and worker_path.is_file()
        receipt.update(return_code=rc, release=release,
                       worker_receipt_sha256=l02_worker.sha256_file(worker_path) if worker_path.is_file() else None,
                       status='CHAIN_TERMINAL' if complete else 'CHAIN_FAILED_NO_REPLAY')
    except Exception as exc:
        receipt.update(return_code=rc if rc is not None else 4, error=type(exc).__name__,
                       reason=str(exc), status='CHAIN_FAILED_NO_REPLAY')
    l02_worker.write_receipt(receipt_path, receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return 0 if receipt['status'] == 'CHAIN_TERMINAL' else (receipt['return_code'] or 4)


def preflight():
    """CPU-only check before any lease: pinned inputs, the rows the worker will request and the
    teacher panel the tokens are compared with."""
    os.umask(0o077)
    report = {'label': 'MT_PRUNING_R38_R6_B02_TEACHER_LOGPROBS_PREFLIGHT', 'batch': BATCH}
    for name, path, expected in (('panel', teacher_panel.PANEL, teacher_panel.PANEL_SHA256),
                                 ('binary', teacher_panel.BINARY, teacher_panel.BINARY_SHA256),
                                 ('protocol', teacher_panel.PROTOCOL, teacher_panel.PROTOCOL_SHA256)):
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit('%s drift: %s' % (name, actual))
        report[name + '_sha256'] = actual
    teacher_panel.load_protocol()
    if not (teacher_panel.MODEL.is_file() and teacher_panel.MODEL.stat().st_size > 1 << 30):
        raise SystemExit('teacher model missing')
    development, training = teacher_panel.build_rows(json.loads(teacher_panel.PANEL.read_bytes()))
    known = teacher_tokens()
    if {r['token_record_sha256'] for r in training} != set(known):
        raise SystemExit('the training rows are not those of the teacher panel')
    report.update(
        status='B02_TEACHER_LOGPROBS_PREFLIGHT_PASS', top_k=TOP_K,
        model_path=str(teacher_panel.MODEL), model_bytes=teacher_panel.MODEL.stat().st_size,
        rows=len(training), development_rows_not_requested=len(development),
        directions={d: sum(r['direction'] == d for r in training) for d in DIRECTIONS},
        max_prompt_plus_cap=max(len(r['prompt_ids']) + r['cap'] for r in training),
        context=teacher_panel.CONTEXT, max_predict=teacher_panel.MAX_PREDICT,
        teacher_panel_rows_with_eos=sum(r['finish'] == 'eos' for r in known.values()))
    print(json.dumps(report, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('preflight')
    for name in ('controller', 'worker'):
        p = sub.add_parser(name)
        p.add_argument('--source-commit', required=True)
        p.add_argument('--max-minutes', type=int, default=60)
        p.add_argument('--timeout-s', type=int, default=3300)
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
