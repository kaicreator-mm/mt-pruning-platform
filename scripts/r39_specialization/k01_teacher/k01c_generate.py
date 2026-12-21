"""K01C: the original 30B-A3B teacher (the K128 of R38) translates the sources of the teacher pack. The plan is CPU
and torch-free; the run is GPU, under the #27 lease.

  python -I -B scripts/r39_specialization/k01_teacher/k01c_generate.py plan   --pack DIR --out DIR
  python -I -B scripts/r39_specialization/k01_teacher/k01c_generate.py run    --dir DIR [--pilot-only] [--limit N] [--minutes M]
  python -I -B scripts/r39_specialization/k01_teacher/k01c_generate.py status --dir DIR

The model, the server binary and the completion protocol are the ones scripts/r38_r6/a02/teacher_panel.py pins
and k01c_identity.py verified; inside the lease they are hashed again. The prompt is the one the student
pipeline builds (mtpruning.corpus.build_prompt: the default translation prompt of the model card) as one user
message; the server renders it with the chat template of the GGUF and tokenizes it, and once a batch the
token-id prompt is checked against the server's own chat route (as many prompt tokens, the same generated text).
Decoding is greedy through the frozen protocol of R21 (R38): a token-id prompt, the raw server log read back.
The cap reads the source alone, never a reference (CAP_RULES: v2 by default; v1 is the rule the pilot was first run
under and cut half of its zh-my rows).
A teacher sees the source of a row and nothing else.

The directory is the generation the review reads (k01_review.py sheet and bind): plan.json, one candidate file
per row named by the sha256 of the row id, written once. Resumable across leases: a row with its file is not
generated again; a row that failed is not tried again unless asked; a batch writes its own receipt (rows,
seconds, the peak of the GPU memory, the identity, the route check) and the raw evidence of every request; the batch receipts sit in batches/, apart from the candidate files.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
REPO = NODES.parents[1]
for _p in (NODES, NODES / 'p01_baseline', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import p01_budget  # noqa: E402
import admission  # noqa: E402
import k01_pack  # noqa: E402
import k01c_identity  # noqa: E402

NODE = 'K01C'
TEACHER = 'k128-q4_k_m'
CODE = ['k01_teacher/k01c_generate.py', 'k01_teacher/k01c_identity.py']
LEASE = Path('/home/cc/.cache/v100-shared-lease/lease.json')
BATCH_PREFIX = 'r39-r1-k01c'
MAX_PREDICT, CONTEXT = 640, 2048                  # the limits the protocol and the server profile hold
MINIMUM_CAP = 64
PROMPT_RULE = ('the default translation prompt of the model card (mtpruning.corpus.build_prompt), one user message, '
               'rendered with the chat template of the GGUF by the server and tokenized by the server')
# The cap of an output in tokens, from the source alone. v1 cut 32 of the 65 zh-my rows of the pilot: a Burmese
# sentence takes about nine tokens for one of its Chinese source (median 9.1, largest 13.9 over the rows of v1 that
# ended). Greedy decoding makes a larger cap harmless for a row that ends before it.
CAP_RULES = {
    'v1': ('min(640, max(160, 4 x source tokens + 32)) inside the context of 2048; the source alone is read',
           lambda n: max(160, 4 * n + 32)),
    'v2': ('min(640, max(256, 16 x source tokens + 64)) inside the context of 2048; the source alone is read',
           lambda n: max(256, 16 * n + 64)),
}
CAP_RULE = CAP_RULES['v2'][0]
SCOPE = 'R39_DENSE_R1_K01C_TEACHER_CANDIDATES_NOT_A_TRAINING_ADMISSION'


def cap_for(source_tokens, prompt_tokens, rule='v2'):
    return min(MAX_PREDICT, CAP_RULES[rule][1](source_tokens), CONTEXT - prompt_tokens)


def content(direction, source):
    from mtpruning.corpus import build_prompt
    return build_prompt(*direction.split('-'), source)[0]


def pack_rows(pack):
    """The records of a pack directory in its order (the pilot files, then the pool shards), each file checked
    against the manifest; a row that is on two files is read once."""
    pack = Path(pack)
    manifest = common.read_json(pack / 'manifest.json')
    records, seen = [], set()
    for entry in manifest['files']:
        if not entry['path'].endswith('.jsonl'):
            continue
        data = (pack / entry['path']).read_bytes()
        if common.sha(data) != entry['sha256']:
            raise RuntimeError('the pack file %s is not the one its manifest hashed' % entry['path'])
        for line in data.decode('utf-8').splitlines():
            value = json.loads(line)
            if value['source_sha256'] != common.sha(value['source']):
                raise RuntimeError('a record whose source is not the one it hashed: %s' % value['source_id'])
            if value['source_id'] not in seen:
                seen.add(value['source_id'])
                records.append(value)
    return records, common.sha256_file(pack / 'manifest.json')


def plan(pack, out, data_root, cap_rule='v2'):
    """The plan of one generation: the rows of the pack as units, the pins of the teacher, the rules."""
    pack = Path(pack)
    records, manifest_sha256 = pack_rows(pack)
    rows, pin = admission.admitted(data_root, 'teacher_source')
    _, digest = admission.snapshot(data_root)
    by_id = {row['id']: row for row in rows}
    if any(record['source_id'] not in by_id or by_id[record['source_id']]['source'] != record['source'] for record in records):
        raise RuntimeError('the pack names a row the admission does not hold, or with another source')
    pins = k01c_identity.pins(k01c_identity.PANEL.read_text(encoding='utf-8'))
    snapshot = common.read_json(common.RESULTS / 'D03' / 'receipt.json')['snapshot']
    if snapshot['rows.jsonl']['sha256'] != digest:
        raise RuntimeError('the snapshot the pack was built on is not the one D03 pinned')
    value = {
        'node': NODE, 'role': 'fit', 'purpose': 'teacher_source', 'original_model': TEACHER,
        'teacher': {'name': 'the original K128, Q4_K_M, the native server of R38, greedy', 'model_path': str(pins['model']),
                    'model_sha256': pins['model_sha256'], 'binary_sha256': pins['binary_sha256'],
                    'protocol_path': str(pins['protocol']), 'protocol_sha256': pins['protocol_sha256'],
                    'server_command': pins['server_command']},
        'pack': {'name': k01_pack.PACK, 'dir': str(pack.resolve()), 'manifest_sha256': manifest_sha256, 'rows': len(records)},
        'inputs': snapshot, 'review_sha256': pin, 'training_admitted': False,
        'units': [admission.identity([by_id[record['source_id']]], 'teacher_source') for record in records],
        'pilot': [record['source_id'] for record in records if record['pilot']],
        'prompt': PROMPT_RULE, 'cap_rule': cap_rule, 'cap': CAP_RULES[cap_rule][0], 'greedy': True, 'seed': 0,
        'source_commit': common.git('rev-parse', 'HEAD'), 'code': common.code_sha256(CODE), 'scope': SCOPE,
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    return value, common.write_new(out / 'plan.json', value)


# ---- the run, inside the lease -------------------------------------------------------------------------------

def lease_ok():
    """(ok, why): the shared lease is held by a batch of this node and has not run out."""
    try:
        state = common.read_json(LEASE)
    except (OSError, ValueError):
        return False, 'the lease state cannot be read'
    if not str(state.get('batch', '')).startswith(BATCH_PREFIX):
        return False, 'the lease is held by %r' % state.get('batch')
    for key in ('deadline_utc', 'deadline', 'expires_utc'):
        if state.get(key):
            try:
                deadline = time.mktime(time.strptime(str(state[key])[:19], '%Y-%m-%dT%H:%M:%S')) - time.timezone
            except ValueError:
                continue
            if time.time() > deadline - 90:
                return False, 'the lease runs out at %s' % state[key]
            break
    return True, 'held by %s' % state['batch']


def load_protocol(pins):
    if common.sha256_file(pins['protocol']) != pins['protocol_sha256']:
        raise RuntimeError('native completion protocol drift')
    spec = importlib.util.spec_from_file_location('r21_native_greedy_completion', pins['protocol'])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def post(port, path, body, timeout=120):
    request = Request('http://127.0.0.1:%d%s' % (port, path), data=json.dumps(body).encode(), method='POST',
                      headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


class Server:
    """The pinned native server of R38 on a free port, its log in the run directory."""

    def __init__(self, pins, log):
        self.pins, self.log, self.child, self.props = pins, Path(log), None, None
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            self.port = probe.getsockname()[1]
        self.command = list(pins['server_command'])
        self.command[self.command.index('--port') + 1] = str(self.port)
        self.environment = dict(HOME='/home/cc', PATH=str(pins['binary'].parent) + ':/usr/bin:/bin', LANG='C.UTF-8',
                                CUDA_VISIBLE_DEVICES='0', LD_LIBRARY_PATH=str(pins['libs']), NO_PROXY='127.0.0.1,localhost')

    def start(self, seconds=600):
        started = time.monotonic()
        with self.log.open('xb') as handle:
            self.child = subprocess.Popen(self.command, env=self.environment, stdout=handle, stderr=subprocess.STDOUT,
                                          start_new_session=True)
        while True:
            if self.child.poll() is not None:
                raise RuntimeError('native server exit: ' + self.log.read_text(errors='replace')[-1500:])
            try:
                with urlopen('http://127.0.0.1:%d/health' % self.port, timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                pass
            if time.monotonic() - started > seconds:
                raise RuntimeError('native server startup timeout')
            time.sleep(0.25)
        with urlopen('http://127.0.0.1:%d/props' % self.port, timeout=10) as response:
            self.props = json.load(response)
        if self.props.get('model_path') != str(self.pins['model']):
            raise RuntimeError('native server loaded another model')
        return round(time.monotonic() - started, 1)

    def prompt_ids(self, messages):
        rendered = post(self.port, '/apply-template', {'messages': messages})['prompt']
        return post(self.port, '/tokenize', {'content': rendered, 'add_special_tokens': False})['tokens'], rendered

    def count(self, text):
        return len(post(self.port, '/tokenize', {'content': text, 'add_special_tokens': False})['tokens'])

    def alive(self):
        return self.child is not None and self.child.poll() is None

    def route_check(self, protocol, messages, limit=8):
        """That the token-id prompt is what the server's own chat route processes: as many prompt tokens, and the
        same generated text over the length the chat route returned (the OpenAI-shaped route returns no tokens; a
        piece of a token at the cap is not held against it)."""
        ids, rendered = self.prompt_ids(messages)
        chat = post(self.port, '/chat/completions', dict(messages=messages, max_tokens=limit, temperature=0, seed=0))
        timings = chat.get('timings') or {}
        content = (((chat.get('choices') or [{}])[0].get('message') or {}).get('content') or '').strip()
        own = protocol.request_once(self.port, protocol.body(ids, limit), self.log, 300)['verified']['text'].strip()
        chat_prompt = (timings.get('cache_n') or 0) + (timings.get('prompt_n') or 0)
        same = bool(content) and (own == content or own.startswith(content[:max(4, len(content) - 4)]))
        return {'prompt_tokens': len(ids), 'chat_route_prompt_tokens': chat_prompt or None,
                'same_length': bool(chat_prompt) and chat_prompt == len(ids), 'same_generated_text': same,
                'chat_text_sha256': common.sha(content), 'own_text_sha256': common.sha(own),
                'rendered_sha256': common.sha(rendered)}

    def stop(self):
        if self.child and self.child.poll() is None:
            self.child.terminate()
            try:
                self.child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait(timeout=5)


class Memory:
    """The peak of the GPU memory in use, read from nvidia-smi every two seconds."""

    def __init__(self, query=('nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits')):
        self.query, self.peak, self.readings, self.event = query, 0, 0, threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def loop(self):
        while not self.event.is_set():
            out = subprocess.run(list(self.query), capture_output=True, text=True)
            if out.returncode == 0 and out.stdout.strip().isdigit():
                self.peak = max(self.peak, int(out.stdout.strip()))
                self.readings += 1
            self.event.wait(2)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.event.set()
        self.thread.join(timeout=5)


def existing(directory, plan_sha256, ids):
    """The rows that are done (their files are what they say) and those still to do."""
    done, todo = [], []
    for key in ids:
        path = directory / (common.sha(key) + '.json')
        if path.exists():
            prior = common.read_json(path)
            if prior['id'] != key or prior['plan_sha256'] != plan_sha256 or prior['text_sha256'] != common.text_sha(prior['text']):
                raise RuntimeError('old or damaged candidate: %s' % path.name)
            done.append(key)
        else:
            todo.append(key)
    return done, todo


def translate(server, protocol, key, direction, text, plan_sha256, directory, evidence, rule='v2'):
    """One row through the frozen protocol, its candidate file written once, the raw evidence beside it."""
    ids, rendered = server.prompt_ids([{'role': 'user', 'content': content(direction, text)}])
    source_tokens = server.count(text)
    cap = cap_for(source_tokens, len(ids), rule)
    if cap < MINIMUM_CAP:
        raise RuntimeError('no room for the output: %d prompt tokens' % len(ids))
    captured = protocol.request_once(server.port, protocol.body(ids, cap), server.log, 600, Path(evidence) / common.sha(key))
    verified = captured['verified']
    text = verified['text'].strip()                                       # the protocol strips too; the file holds the stripped text
    data = {
        'id': key, 'plan_sha256': plan_sha256, 'text': text, 'text_sha256': common.text_sha(text),
        'finish': 'eos' if verified['finish'] == 'eos' else 'budget', 'tokens': len(verified['tokens']), 'cap': cap,
        'status': 'CANDIDATE_ONLY', 'teacher': TEACHER,
        'evidence': {'prompt_sha256': common.sha(rendered), 'prompt_tokens': len(ids), 'source_tokens': source_tokens,
                     'request_sha256': captured['request_sha256'], 'response_sha256': captured['response_sha256'],
                     'server_log_sha256': captured['server_log_sha256'], 'prompt_ms': verified['timings']['prompt_ms'],
                     'predicted_ms': verified['timings']['predicted_ms'], 'wall_seconds': captured['wall_seconds']},
    }
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        staged = Path(temp) / 'new'
        common.write_new(staged, data)
        os.link(staged, directory / (common.sha(key) + '.json'))
    return data


def run(directory, pilot_only=False, limit=None, minutes=25, retry_failed=False):
    directory = Path(directory).resolve()
    plan_value = common.read_json(directory / 'plan.json')
    plan_sha256 = common.sha256_file(directory / 'plan.json')
    if plan_value['node'] != NODE or plan_value['original_model'] != TEACHER:
        raise RuntimeError('not a K01C generation directory')
    ok, why = lease_ok()
    if not ok:
        raise RuntimeError(why)
    started = time.monotonic()
    pins = k01c_identity.pins(k01c_identity.PANEL.read_text(encoding='utf-8'))
    if pins['model_sha256'] != plan_value['teacher']['model_sha256'] or pins['server_command'] != plan_value['teacher']['server_command']:
        raise RuntimeError('the pins of R38 are not the ones the plan registered')
    identity = {name: {'sha256': common.sha256_file(pins[name]), 'matches': common.sha256_file(pins[name]) == pins[name + '_sha256']}
                for name in ('model', 'binary', 'protocol')}
    if not all(item['matches'] for item in identity.values()):
        raise RuntimeError('teacher identity drift: %s' % identity)
    protocol = load_protocol(pins)
    records, manifest_sha256 = pack_rows(plan_value['pack']['dir'])
    if manifest_sha256 != plan_value['pack']['manifest_sha256']:
        raise RuntimeError('the pack changed since the plan was registered')
    source = {record['source_id']: record['source'] for record in records}
    members = {member['id']: member for unit in plan_value['units'] for member in unit['members']}
    pilot = set(plan_value['pilot'])
    ids = [key for key in members if key in pilot] + ([] if pilot_only else [key for key in members if key not in pilot])
    done, todo = existing(directory, plan_sha256, ids)
    batches = directory / 'batches'                              # apart from the candidate files the review reads
    batches.mkdir(exist_ok=True)
    number = len(list(batches.glob('batch-*.json'))) + 1
    name = 'batch-%03d' % number
    if not retry_failed:
        failed = {path.stem for path in (directory / 'failed').glob('*/*.json')}
        todo = [key for key in todo if common.sha(key) not in failed]
    if limit:
        todo = todo[:limit]
    receipt = {
        'node': NODE, 'batch': name, 'plan_sha256': plan_sha256, 'pack_manifest_sha256': manifest_sha256,
        'lease': common.read_json(LEASE).get('batch'), 'started_at': common.now(), 'operator': p01_budget.OPERATOR,
        'code_commit': common.git('rev-parse', 'HEAD'), 'code_sha256': common.code_sha256(CODE), 'host': common.host_facts(),
        'identity': identity, 'server_command': pins['server_command'], 'teacher': plan_value['teacher'],
        'rows_in_scope': len(ids), 'rows_before': len(done), 'rows_done': [], 'rows_failed': [], 'stopped': None,
        'scope': SCOPE,
    }
    if not todo:
        receipt.update(finished_at=common.now(), stopped='nothing to do', seconds=round(time.monotonic() - started, 1))
        return receipt, common.write_new(batches / (name + '.json'), receipt)
    server = Server(pins, directory / ('server-%s.log' % name))
    memory = Memory()
    evidence = directory / 'evidence' / name
    evidence.mkdir(parents=True, exist_ok=False)
    (directory / 'failed' / name).mkdir(parents=True, exist_ok=False)
    try:
        receipt['startup_seconds'] = server.start()
        receipt['props_sha256'] = common.write_new(batches / ('props-%s.json' % name), server.props)
        receipt['props'] = {k: server.props.get(k) for k in ('model_path', 'model_ftype', 'build_info', 'bos_token', 'eos_token')}
        with memory:
            first = todo[0]
            check = server.route_check(protocol, [{'role': 'user', 'content': content(members[first]['direction'], source[first])}])
            receipt['route_check'] = check
            if not (check['same_length'] and check['same_generated_text']):
                receipt['stopped'] = 'the token-id prompt is not what the chat route processes'
            for key in (todo if not receipt['stopped'] else []):
                ok, why = lease_ok()
                if not ok:
                    receipt['stopped'] = why
                    break
                if time.monotonic() - started > (minutes - 2) * 60:
                    receipt['stopped'] = 'time budget'
                    break
                if not server.alive():
                    receipt['stopped'] = 'native server exit'
                    break
                try:
                    row = translate(server, protocol, key, members[key]['direction'], source[key], plan_sha256, directory, evidence,
                                    plan_value.get('cap_rule', 'v1'))
                    receipt['rows_done'].append({k: row[k] for k in ('id', 'finish', 'tokens', 'cap')} | {'wall_seconds': row['evidence']['wall_seconds']})
                except Exception as error:                           # recorded; the row stays to do and is not retried unless asked
                    common.write_new(directory / 'failed' / name / (common.sha(key) + '.json'),
                                     {'id': key, 'batch': name, 'error': repr(error)[:400], 'at': common.now()})
                    receipt['rows_failed'].append(key)
                print(json.dumps({'k01c_row': len(receipt['rows_done']) + len(receipt['rows_failed']), 'of': len(todo),
                                  'finish': (receipt['rows_done'] or [{}])[-1].get('finish') if receipt['rows_done'] else None}),
                      flush=True)
        receipt.update(gpu_memory_peak_mib=memory.peak, gpu_memory_readings=memory.readings)
    finally:
        server.stop()
    done_now, left = existing(directory, plan_sha256, ids)
    receipt.update(finished_at=common.now(), seconds=round(time.monotonic() - started, 1), rows_done_now=len(done_now),
                   rows_left=len(left), server_log_sha256=common.sha256_file(server.log), server_log_bytes=server.log.stat().st_size)
    return receipt, common.write_new(batches / (name + '.json'), receipt)


def status(directory):
    """What the generation holds: per direction the rows done, their finish reasons, those failed and those left."""
    directory = Path(directory)
    plan_value = common.read_json(directory / 'plan.json')
    plan_sha256 = common.sha256_file(directory / 'plan.json')
    members = {member['id']: member for unit in plan_value['units'] for member in unit['members']}
    done, todo = existing(directory, plan_sha256, list(members))
    failed = sorted({path.stem for path in (directory / 'failed').glob('*/*.json')})
    by_sha = {common.sha(key): key for key in members}
    by_direction = {}
    for direction in common.DIRECTIONS:
        keys = [key for key in done if members[key]['direction'] == direction]
        finishes = Counter(common.read_json(directory / (common.sha(key) + '.json'))['finish'] for key in keys)
        by_direction[direction] = {'rows': sum(m['direction'] == direction for m in members.values()), 'done': len(keys),
                                   'left': sum(members[key]['direction'] == direction for key in todo),
                                   'failed': sum(members[by_sha[s]]['direction'] == direction for s in failed if s in by_sha),
                                   'finish': dict(finishes)}
    return {'node': NODE, 'plan_sha256': plan_sha256, 'rows': len(members), 'pilot': len(plan_value['pilot']), 'done': len(done),
            'left': len(todo), 'failed': len(failed), 'by_direction': by_direction,
            'batches': sorted(p.name for p in (directory / 'batches').glob('batch-*.json'))}


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = cli.add_subparsers(dest='step', required=True)
    p = action.add_parser('plan')
    p.add_argument('--pack', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data-root', type=Path, default=admission.ROOT)
    p.add_argument('--cap-rule', choices=sorted(CAP_RULES), default='v2')
    p = action.add_parser('run')
    p.add_argument('--dir', type=Path, required=True)
    p.add_argument('--pilot-only', action='store_true')
    p.add_argument('--limit', type=int)
    p.add_argument('--minutes', type=float, default=25)
    p.add_argument('--retry-failed', action='store_true')
    p = action.add_parser('status')
    p.add_argument('--dir', type=Path, required=True)
    args = cli.parse_args()
    if args.step == 'plan':
        value, digest = plan(args.pack, args.out, args.data_root, args.cap_rule)
        print(json.dumps({'node': NODE, 'plan_sha256': digest, 'rows': len(value['units']), 'pilot': len(value['pilot'])}))
        return 0
    if args.step == 'run':
        receipt, digest = run(args.dir, args.pilot_only, args.limit, args.minutes, args.retry_failed)
        print(json.dumps({'node': NODE, 'batch': receipt['batch'], 'rows_done': len(receipt['rows_done']),
                          'rows_failed': len(receipt['rows_failed']), 'rows_left': receipt['rows_left'], 'stopped': receipt['stopped'],
                          'seconds': receipt['seconds'], 'gpu_memory_peak_mib': receipt.get('gpu_memory_peak_mib'),
                          'route_check': receipt.get('route_check'), 'sha256': digest}))
        return 0
    print(json.dumps(status(args.dir)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
