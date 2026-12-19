"""R39-D01: the dense arms on the two panels through the pinned native server.

Usage:
  native_worker.py controller --source-commit SHA --phase smoke|native --arm ARM --version N
                              [--max-minutes M --timeout-s S]
  native_worker.py worker --source-commit SHA --phase smoke|native --arm ARM --version N

One no-replay batch per phase and arm (r39-d01-<phase>-<arm>-vN) under the shared V100 lease,
through the R7/R8 controller unchanged. The worker starts the pinned flex server on the official
GGUF of the arm, sends the prompts prepare_prompts.py froze as token-id arrays, validates every
answer with the frozen greedy protocol (the vocabulary bound and the end token of the arm), and
scores it with the project's chrF++. The smoke phase sends one row per panel and direction and
qualifies the assumptions before a full batch; the native phase sends every row of both panels.
Raw text and token ids stay on the V100; receipts hold hashes, counts and scores.
"""
import argparse
import hashlib
import json
import re
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for _p in (HERE, SCRIPTS / 'r38_r8', SCRIPTS / 'r38_r7', SCRIPTS / 'r38_r7' / 'a03',
           SCRIPTS / 'r38_r6_1', SCRIPTS / 'r38_r6' / 'a02', SCRIPTS / 'r38_r6' / 'b01',
           SCRIPTS / 'r38_r5' / 'b01', SCRIPTS / 'r38_r4' / 'l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r8_common            # noqa: E402  the R8 helpers over the R7 controller (lease, receipts)
import dense_plan as plan   # noqa: E402
import l02_eval             # noqa: E402  the project's chrF++
import panels               # noqa: E402  the R7 panel loader
import teacher_panel        # noqa: E402  the native server profile and the frozen protocol

CODE = ('dense_plan.py', 'native_worker.py')
FORWARDED = ('version', 'request_timeout', 'startup_seconds')
DEFAULTS = {'request_timeout': 900, 'startup_seconds': 900}
PROMPT_STATUS = 'R39_D01_PROMPTS_FROZEN'


def digest_ids(ids):
    return hashlib.sha256(json.dumps(list(ids), separators=(',', ':')).encode()).hexdigest()


def captured_text_sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


EMPTY_SHA = captured_text_sha('')
PLACEMENT = re.compile(r'load_tensors: offloaded (\d+)/(\d+) layers to GPU')


def placement(log_text):
    """The layer placement the server reported: (on the GPU, total) per model load."""
    return [(int(on), int(total)) for on, total in PLACEMENT.findall(log_text)]


def fully_on_gpu(loaded):
    """Every model load the server reported put all of its layers on the GPU."""
    return bool(loaded) and all(on == total for on, total in loaded)


class ArmProtocol:
    """The frozen greedy protocol with the vocabulary bound and the end token of one dense model.

    The frozen module names its vocabulary bound and its end token as module constants. They are
    set for the duration of one call and restored afterwards; every other line is the frozen code.
    """

    def __init__(self, frozen=None):
        self.frozen = teacher_panel.load_protocol() if frozen is None else frozen
        self.vocabulary = self.eos = None

    def bind(self, vocabulary, eos):
        if self.vocabulary is not None:
            raise RuntimeError('the protocol is already bound to a model')
        if not isinstance(vocabulary, int) or not isinstance(eos, int) or not 0 <= eos < vocabulary:
            raise ValueError('a vocabulary bound and an end token inside it are required')
        self.vocabulary, self.eos = vocabulary, eos

    def _call(self, name, *items):
        if self.vocabulary is None:
            raise RuntimeError('the protocol is not bound to a model')
        saved = self.frozen.VOCAB, self.frozen.EOS
        self.frozen.VOCAB, self.frozen.EOS = self.vocabulary, self.eos
        try:
            return getattr(self.frozen, name)(*items)
        finally:
            self.frozen.VOCAB, self.frozen.EOS = saved

    def body(self, ids, limit):
        return self._call('body', ids, limit)

    def request_once(self, port, request, logfile, timeout, capture_dir):
        return self._call('request_once', port, request, logfile, timeout, capture_dir)


def gpu_memory_mib():
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, timeout=20)
    return int(out.stdout.split()[0])


def server_command(arm, port):
    """The frozen native server profile on the model of one arm, every layer on the GPU."""
    command = teacher_panel.server_command(port)
    command[0] = '%s/%s' % (plan.ROOT, plan.RUNTIME['binary'])
    command[command.index('--model') + 1] = plan.arm_paths(arm)['model']
    command[command.index('--n-cpu-moe') + 1] = '0'
    return command


def server_environment():
    libraries = '%s/%s' % (plan.ROOT, plan.RUNTIME['libraries'])
    return {'HOME': '/home/cc', 'PATH': libraries + ':/usr/bin:/bin', 'LANG': 'C.UTF-8',
            'CUDA_VISIBLE_DEVICES': '0', 'LD_LIBRARY_PATH': libraries, 'NO_PROXY': '127.0.0.1,localhost'}


def verify_inputs(arm, prompts_version):
    """Model, server, runtime, protocol and prompts equal the plan; the prompts receipt binds the file."""
    paths = plan.arm_paths(arm)
    spec = plan.ARMS[arm]
    facts = {'model': plan.verified(paths['model'], spec['model_sha256'])}
    if Path(paths['model']).stat().st_size != spec['model_bytes']:
        raise RuntimeError('model of another size: ' + arm)
    metadata = plan.gguf_metadata(paths['model'])
    other = {key: metadata.get(key) for key, value in spec['gguf'].items() if metadata.get(key) != value}
    if other:
        raise RuntimeError('the GGUF header of %s does not say what the plan names: %r' % (arm, other))
    facts['gguf'] = dict(spec['gguf'])
    facts['binary'] = plan.verified('%s/%s' % (plan.ROOT, plan.RUNTIME['binary']), plan.RUNTIME['binary_sha256'])
    facts['libraries'] = {name: plan.verified('%s/%s/%s' % (plan.ROOT, plan.RUNTIME['libraries'], name), sha)
                          for name, sha in sorted(plan.RUNTIME['libraries_sha256'].items())}
    facts['protocol'] = plan.verified(plan.RUNTIME['protocol'], plan.RUNTIME['protocol_sha256'])
    directory = Path(plan.PROMPTS % prompts_version)
    receipt = plan.read_json(directory / 'receipt.json')
    if receipt['status'] != PROMPT_STATUS:
        raise RuntimeError('the prompts are not frozen')
    if plan.sha256_file(HERE / 'dense_plan.py') != receipt['code_sha256']['dense_plan.py']:
        raise RuntimeError('the plan changed after the prompts were frozen')
    facts['prompts'] = plan.verified(str(directory / (arm + '.json')), receipt['arms'][arm]['sha256'])
    facts['prompts_receipt_sha256'] = plan.sha256_file(directory / 'receipt.json')
    return facts, directory / (arm + '.json'), plan.vocabulary(arm)


def references():
    """The reference text of every row by key, from the two panels at their planned hashes."""
    path = '%s/%s' % (plan.ROOT, plan.PANEL_FILES['native200'][0])
    plan.verified(path, plan.PANEL_FILES['native200'][1])
    out = {row['id']: row['reference'] for row in plan.read_json(path)['rows']}
    panel, _ = panels.load_panels(1)
    out.update({row['token_record_sha256']: row['reference'] for row in panel['rows']})
    return out


def summarize(records):
    """Counts, chrF++ and speed by panel and direction. No text."""
    groups = {}
    for panel in plan.PANELS:
        for direction in plan.DIRECTIONS:
            done = [r for r in records if r['panel'] == panel and r['direction'] == direction]
            if done:
                groups['%s:%s' % (panel, direction)] = {
                    'rows': len(done), 'eos': sum(r['finish'] == 'eos' for r in done),
                    'capped': sum(r['finish'] == 'length' for r in done),
                    'empty': sum(r['text_sha256'] == EMPTY_SHA for r in done),
                    'chrfpp_mean': sum(r['chrfpp'] for r in done) / len(done),
                    'generated_tokens': sum(r['generated_tokens'] for r in done),
                    'number_errors': sum(bool(r['digit_multiset_diff']) for r in done),
                    'prompt_tokens': sum(r['prompt_tokens'] for r in done),
                    'prompt_ms': sum(r['prompt_ms'] for r in done),
                    'predicted_ms': sum(r['predicted_ms'] for r in done)}
    tokens = sum(r['generated_tokens'] for r in records)
    predicted_ms = sum(r['predicted_ms'] for r in records)
    prompt_ms, prompt_tokens = sum(r['prompt_ms'] for r in records), sum(r['prompt_tokens'] for r in records)
    speed = {'decode_tok_s': tokens / (predicted_ms / 1000.0) if predicted_ms > 0 else None,
             'prefill_ms_per_token': prompt_ms / prompt_tokens if prompt_tokens else None}
    return groups, speed


def run_arm(args, out):
    """GPU: one arm through the pinned flex server on the rows of its phase."""
    arm = args.arm
    facts, prompt_file, vocabulary = verify_inputs(arm, args.version)
    prompts = plan.read_json(prompt_file)
    if prompts['eos'] != plan.ARMS[arm]['eos'] or prompts['vocabulary'] != vocabulary:
        raise RuntimeError('the prompt file names another model than the plan')
    rows = prompts['rows'] if args.phase == 'native' else plan.smoke_rows(prompts['rows'])
    reference = references()
    protocol = ArmProtocol()
    protocol.bind(vocabulary, plan.ARMS[arm]['eos'])

    def check():
        r8_common.r7.mw.stage2_worker.guard(args.batch)()

    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    room = out / arm
    room.mkdir(mode=0o700, exist_ok=False)
    log = room / 'server.log'
    raw, records, peak, after_load = [], [], 0, None
    started = time.monotonic()
    with log.open('xb') as handle:
        child = subprocess.Popen(server_command(arm, port), env=server_environment(),
                                 stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            teacher_panel.wait_for_health(child, port, log, args.startup_seconds)
            with urlopen('http://127.0.0.1:%d/props' % port, timeout=10) as response:
                props = json.load(response)
            if props.get('model_path') != plan.arm_paths(arm)['model']:
                raise RuntimeError('the native server loaded another model')
            loaded = placement(log.read_text(encoding='utf-8', errors='replace'))
            if not fully_on_gpu(loaded):
                raise RuntimeError('the server did not place every layer on the GPU: %r' % (loaded,))
            r8_common.write_new(room / 'props.json', props)
            peak = after_load = gpu_memory_mib()
            for row in rows:
                check()
                if child.poll() is not None:
                    raise RuntimeError('native server exit')
                if reference.get(row['key']) is None:
                    raise RuntimeError('no reference for a prompt row')
                request = protocol.body(row['prompt_ids'], row['cap'])
                captured = protocol.request_once(
                    port, request, log, args.request_timeout, room / ('request-%s-%03d' % (row['panel'], row['index'])))
                verified = captured['verified']
                record = {
                    'index': row['index'], 'arm': arm, 'panel': row['panel'], 'direction': row['direction'],
                    'key': row['key'], 'family': row['family'], 'screen': row['screen'],
                    'prompt_tokens': row['prompt_tokens'], 'cap': row['cap'], 'panel_cap': row['panel_cap'],
                    'finish': verified['finish'], 'generated_tokens': len(verified['tokens']),
                    'generated_ids_sha256': digest_ids(verified['tokens']),
                    'text_sha256': captured_text_sha(verified['text']),
                    'native_request_sha256': captured['request_sha256'],
                    'response_sha256': captured['response_sha256'],
                    'prompt_ms': verified['timings']['prompt_ms'],
                    'predicted_ms': verified['timings']['predicted_ms']}
                record.update(l02_eval.score_texts(verified['text'], reference[row['key']]))
                records.append(record)
                raw.append({'index': row['index'], 'panel': row['panel'], 'key': row['key'],
                            'tokens': verified['tokens'], 'text': verified['text']})
                print(json.dumps({'native_row': arm, 'panel': row['panel'], 'index': row['index'],
                                  'finish': record['finish'], 'tokens': record['generated_tokens']}), flush=True)
                peak = max(peak, gpu_memory_mib())
        finally:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
    seconds = time.monotonic() - started
    r8_common.write_new(room / 'raw-v100-only.json', raw)
    r8_common.write_new(room / 'records.json', records)
    groups, speed = summarize(records)
    return {
        'batch': args.batch, 'phase': args.phase, 'source_commit': args.source_commit, 'arm': arm,
        'arm_meaning': plan.ARMS[arm]['meaning'], 'identity': facts, 'rows': len(rows),
        'row_keys': [row['key'] for row in rows], 'groups': groups, 'speed': speed,
        'vram_mib_after_load': after_load, 'vram_mib_peak_sampled': peak, 'layers_on_gpu': loaded,
        'model_bytes': plan.ARMS[arm]['model_bytes'], 'seconds': seconds,
        'protocol_sha256': plan.RUNTIME['protocol_sha256'], 'server_command': server_command(arm, port),
        'code_sha256': {name: plan.sha256_file(HERE / name) for name in CODE},
        'scope': plan.SCOPE, 'promotion_eligible': False}


def resolve_batch(args):
    return plan.batch_name(args.phase, args.arm, args.version)


def forward(args):
    """The worker arguments after the source commit: phase, arm and version first, so the worker
    resolves the batch the controller reserved."""
    return (['--phase', args.phase, '--arm', args.arm, '--version', str(args.version)]
            + [item for name in FORWARDED[1:]
               for item in ('--' + name.replace('_', '-'), str(getattr(args, name)))])


def build_parser():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('controller', 'worker'):
        p = sub.add_parser(name)
        p.add_argument('--source-commit', required=True)
        p.add_argument('--phase', choices=list(plan.PHASES), required=True)
        p.add_argument('--arm', choices=sorted(plan.ARMS), required=True)
        p.add_argument('--version', type=int, default=1)
        for field in FORWARDED[1:]:
            p.add_argument('--' + field.replace('_', '-'), type=int, default=DEFAULTS[field])
        if name == 'controller':
            p.add_argument('--max-minutes', type=int)
            p.add_argument('--timeout-s', type=int)
    return parser


def main():
    args = build_parser().parse_args()
    args.batch = resolve_batch(args)
    if args.mode == 'controller':
        args.max_minutes = args.max_minutes or plan.LEASES[args.phase][0]
        args.timeout_s = args.timeout_s or plan.LEASES[args.phase][1]
        raise SystemExit(r8_common.controller(args, Path(__file__), plan.LABEL, args.phase, forward))
    try:
        raise SystemExit(r8_common.worker_shell(args, run_arm, resolve_batch(args)))
    except SystemExit:
        raise
    except Exception:
        print(traceback.format_exc(), flush=True)
        raise SystemExit(4)


if __name__ == '__main__':
    main()
