"""R38-R6 F01 run entry: the final comparison on the fresh and retention rows.

Phases, each one no-replay batch (the panel runs on the CPU):
  panel     CPU. Rebuild the 96 evaluation rows from the research contract and freeze them.
  kvcheck   GPU. The cached decoder against the full-prefix decoder on four rows of this
            panel (the shortest and the longest prompt of each direction, 64 steps), with
            the adapter of the R5 best checkpoint and without it.
  k128      GPU. The original K128 through the pinned native server on every row.
  generate  GPU. BASE (the original K64) and one adapter checkpoint on every row, in one
            lease, with the cached decoder this panel's own check admitted.

The controller (CPU, outside the shared lease) stays torch-free. Raw text, token ids and
per-step margins stay on the V100 and the Drive research space.
"""
import argparse
import datetime
import json
import os
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2]
for _p in (HERE, HERE.parent / 'a02', HERE.parent / 'b01', HERE.parent / 'b03', HERE.parents[1] / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_run
import b01_worker  # sets up the pinned bridge paths and the shared lease worker
import eval_rows
import l02_worker
import stage2_worker
import teacher_panel

PHASES = ('kvcheck', 'k128', 'generate')
PANEL_BATCH = 'r38-r6-f01-panel-v%d'
KVCHECK_BATCH = 'r38-r6-f01-kvcheck-v%d'
K128_BATCH = 'r38-r6-f01-k128-v%d'
GENERATE_TEMPLATE = 'r38-r6-f01-generate-v1-%s-s%03d'
SYSTEMS = ('r5', 'r6')
CHECK_STEPS = 64                  # tokens the decoder check compares on every check row
# Lease minutes and worker timeouts per phase; the shared lease admits at most 180 minutes.
LEASES = {'kvcheck': (150, 8700), 'k128': (170, 9900), 'generate': (175, 10200)}
ACCEPTED = ('KV_CACHE_TOKEN_IDENTICAL_ON_PANEL', 'KV_CACHE_DIVERGES_ONLY_AT_TOP2_TIES')
HOLDER, PROJECT = stage2_worker.HOLDER, stage2_worker.PROJECT
PANEL_STATUS = 'R38_R6_F01_PANEL_PASS'
SOURCES = ('eval_rows.py', 'eval_worker.py')
DIRECTIONS = eval_rows.DIRECTIONS
SCOPE = 'R38_R6_F01_LIMITED_INTERNAL_RESEARCH_ONLY_NOT_INDEPENDENT_QUALIFICATION'
write_new = stage2_worker.write_new


def label(phase):
    return 'MT_PRUNING_R38_R6_F01_' + phase.upper()


def pinned(entry):
    """The bytes of a pinned file under the cache root."""
    path = ROOT / entry[0]
    raw = path.read_bytes()
    import hashlib
    if hashlib.sha256(raw).hexdigest() != entry[1]:
        raise RuntimeError('pin drift: ' + entry[0])
    return raw


def known_groups():
    """Every group that the training, probe and development panels of R5 and R6 read."""
    panel, _ = b01_worker.load_panel()
    return {row['group'] for role in ('train', 'probe', 'generation') for row in panel['rows'][role]}


def load_panel(version):
    out = ROOT / (PANEL_BATCH % version)
    preflight = json.loads((out / 'preflight.json').read_bytes())
    if preflight['status'] != PANEL_STATUS:
        raise RuntimeError('F01 panel preflight not passed')
    if l02_worker.sha256_file(out / 'panel.json') != preflight['panel_sha256']:
        raise RuntimeError('F01 panel drift')
    for name, expected in preflight['source_hashes'].items():
        if l02_worker.sha256_file(HERE / name) != expected:
            raise RuntimeError('F01 source drift: ' + name)
    panel = json.loads((out / 'panel.json').read_bytes())
    eval_rows.validate(panel['rows'], known_groups())
    return panel, preflight


def check_rows(rows):
    """The rows of the decoder check: per direction the shortest and the longest prompt,
    each cut to the check length so the full-prefix pass stays inside one lease."""
    chosen = []
    for direction in DIRECTIONS:
        subset = sorted((r for r in rows if r['direction'] == direction), key=lambda r: (r['start'], r['group']))
        for row in (subset[0], subset[-1]):
            chosen.append(dict(row, generation_cap=CHECK_STEPS))
    return chosen


def load_checkpoint(batch, step):
    """The saved state of a checkpoint (the R5 candidate, or a verified checkpoint of an R6
    arm) and the record it is checked against: its training batch's receipt and the file."""
    source = ROOT / batch
    receipt_path = source / 'worker_receipt.json'
    receipt = json.loads(receipt_path.read_bytes()) if receipt_path.is_file() else {}
    if receipt.get('phase') != 'train':
        raise RuntimeError('not a training batch: %s' % batch)
    if batch.startswith('r38-r5-b01-train-v'):
        checkpoint, record = b01_worker.trained_checkpoint(SimpleNamespace(resume_from=batch, step=step))
        manifest = b01_worker.load_panel()[1]['panel_sha256']
    else:
        matches = [c for c in receipt['checkpoints'] if c['step'] == step]
        if len(matches) != 1 or matches[0].get('reload_verified') is not True:
            raise RuntimeError('the checkpoint is missing or unverified: %s %d' % (batch, step))
        checkpoint = source / 'run' / 'B01' / matches[0]['path']
        if l02_worker.sha256_file(checkpoint) != matches[0]['sha256']:
            raise RuntimeError('checkpoint drift: %s %d' % (batch, step))
        record = dict(matches[0], source_commit=receipt['source_commit'])
        manifest = receipt.get('b02_panel_sha256') or receipt['stage_panel_sha256']
    state = stage2_worker.torch_load(checkpoint)
    if (state['adapter_identity'] != record['adapter_identity'] or state['step'] != step
            or state['source_commit'] != record['source_commit']
            or state['dataset_manifest_sha256'] != manifest):
        raise RuntimeError('checkpoint identity mismatch: %s %d' % (batch, step))
    return state, {'batch': batch, 'step': step, 'sha256': record['sha256'],
                   'source_commit': record['source_commit'], 'dataset_manifest_sha256': manifest,
                   'adapter_identity': record['adapter_identity'], 'stage_arm': state.get('stage_arm'),
                   'bytes': checkpoint.stat().st_size}


def loaded_adapter(state):
    """A fresh adapter carrying a checkpoint's weights, frozen for generation."""
    adapter = b01_worker.new_adapter('cuda')
    adapter.load_state_dict(state['adapter'], strict=True)
    adapter.eval()
    adapter.requires_grad_(False)
    return adapter


def arm_summary(records, rows):
    """A generation arm by group: counts, chrF++, number errors and speed. No text."""
    def group(subset, results):
        if not subset:
            return None
        tokens = sum(r['generated_tokens'] for r in results)
        seconds = sum(r['elapsed_seconds'] for r in results)
        return {'rows': len(subset), 'eos': sum(r['eos'] for r in results),
                'capped': sum(r['capped'] for r in results),
                'chrfpp_mean': sum(r['chrfpp'] for r in results) / len(results),
                'number_errors': sum(r['digit_multiset_diff'] > 0 for r in results),
                'generated_tokens': tokens,
                'generation_tokens_per_second': tokens / seconds if seconds else None,
                'rows_below_tie_epsilon': sum(r['min_top2_margin'] is not None
                                              and r['min_top2_margin'] < analyze_run.TIE_EPSILON
                                              for r in results)}
    summary = {'all': group(rows, records), 'by_group': {}}
    for role, direction, corpus in sorted(eval_rows.EXPECTED):
        pairs = [(row, record) for row, record in zip(rows, records)
                 if (row['role'], row['direction'], row['corpus']) == (role, direction, corpus)]
        summary['by_group']['%s:%s:%s' % (role, direction, corpus)] = group(
            [row for row, _ in pairs], [record for _, record in pairs])
    return summary


def worker_panel(args):
    """CPU: rebuild the evaluation rows from the contract and freeze them. No lease, no GPU;
    nothing is printed but hashes and counts."""
    import numpy
    import tokenizers
    import transformers
    os.umask(0o077)
    out = ROOT / (PANEL_BATCH % args.version)
    if out.exists():
        raise SystemExit('F01 panel identity exists; no replay')
    if l02_worker.sha256_file(SOURCE / eval_rows.CONTRACT[0]) != eval_rows.CONTRACT[1]:
        raise RuntimeError('research contract drift')
    contract = json.loads((SOURCE / eval_rows.CONTRACT[0]).read_bytes())
    versions = {module.__name__: module.__version__ for module in (numpy, tokenizers, transformers)}
    if versions != contract['baseline']['runtime']['evaluation']['required_tokenizer_versions']:
        raise RuntimeError('tokenizer versions are not the ones the contract bound: %s' % versions)
    if eval_rows.EOS != l02_worker.EOS:
        raise RuntimeError('another end-of-sequence id than the model pin')
    pin = contract['baseline']['models']['tokenizer']
    directory = Path(pin['host_path'])
    for name, key in (('tokenizer.json', 'tokenizer_json_sha256'),
                      ('tokenizer_config.json', 'tokenizer_config_sha256')):
        if l02_worker.sha256_file(directory / name) != pin[key]:
            raise RuntimeError('tokenizer drift: ' + name)
    corpus = Path.home() / 'mt-pruning-platform/mtpruning/corpus.py'
    if l02_worker.sha256_file(corpus) != pin['corpus_py_sha256']:
        raise RuntimeError('prompt builder drift')
    sys.path.insert(0, str(corpus.parents[1]))
    from mtpruning.corpus import build_prompt
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=False)
    spec = json.loads(pinned(eval_rows.SPEC))
    if (spec['n_predict'], spec['temperature'], spec['top_k'], spec['repeat_penalty']) != (640, 0, 1, 1):
        raise RuntimeError('the native request spec is not the frozen greedy protocol')
    projection = ROOT / eval_rows.PROJECTION
    rows = eval_rows.build(
        contract, pinned(eval_rows.CSV), json.loads(projection.read_bytes()), spec,
        build_prompt=build_prompt,
        prompt_ids=lambda prompt: tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}], add_generation_prompt=True, return_dict=True,
            return_tensors='pt')['input_ids'][0].tolist(),
        tokenize=lambda text: tokenizer.encode(text, add_special_tokens=False))
    if any(row['start'] + spec['n_predict'] > eval_rows.NATIVE_CONTEXT for row in rows):
        raise RuntimeError('a prompt with the native prediction budget exceeds the context')
    known = known_groups()
    eval_rows.validate(rows, known)
    summary = eval_rows.summarize(rows)
    summary['check_rows'] = [
        {k: row[k] for k in ('group', 'role', 'corpus', 'direction', 'start', 'reference_tokens')}
        for row in check_rows(rows)]
    out.mkdir(mode=0o700)
    panel = {'rows': rows, 'f01': {
        'contract': {'path': eval_rows.CONTRACT[0], 'sha256': eval_rows.CONTRACT[1]},
        'csv': {'path': eval_rows.CSV[0], 'sha256': eval_rows.CSV[1]},
        'request_spec': {'path': eval_rows.SPEC[0], 'sha256': eval_rows.SPEC[1]},
        'projection_sha256': l02_worker.sha256_file(projection),
        'tokenizer': {'host_path': pin['host_path'], 'tokenizer_json_sha256': pin['tokenizer_json_sha256'],
                      'tokenizer_config_sha256': pin['tokenizer_config_sha256'],
                      'corpus_py_sha256': pin['corpus_py_sha256']},
        'versions': versions, 'eos': eval_rows.EOS,
        'cap_rule': 'min(%d, max(%d, reference_tokens + %d))' % (eval_rows.MAX_CAP, eval_rows.MIN_CAP,
                                                                 eval_rows.HEADROOM)}}
    write_new(out / 'panel.json', panel)
    preflight = {
        'status': PANEL_STATUS, 'source_commit': args.source_commit,
        'panel_sha256': l02_worker.sha256_file(out / 'panel.json'),
        'source_hashes': {name: l02_worker.sha256_file(HERE / name) for name in SOURCES},
        'binding': panel['f01'], 'summary': summary,
        'roles': {role: sum(r['role'] == role for r in rows) for role in eval_rows.ROLES},
        'groups_shared_with_training_or_development_panels': 0,
        'not_read': ['NATIVE200_PROTECTED', 'FINAL_NEW_PROTECTED', 'ISSUE_13_PROTECTED',
                     'UNBOUND_TICO19_CANDIDATES'],
        'scope': SCOPE}
    write_new(out / 'preflight.json', preflight)
    print(json.dumps({k: preflight[k] for k in ('status', 'panel_sha256', 'roles', 'summary')},
                     sort_keys=True))
    return 0


def validated_decoder(version, preflight, model):
    """The cached decoder, usable only after this panel's own check passed with this module
    and this model; the check result is read, never assumed."""
    import kv_generate
    source = ROOT / (KVCHECK_BATCH % version)
    chain = json.loads(source.with_name(source.name + '.chain_receipt.json').read_bytes())
    receipt = json.loads((source / 'worker_receipt.json').read_bytes())
    report = json.loads((source / 'kvcheck.json').read_bytes())
    module = l02_worker.sha256_file(HERE.parents[1] / 'r38_r5' / 'b01' / 'kv_generate.py')
    if (chain.get('status') != 'CHAIN_TERMINAL'
            or receipt.get('kvcheck_sha256') != l02_worker.sha256_file(source / 'kvcheck.json')
            or report['status'] not in ACCEPTED
            or report['kv_generate_sha256'] != module
            or report['model_sha256'] != l02_worker.MODEL_SHA256
            or report['panel_sha256'] != preflight['panel_sha256']):
        raise RuntimeError('the cached decoder has not been validated on this panel, module and model')
    return kv_generate.KVDecoder(model, b01_worker.LAYERS), module


def worker_kvcheck(args, out):
    """GPU: the full-prefix decoder on the check rows, then the cached decoder against it."""
    import torch
    import b01_driver
    import kv_generate
    os.umask(0o077)
    panel, preflight = load_panel(args.panel_version)
    state, record = load_checkpoint(args.checkpoint_batch, args.checkpoint_step)
    model = stage2_worker.build_model(args.grouped)
    score = b01_worker.score_factory(b01_worker.load_tokenizer(b01_worker.load_panel()[1]))
    rows = check_rows(panel['rows'])

    def check():
        stage2_worker.guard(args.batch)()

    adapters = {'BASE': None, 'B01': loaded_adapter(state)}
    (out / 'full').mkdir(mode=0o700, exist_ok=False)
    reference, seconds = {arm: {} for arm in adapters}, {}
    for arm, adapter in adapters.items():
        started = time.monotonic()
        records = b01_driver.generate_panel(
            rows, adapter, model['hidden'], model['logits'], score, check=check,
            frozen_identity=model['frozen_identity'], eos=l02_worker.EOS, device='cuda',
            target=out / 'full' / arm, name=arm, cache=None)
        for row, result in zip(rows, records):
            reference[arm][row['token_record_sha256']] = result['generated_ids_sha256']
        seconds['full_' + arm] = time.monotonic() - started

    def full_logits(candidate, ids):
        with torch.no_grad():
            tokens = torch.tensor(ids, device='cuda', dtype=torch.long)
            return model['logits'](model['hidden'](candidate, tokens, False)[:, -1:])

    probe = {arm: [0, 2] for arm in adapters}  # the shortest row of each direction
    started = time.monotonic()
    report = kv_generate.validate_decoder(
        kv_generate.KVDecoder(model['model'], b01_worker.LAYERS), rows, reference,
        adapters=adapters, full_logits=full_logits, eos=l02_worker.EOS, check=check,
        probe=probe, probe_steps=args.probe_steps)
    report.update(
        batch=args.batch, source_commit=args.source_commit,
        panel_sha256=preflight['panel_sha256'], model_sha256=l02_worker.MODEL_SHA256,
        checkpoint_batch=args.checkpoint_batch, checkpoint_step=args.checkpoint_step,
        checkpoint_sha256=record['sha256'], check_steps=CHECK_STEPS, probe_rows=probe,
        probe_steps=args.probe_steps, seconds_cached=time.monotonic() - started,
        kv_generate_sha256=l02_worker.sha256_file(HERE.parents[1] / 'r38_r5' / 'b01' / 'kv_generate.py'),
        wall_seconds=dict(seconds, cached=time.monotonic() - started), promotion_eligible=False)
    write_new(out / 'kvcheck.json', report)
    receipt = {
        'batch': args.batch, 'phase': 'kvcheck', 'source_commit': args.source_commit,
        'status': report['status'], 'arms': report['arms'], 'divergences': report['divergences'],
        'logit_probe_steps': len(report['logit_probes']),
        'max_abs_logit_diff': max((p['max_abs_logit_diff'] for p in report['logit_probes']), default=None),
        'kv_generate_sha256': report['kv_generate_sha256'],
        'kvcheck_sha256': l02_worker.sha256_file(out / 'kvcheck.json'),
        'panel_sha256': preflight['panel_sha256'], 'checkpoint_sha256': record['sha256'],
        'check_rows': [{k: row[k] for k in ('group', 'direction', 'start')} for row in rows],
        'check_steps': CHECK_STEPS, 'seconds': report['wall_seconds'],
        'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                   'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
        'promotion_eligible': False}
    write_new(out / 'worker_receipt.json', receipt)
    return receipt


def k128_rows(panel):
    """What the native server is asked: token-id prompts, the panel's cap, the reference for
    scoring. The prompt ids are the request identity the contract bound."""
    return [{'direction': row['direction'], 'role': row['role'], 'corpus': row['corpus'],
             'group': row['group'], 'token_record_sha256': row['token_record_sha256'],
             'contract_request_sha256': row['request_sha256'],
             'prompt_ids': list(row['ids'][:row['start']]), 'reference': row['reference'],
             'reference_tokens': row['reference_tokens'], 'cap': row['generation_cap']}
            for row in panel['rows']]


def worker_k128(args, out):
    """GPU: the original K128 through the pinned native server on every row, with the
    frozen greedy protocol of the A02 teacher panel."""
    import l02_eval
    os.umask(0o077)
    check = stage2_worker.guard(args.batch)
    panel, preflight = load_panel(args.panel_version)
    if l02_worker.sha256_file(teacher_panel.BINARY) != teacher_panel.BINARY_SHA256:
        raise RuntimeError('native server binary drift')
    protocol = teacher_panel.load_protocol()
    if l02_worker.sha256_file(teacher_panel.MODEL) != teacher_panel.MODEL_SHA256:
        raise RuntimeError('K128 model drift')
    rows = k128_rows(panel)
    if any(not row['prompt_ids'] or len(row['prompt_ids']) + row['cap'] > teacher_panel.CONTEXT
           for row in rows):
        raise RuntimeError('a row exceeds the native context')
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    environment = dict(HOME='/home/cc', PATH=str(teacher_panel.BINARY.parent) + ':/usr/bin:/bin',
                       LANG='C.UTF-8', CUDA_VISIBLE_DEVICES='0',
                       LD_LIBRARY_PATH=str(teacher_panel.LIBS), NO_PROXY='127.0.0.1,localhost')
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
                    'index': index, 'direction': row['direction'], 'role': row['role'],
                    'corpus': row['corpus'], 'group': row['group'],
                    'token_record_sha256': row['token_record_sha256'],
                    'contract_request_sha256': row['contract_request_sha256'],
                    'prompt_tokens': len(row['prompt_ids']), 'cap': row['cap'],
                    'finish': verified['finish'], 'generated_tokens': len(verified['tokens']),
                    'tokens': verified['tokens'], 'text': verified['text'],
                    'text_sha256': captured_sha(verified['text']),
                    'native_request_sha256': captured['request_sha256'],
                    'response_sha256': captured['response_sha256'],
                    'prompt_ms': verified['timings']['prompt_ms'],
                    'predicted_ms': verified['timings']['predicted_ms'],
                    'wall_seconds': captured['wall_seconds']}
                record.update(l02_eval.score_texts(verified['text'], row['reference']))
                records.append(record)
                print(json.dumps({'k128_row': index, 'direction': row['direction'],
                                  'finish': record['finish'], 'tokens': record['generated_tokens'],
                                  'chrfpp': record['chrfpp']}), flush=True)
        finally:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
    write_new(out / 'k128-panel-v100-only.json', {'records': records})
    receipt = {
        'batch': args.batch, 'phase': 'k128', 'source_commit': args.source_commit,
        'system': {'name': 'Original K128, Q4_K_M native llama.cpp, greedy (temp 0, top-k 1)',
                   'model_path': str(teacher_panel.MODEL),
                   'model_bytes': teacher_panel.MODEL.stat().st_size,
                   'model_sha256': teacher_panel.MODEL_SHA256,
                   'binary_sha256': teacher_panel.BINARY_SHA256,
                   'protocol_sha256': teacher_panel.PROTOCOL_SHA256,
                   'server_command': teacher_panel.server_command(port)},
        'panel_sha256': preflight['panel_sha256'], 'rows': len(records),
        'summary': k128_summary(records),
        'raw_sha256': l02_worker.sha256_file(out / 'k128-panel-v100-only.json'),
        'seconds': time.monotonic() - started, 'scope': SCOPE, 'promotion_eligible': False}
    write_new(out / 'worker_receipt.json', receipt)
    return receipt


def captured_sha(text):
    import hashlib
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def k128_summary(records):
    """The native rows by group: counts, chrF++ and number errors. No text."""
    def group(subset):
        if not subset:
            return None
        tokens = sum(r['generated_tokens'] for r in subset)
        return {'rows': len(subset), 'eos': sum(r['finish'] == 'eos' for r in subset),
                'capped': sum(r['finish'] == 'length' for r in subset),
                'chrfpp_mean': sum(r['chrfpp'] for r in subset) / len(subset),
                'number_errors': sum(r['digit_multiset_diff'] > 0 for r in subset),
                'generated_tokens': tokens,
                'generation_tokens_per_second': tokens / (sum(r['predicted_ms'] for r in subset) / 1000)
                if sum(r['predicted_ms'] for r in subset) else None}
    summary = {'all': group(records), 'by_group': {}}
    for role, direction, corpus in sorted(eval_rows.EXPECTED):
        subset = [r for r in records if (r['role'], r['direction'], r['corpus']) == (role, direction, corpus)]
        summary['by_group']['%s:%s:%s' % (role, direction, corpus)] = group(subset)
    return summary


def worker_generate(args, out):
    """GPU: BASE (the original K64) and one adapter checkpoint on every row, in this lease."""
    import torch
    import b01_driver
    os.umask(0o077)
    panel, preflight = load_panel(args.panel_version)
    state, record = load_checkpoint(args.checkpoint_batch, args.checkpoint_step)
    model = stage2_worker.build_model(args.grouped)
    score = b01_worker.score_factory(b01_worker.load_tokenizer(b01_worker.load_panel()[1]))

    def check():
        stage2_worker.guard(args.batch)()

    cache, module = validated_decoder(args.kvcheck_version, preflight, model['model'])
    summary, seconds = {}, {}
    for arm in ('BASE', 'B01'):
        adapter = loaded_adapter(state) if arm == 'B01' else None
        started = time.monotonic()
        records = b01_driver.generate_panel(
            panel['rows'], adapter, model['hidden'], model['logits'], score, check=check,
            frozen_identity=model['frozen_identity'], eos=l02_worker.EOS, device='cuda',
            target=out / arm, name=arm, cache=cache)
        summary[arm], seconds[arm] = arm_summary(records, panel['rows']), time.monotonic() - started
    receipt = {
        'batch': args.batch, 'phase': 'generate', 'system': args.system,
        'source_commit': args.source_commit, 'model_sha256': l02_worker.MODEL_SHA256,
        'panel_sha256': preflight['panel_sha256'], 'decoder': 'kv_cache',
        'kv_generate_sha256': module, 'kvcheck_version': args.kvcheck_version,
        'checkpoint_batch': record['batch'], 'checkpoint_step': record['step'],
        'checkpoint_sha256': record['sha256'], 'checkpoint_source_commit': record['source_commit'],
        'checkpoint_bytes': record['bytes'], 'adapter_identity': record['adapter_identity'],
        'rows': len(panel['rows']), 'arms': summary, 'seconds': seconds,
        'grouped_experts': args.grouped,
        'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                   'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
        'scope': SCOPE, 'promotion_eligible': False}
    write_new(out / 'worker_receipt.json', receipt)
    return receipt


def worker(args):
    os.umask(0o077)
    l02_worker.assert_pins()
    out = ROOT / args.batch
    out.mkdir(mode=0o700, exist_ok=False)
    if args.phase == 'kvcheck':
        receipt = worker_kvcheck(args, out)
    elif args.phase == 'k128':
        receipt = worker_k128(args, out)
    else:
        receipt = worker_generate(args, out)
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return 0


def preflight(args):
    """CPU-only check before any lease: the panel validates, every checkpoint named by the
    comparison loads with its own identity, and the decoder check, once it exists, belongs
    to this panel."""
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    panel, report = load_panel(args.panel_version)
    report = dict(report, status='F01_PREFLIGHT_PASS', source_commit=args.source_commit, checkpoints={})
    for system in SYSTEMS:
        batch, step = getattr(args, system + '_batch'), getattr(args, system + '_step')
        if not batch:
            continue
        state, record = load_checkpoint(batch, step)
        report['checkpoints'][system] = {k: record[k] for k in (
            'batch', 'step', 'sha256', 'source_commit', 'dataset_manifest_sha256', 'stage_arm', 'bytes')}
    check = ROOT / (KVCHECK_BATCH % args.kvcheck_version)
    report['kvcheck'] = 'not run'
    if check.is_dir():
        chain = json.loads(check.with_name(check.name + '.chain_receipt.json').read_bytes())
        report['kvcheck'] = {'batch': check.name, 'chain_status': chain.get('status'),
                             'status': json.loads((check / 'worker_receipt.json').read_bytes()).get('status')
                             if chain.get('status') == 'CHAIN_TERMINAL' else None}
    same = (args.systems and len(args.systems) == 2 and args.r5_batch == args.r6_batch
            and args.r5_step == args.r6_step)
    report['r6_is_r5'] = bool(same)
    return report


def resolve_batch(args):
    if args.phase == 'kvcheck':
        return KVCHECK_BATCH % args.version
    if args.phase == 'k128':
        return K128_BATCH % args.version
    if args.phase == 'generate':
        return GENERATE_TEMPLATE % (args.system, args.checkpoint_step)
    raise SystemExit('unknown phase')


def controller(args):
    os.umask(0o077)
    batch = args.batch
    out = ROOT / batch
    receipt_path = out.with_name(out.name + '.chain_receipt.json')
    claim = out.with_name(out.name + '.controller_claim')
    if any(p.exists() or p.is_symlink() for p in (out, receipt_path, claim)):
        raise SystemExit('run or receipt identity exists; no replay')
    admitted, reasons = b01_worker.lease_admits()
    if not admitted:
        raise SystemExit('GPU or shared locks busy (%s); defer without acquiring' % reasons)
    before = l02_worker.lease_history()
    if b01_worker.used_identity(l02_worker.batch_records(before[1], batch)):
        raise SystemExit('batch identity exists; no replay')
    receipt = {'label': label(args.phase), 'batch': batch, 'phase': args.phase,
               'system': args.system if args.phase == 'generate' else '',
               'status': 'CONTROLLER_RESERVED', 'source_commit': args.source_commit}
    with claim.open('x', encoding='utf-8') as handle:
        handle.write(batch + '\n')
    write_new(receipt_path, receipt)
    command = [str(l02_worker.LEASE), 'run', '--holder', HOLDER, '--project', PROJECT,
               '--batch', batch, '--kind', 'gpu', '--max-minutes', str(args.max_minutes),
               '--unit', batch, '--hold-akg-lock', '--', '/usr/bin/timeout', '--signal=TERM',
               '--kill-after=10s', '%ds' % args.timeout_s, str(l02_worker.WORKER_PY_GPU), '-B',
               str(Path(__file__).resolve()), 'worker', '--phase', args.phase,
               '--source-commit', args.source_commit, '--system', args.system,
               '--version', str(args.version), '--panel-version', str(args.panel_version),
               '--kvcheck-version', str(args.kvcheck_version),
               '--checkpoint-batch', args.checkpoint_batch, '--checkpoint-step', str(args.checkpoint_step),
               '--probe-steps', str(args.probe_steps),
               '--request-timeout', str(args.request_timeout),
               '--startup-seconds', str(args.startup_seconds)]
    if args.grouped:
        command.append('--grouped')
    rc = None
    try:
        rc = subprocess.run(command).returncode
        release = stage2_worker.fresh_release(batch, before)
        worker_path = out / 'worker_receipt.json'
        complete = rc == 0 and release is not None and worker_path.is_file()
        refusals = None if complete else b01_worker.refused_request(
            batch, before, return_code=rc, release=release, ran=out.exists())
        if refusals:
            # The lease turned the request down before anything ran.
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            receipt.update(return_code=rc, status='LEASE_REFUSED_RELEASED', lease_refusals=refusals)
            write_new(receipt_path.with_name('%s.lease_refused-%s.json' % (batch, stamp)), receipt)
            receipt_path.unlink()
            claim.unlink()
            print('GPU or shared locks busy; the lease refused the request before acquisition',
                  file=sys.stderr, flush=True)
            return 75
        receipt.update(return_code=rc, release=release,
                       worker_receipt_sha256=l02_worker.sha256_file(worker_path) if worker_path.is_file() else None,
                       status='CHAIN_TERMINAL' if complete else 'CHAIN_FAILED_NO_REPLAY')
    except Exception as exc:
        receipt.update(return_code=rc if rc is not None else 4, error=type(exc).__name__,
                       reason=str(exc), status='CHAIN_FAILED_NO_REPLAY')
    l02_worker.write_receipt(receipt_path, receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return 0 if receipt['status'] == 'CHAIN_TERMINAL' else (receipt['return_code'] or 4)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('controller', 'worker', 'panel', 'preflight'):
        p = sub.add_parser(name)
        p.add_argument('--phase', default='generate', choices=PHASES)
        p.add_argument('--source-commit', required=True)
        p.add_argument('--system', default='r5', choices=SYSTEMS,
                       help='generate: which best checkpoint (r5 or r6)')
        p.add_argument('--version', type=int, default=1, help='batch identity version')
        p.add_argument('--panel-version', type=int, default=1, help='frozen F01 panel version')
        p.add_argument('--kvcheck-version', type=int, default=1, help='the decoder check version')
        # The checkpoints of the comparison: the R5 best and, when it is another one, the R6 best.
        p.add_argument('--checkpoint-batch', default='', help='kvcheck and generate: its training batch')
        p.add_argument('--checkpoint-step', type=int, default=0, help='kvcheck and generate: its step')
        p.add_argument('--r5-batch', default='r38-r5-b01-train-v8')
        p.add_argument('--r5-step', type=int, default=128)
        p.add_argument('--r6-batch', default='r38-r5-b01-train-v8',
                       help='preflight: the R6 best (the R5 candidate when no R6 arm replaced it)')
        p.add_argument('--r6-step', type=int, default=128)
        p.add_argument('--systems', default='r5,r6', help='preflight: the systems compared')
        p.add_argument('--probe-steps', type=int, default=12)
        p.add_argument('--request-timeout', type=int, default=600)
        p.add_argument('--startup-seconds', type=int, default=600)
        p.add_argument('--grouped', action='store_true',
                       help='dequantize expert banks once per call (needs the real-model check)')
        if name == 'controller':
            p.add_argument('--max-minutes', default='', help='lease minutes of this phase (a default per phase)')
            p.add_argument('--timeout-s', type=int, default=0, help='worker timeout in seconds (a default per phase)')
    args = parser.parse_args()
    if args.mode == 'panel':
        raise SystemExit(worker_panel(args))
    if args.mode == 'preflight':
        print(json.dumps(preflight(args), sort_keys=True))
        return
    if args.phase in ('kvcheck', 'generate') and not (args.checkpoint_batch and args.checkpoint_step):
        parser.error('--checkpoint-batch and --checkpoint-step name the checkpoint of this phase')
    args.systems = [word for word in args.systems.split(',') if word]
    args.batch = resolve_batch(args)
    if args.mode == 'controller':
        args.max_minutes = args.max_minutes or str(LEASES[args.phase][0])
        args.timeout_s = args.timeout_s or LEASES[args.phase][1]
        raise SystemExit(controller(args))
    try:
        raise SystemExit(worker(args))
    except SystemExit:
        raise
    except Exception:
        tb = traceback.format_exc()
        try:
            (ROOT / args.batch / 'worker_error.log').write_text(tb, encoding='utf-8')
        except OSError:
            pass
        print(tb, flush=True)
        raise SystemExit(4)


if __name__ == '__main__':
    main()
