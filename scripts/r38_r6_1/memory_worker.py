"""R38-R6.1 N01/N02 run entry: frozen memory transfer and source-aware gates.

The controller is torch-free. CPU preflight authenticates the historical memory, addresses,
checkpoint and development panel. The GPU check compares full-prefix and cached decoding on
real rows before any generation. N01 runs four matched arms on all development rows; N02
runs the five source/gate arms only on the fixed 32-row screening subset.
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
R5 = HERE.parent / 'r38_r5' / 'b01'
for _p in (HERE, HERE.parent / 'r38_r6' / 'f01', HERE.parent / 'r38_r6' / 'b01', R5,
           HERE.parent / 'r38_r4' / 'm02' / 'w1_memory'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import b01_worker
import dev_panel
import eval_worker
import l02_worker
import memory_policy
import moe_worker  # selects the R6.1 grouped-MoE report in this process only
import stage2_worker

NGRAM = ROOT / 'r38-r4-m02-memory-v1-01/worker/NGRAM/12.pt'
NGRAM_SHA256 = 'baddfb046226941e19281a12c470803797920c187e7bb61abef251578d784313'
INDEX = ROOT / 'r38-r4-m02-memory-v1-01/worker/hierarchical-index.json'
INDEX_SHA256 = 'cc1eb078926021fcc2c54b0cd42776af9b982a3d3501a5920813e61fe9414509'
MEMORY_MODULE_SHA256 = 'e718c14593558dfb145689f4846043111401ffd270263642e572f09f949f3b0a'
CHECK_BATCH = 'r38-r6-1-memory-check-v%d'
OFF_CHECK_BATCH = 'r38-r6-1-memory-off-check-v%d'
GENERATE_BATCH = {'n01': 'r38-r6-1-n01-generate-v%d', 'n02': 'r38-r6-1-n02-generate-v%d',
                  'n03': 'r38-r6-1-n03-generate-v%d'}
CHECK_STEPS = 24
ACCEPTED = ('KV_CACHE_TOKEN_IDENTICAL_ON_PANEL', 'KV_CACHE_DIVERGES_ONLY_AT_TOP2_TIES')
HOLDER, PROJECT = stage2_worker.HOLDER, stage2_worker.PROJECT
SCOPE = 'R38_R6_1_DEVELOPMENT_ONLY_NOT_INDEPENDENT_QUALITY'
N01_ARMS = ('N0', 'N1', 'N2', 'N3')
N02_ARMS = ('N0', 'N1', 'N2', 'N3', 'N4')
N03_ARMS = ('N0', 'N1')
ARM_NAMES = {'N0': 'memory_off', 'N1': 'existing_prompt_memory', 'N2': 'source_span_memory',
             'N3': 'source_span_direction_gate', 'N4': 'source_span_direction_confidence_gate'}
write_new = stage2_worker.write_new


def load_panel(version):
    out = ROOT / (dev_panel.PANEL_BATCH % version)
    preflight = json.loads((out / 'preflight.json').read_bytes())
    if preflight['status'] != dev_panel.PANEL_STATUS:
        raise RuntimeError('R6.1 panel preflight not passed')
    if l02_worker.sha256_file(out / 'panel.json') != preflight['panel_sha256']:
        raise RuntimeError('R6.1 panel drift')
    for name, expected in preflight['source_hashes'].items():
        if l02_worker.sha256_file(HERE / name) != expected:
            raise RuntimeError('R6.1 panel source drift: ' + name)
    panel = json.loads((out / 'panel.json').read_bytes())
    dev_panel.validate(panel['rows'])
    return panel, preflight


def load_index():
    """The NGRAM tag/count index from the exact historical fit rows.

    The saved HIER index has different orders and cannot be reused as NGRAM evidence. The
    historical M02 panel names its twelve training rows by token hash. Mapping those hashes
    to the already authenticated R5 ALT110 rows avoids the R3 one-time ticket. Rebuilding
    HIER first and requiring exact equality proves that the rows and procedure are the same.
    """
    if l02_worker.sha256_file(INDEX) != INDEX_SHA256:
        raise RuntimeError('historical memory index drift')
    raw = json.loads(INDEX.read_bytes())
    historical = [{int(k): {int(t): int(n) for t, n in value.items()} for k, value in part.items()}
                  for part in raw['slots']]
    if tuple(raw['orders']) != (1, 1, 2, 3):
        raise RuntimeError('the historical index is not the expected HIER index')
    m02_panel = json.loads((INDEX.parent / 'panel.json').read_bytes())
    r5_panel, _ = b01_worker.load_panel()
    unique = {}
    for row in r5_panel['rows']['train']:
        unique.setdefault(row['token_record_sha256'], row)
    train = []
    for meta in m02_panel['train']:
        row = unique.get(meta['token_record_sha256'])
        if row is None or row['direction'] != meta['direction']:
            raise RuntimeError('an M02 training row is not in the authenticated ALT110 panel')
        train.append(row)
    if len(train) != 12 or len({row['token_record_sha256'] for row in train}) != 12:
        raise RuntimeError('the M02 training set is not twelve distinct rows')
    rebuilt, _ = memory_policy.coverage.fit_index(train, (1, 1, 2, 3), memory_policy.SEED)
    if rebuilt != historical:
        raise RuntimeError('the reconstructed HIER index does not match the historical file')
    ngram, exact = memory_policy.coverage.fit_index(train, memory_policy.ORDERS, memory_policy.SEED)
    evidence = {'train_rows': len(train), 'hier_rebuild_exact': True,
                'source': 'M02 panel token hashes mapped to the authenticated R5 ALT110 rows',
                'orders': list(memory_policy.ORDERS),
                'occupied_slots': [len(part) for part in ngram],
                'distinct_keys': [len(part) for part in exact]}
    return ngram, evidence


def load_memory(device='cpu'):
    """The unchanged R4 NGRAM weights and module, checked by hash and strict state load."""
    import torch
    from memory import Memory
    module_path = R5.parents[1] / 'r38_r4' / 'm02' / 'w1_memory' / 'memory.py'
    if l02_worker.sha256_file(module_path) != MEMORY_MODULE_SHA256:
        raise RuntimeError('historical Memory module drift')
    if l02_worker.sha256_file(NGRAM) != NGRAM_SHA256:
        raise RuntimeError('historical NGRAM checkpoint drift')
    checkpoint = stage2_worker.torch_load(NGRAM)
    if checkpoint['step'] != 12:
        raise RuntimeError('historical NGRAM step is not 12')
    memory = Memory(seed=memory_policy.SEED)
    memory.load_state_dict(checkpoint['model'], strict=True)
    memory = memory.to(device).eval().requires_grad_(False)
    return memory


def source_features(rows, slots):
    return {row['token_record_sha256']: memory_policy.source_features(
        row['ids'], row['source_span'], slots) for row in rows}


def arm_config(arm, experiment):
    """(adapter?, memory arm or None) in the fixed notation of the task."""
    if experiment == 'n01':
        if arm not in N01_ARMS:
            raise ValueError('not an N01 arm')
        return arm in ('N1', 'N3'), (None if arm in ('N0', 'N1') else 'prompt')
    if experiment == 'n03':
        if arm not in N03_ARMS:
            raise ValueError('not an N03 arm')
        return True, (None if arm == 'N0' else 'lexical_hint')
    if experiment == 'n02':
        if arm not in N02_ARMS:
            raise ValueError('not an N02 arm')
        # Every N02 arm, including memory OFF, uses the one recovered frozen start.
        return True, (None if arm == 'N0' else memory_policy.ARMS[int(arm[1]) - 1])
    raise ValueError('unknown experiment')


def decisions(rows, features, arm, experiment):
    """Per-row runtime decisions, computed before generation and recorded with the result."""
    result = {}
    for row in rows:
        key = row['token_record_sha256']
        if arm is None:
            result[key] = {'enabled': False, 'reason': 'memory_off', 'mode': 'off',
                           'source_features': None}
            continue
        config = memory_policy.config(arm, row['direction'], features[key] if arm != 'prompt' else None)
        result[key] = dict(config, span=row['source_span'])
    return result


def residual_for(memory, arm, row, decision):
    import memory_runtime
    if arm is None:
        return None
    if arm == 'prompt':
        return memory_runtime.MemoryResidual(memory, mode='prompt')
    return memory_runtime.MemoryResidual(memory, mode='source', span=row['source_span'],
                                         enabled=decision['enabled'])


def residual_for_rows(memory, arm, rows, row_decisions):
    import memory_runtime
    if arm is None:
        return None
    if arm == 'prompt':
        return memory_runtime.MemoryResidual(memory, mode='prompt')
    configs = {row['token_record_sha256']: {
        'span': row['source_span'], 'enabled': row_decisions[row['token_record_sha256']]['enabled'],
        'reason': row_decisions[row['token_record_sha256']]['reason']} for row in rows}
    return memory_runtime.MemoryResidual(memory, mode='source', row_configs=configs)


def preflight(args):
    """CPU-only: real assets, start checkpoint, source spans and historical address equality."""
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    from memory import addresses
    panel, panel_report = load_panel(args.panel_version)
    memory = load_memory('cpu')
    slots, index_evidence = load_index()
    rows = panel['rows']
    for row in rows[:8]:
        expected, _ = addresses(row['ids'], [0] * len(row['ids']), seed=memory_policy.SEED)
        actual, _ = memory_policy.prompt_addresses(row['ids'])
        if actual != expected:
            raise RuntimeError('memory address mismatch on a real prompt')
    # OFF is exact in the frozen module itself; this is not a quality experiment.
    ids = rows[0]['ids'][:4]
    index = torch.tensor(memory_policy.prompt_addresses(ids)[0]).unsqueeze(0)
    hidden = torch.randn(1, len(ids), 2048)
    if not torch.equal(memory(hidden, index, mode='off'), hidden):
        raise RuntimeError('Memory OFF is not exact')
    state, start = eval_worker.load_checkpoint(args.start_batch, args.start_step)
    features = source_features(rows, slots)
    by_direction = {}
    for direction in dev_panel.DIRECTIONS:
        subset = [row for row in rows if row['direction'] == direction]
        by_direction[direction] = {
            'rows': len(subset),
            'source_coverage_mean': sum(features[r['token_record_sha256']]['source_ngram_coverage']
                                        for r in subset) / len(subset),
            'rows_with_safe_match': sum(features[r['token_record_sha256']]['safe_positions'] > 0 for r in subset),
            'confidence_pass_n02_screen': sum(
                memory_policy.confidence_passes(features[r['token_record_sha256']])
                for r in subset if r['screen'])}
    parameters = sum(p.numel() for p in memory.parameters())
    if parameters != 3147776:
        raise RuntimeError('historical NGRAM parameter count changed')
    return {'status': 'R38_R6_1_MEMORY_PREFLIGHT_PASS', 'source_commit': args.source_commit,
            'panel_sha256': panel_report['panel_sha256'],
            'start_checkpoint': {k: start[k] for k in ('batch', 'step', 'sha256', 'source_commit')},
            'memory': {'batch': 'r38-r4-m02-memory-v1-01', 'checkpoint_sha256': NGRAM_SHA256,
                       'index_sha256': INDEX_SHA256, 'module_sha256': MEMORY_MODULE_SHA256,
                       'parameters': parameters, 'seed': memory_policy.SEED, 'step': 12,
                       'off_exact': True, 'address_equality_real_prompts': 8},
            'source_features': by_direction, 'ngram_index': index_evidence,
            'screen_rows': sum(row['screen'] for row in rows),
            'gate_thresholds': {'coverage': memory_policy.MIN_COVERAGE,
                                'confidence': memory_policy.MIN_CONFIDENCE,
                                'longest_match': memory_policy.MIN_LONGEST_MATCH,
                                'support_ge2_positions': memory_policy.MIN_SUPPORT2_POSITIONS,
                                'max_ambiguity': memory_policy.MAX_AMBIGUITY},
            'optimizer_updates': 0, 'generation_requests': 0, 'scope': SCOPE}


def model_extras():
    import fast_moe
    from i60_gguf_linear import decode
    return decode, lambda mlp, value: fast_moe.grouped_moe(mlp, value, decode)


def full_greedy(model, row, adapter, residual, decode, experts):
    import memory_runtime
    new = []
    ids = list(row['ids'])
    for _ in range(row['generation_cap']):
        logits = memory_runtime.full_prefix_logits(
            model, ids + new, adapter, b01_worker.LAYERS,
            None if residual is None else type(residual)(residual.memory, mode=residual.mode,
                                                         span=residual.span, enabled=residual.enabled),
            decode=decode, theta=__import__('kv_generate').ROPE_THETA, experts=experts,
            prompt_tokens=len(ids))
        token = int(logits.argmax(-1))
        new.append(token)
        if token == b01_worker.EOS:
            break
    return new


def check_rows(rows):
    chosen = []
    for direction in dev_panel.DIRECTIONS:
        subset = sorted((row for row in rows if row['direction'] == direction),
                        key=lambda row: (row['start'], row['group']))
        for row in (subset[0], subset[-1]):
            chosen.append(dict(row, generation_cap=CHECK_STEPS))
    return chosen


def check_configurations(scope, zero, recovered):
    """Full memory validation, or only the ordinary decoder used by N03 prompt hints."""
    configurations = [('off_base', None, None), ('zero_adapter', zero, None),
                      ('off_recovered', recovered, None),
                      ('prompt_base', None, 'prompt'), ('prompt_recovered', recovered, 'prompt'),
                      ('source_base', None, 'source'), ('source_recovered', recovered, 'source')]
    return configurations[:3] if scope == 'off' else configurations


def check_status(scope, passed):
    if scope == 'off':
        return 'MEMORY_OFF_KV_CHECK_PASS' if passed else 'MEMORY_OFF_KV_CHECK_FAILED'
    return 'MEMORY_KV_CHECK_PASS' if passed else 'MEMORY_KV_CHECK_FAILED'


def off_report_pass(report):
    """Off-only evidence, never a filtered pass of a failed full source-memory check."""
    return (report.get('check_scope') == 'off' and report.get('zero_adapter_equals_base') is True
            and report.get('configurations') == ['off_base', 'zero_adapter', 'off_recovered']
            and len(report.get('reports', [])) == 12
            and all(r['configuration'] in report['configurations'] and r['status'] in ACCEPTED
                    for r in report['reports']))


def worker_check(args, out):
    """GPU: full-prefix and cached outputs on real rows, for every runtime path used later."""
    import torch
    import kv_generate
    import memory_runtime
    panel, panel_report = load_panel(args.panel_version)
    state, start = eval_worker.load_checkpoint(args.start_batch, args.start_step)
    recovered = eval_worker.loaded_adapter(state)
    zero = b01_worker.new_adapter('cuda').eval().requires_grad_(False)
    memory = load_memory('cuda')
    model = stage2_worker.build_model(args.grouped)
    decode, experts = model_extras()
    rows = check_rows(panel['rows'])

    def check():
        stage2_worker.guard(args.batch)()

    reports, baseline_ids = [], {}
    configurations = check_configurations(args.check_scope, zero, recovered)
    for name, adapter, arm in configurations:
        for index, row in enumerate(rows):
            decision = {'enabled': True, 'reason': 'real_row_config_check'} if arm else {
                'enabled': False, 'reason': 'memory_off'}
            residual = residual_for(memory, arm, row, decision)
            decoder_residual = (residual_for_rows(memory, arm, [row],
                                                  {row['token_record_sha256']: decision})
                                if arm == 'source' else residual)
            reference_ids = full_greedy(model['model'], row, adapter, residual, decode, experts)
            if name == 'off_base':
                baseline_ids[index] = reference_ids
            if name == 'zero_adapter' and reference_ids != baseline_ids[index]:
                raise RuntimeError('zero-initialized R5 Adapter is not BASE on row %d' % index)
            reference = {name: {row['token_record_sha256']: kv_generate.digest_ids(reference_ids)}}
            decoder = memory_runtime.decoder_factory(
                model['model'], b01_worker.LAYERS, decoder_residual, decode=decode)

            def full_logits(candidate, ids):
                fresh = residual_for(memory, arm, row, decision)
                return memory_runtime.full_prefix_logits(
                    model['model'], ids, candidate, b01_worker.LAYERS, fresh,
                    decode=decode, theta=kv_generate.ROPE_THETA, experts=experts,
                    prompt_tokens=len(row['ids']))

            report = kv_generate.validate_decoder(
                decoder, [row], reference, adapters={name: adapter}, full_logits=full_logits,
                eos=b01_worker.EOS, check=check, probe={name: [0]}, probe_steps=4)
            reports.append({'configuration': name, 'row': index, 'direction': row['direction'],
                            'group': row['group'], 'status': report['status'], 'arms': report['arms'],
                            'divergences': report['divergences'],
                            'logit_probes': report['logit_probes'],
                            'max_abs_logit_diff': max((p['max_abs_logit_diff'] for p in report['logit_probes']),
                                                      default=None)})
            print(json.dumps({'memory_check': name, 'row': index, 'status': report['status']}), flush=True)
    passed = all(r['status'] in ACCEPTED for r in reports)
    status = check_status(args.check_scope, passed)
    report = {'status': status, 'batch': args.batch, 'source_commit': args.source_commit,
              'check_scope': args.check_scope,
              'panel_sha256': panel_report['panel_sha256'], 'start_checkpoint': start,
              'ngram_sha256': NGRAM_SHA256, 'kv_generate_sha256': l02_worker.sha256_file(R5 / 'kv_generate.py'),
              'check_steps': CHECK_STEPS, 'configurations': [c[0] for c in configurations],
              'zero_adapter_equals_base': True, 'reports': reports, 'promotion_eligible': False}
    write_new(out / 'memory-check.json', report)
    receipt = {'batch': args.batch, 'phase': 'check', 'source_commit': args.source_commit,
               'status': status, 'check_scope': args.check_scope,
               'panel_sha256': panel_report['panel_sha256'],
               'memory_check_sha256': l02_worker.sha256_file(out / 'memory-check.json'),
               'start_checkpoint_sha256': start['sha256'], 'ngram_sha256': NGRAM_SHA256,
               'kv_generate_sha256': report['kv_generate_sha256'],
               'rows': len(reports),
               'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                          'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
               'promotion_eligible': False}
    write_new(out / 'worker_receipt.json', receipt)
    if not passed:
        raise RuntimeError('memory cached decoder is not qualified on the real rows')
    return receipt


def validated_check(version, panel_sha256, start_sha256):
    source = ROOT / (CHECK_BATCH % version)
    chain = json.loads(source.with_name(source.name + '.chain_receipt.json').read_bytes())
    receipt = json.loads((source / 'worker_receipt.json').read_bytes())
    report = json.loads((source / 'memory-check.json').read_bytes())
    if (chain.get('status') != 'CHAIN_TERMINAL' or receipt['status'] != 'MEMORY_KV_CHECK_PASS'
            or receipt['memory_check_sha256'] != l02_worker.sha256_file(source / 'memory-check.json')
            or report['panel_sha256'] != panel_sha256 or report['start_checkpoint']['sha256'] != start_sha256
            or report['kv_generate_sha256'] != l02_worker.sha256_file(R5 / 'kv_generate.py')):
        raise RuntimeError('the memory runtime check does not cover this panel, start and code')
    return {'batch': source.name, 'receipt_sha256': chain['worker_receipt_sha256'],
            'status': receipt['status']}


def validated_off_check(version, panel_sha256, start_sha256):
    """Terminal off-only evidence for N03, which uses no N-gram residual."""
    source = ROOT / (OFF_CHECK_BATCH % version)
    chain = json.loads(source.with_name(source.name + '.chain_receipt.json').read_bytes())
    receipt = json.loads((source / 'worker_receipt.json').read_bytes())
    report = json.loads((source / 'memory-check.json').read_bytes())
    if (chain.get('status') != 'CHAIN_TERMINAL' or receipt['status'] != 'MEMORY_OFF_KV_CHECK_PASS'
            or receipt['memory_check_sha256'] != l02_worker.sha256_file(source / 'memory-check.json')
            or report['panel_sha256'] != panel_sha256 or report['start_checkpoint']['sha256'] != start_sha256
            or report['kv_generate_sha256'] != l02_worker.sha256_file(R5 / 'kv_generate.py')
            or not off_report_pass(report)):
        raise RuntimeError('the ordinary decoder check does not cover this panel, start and code')
    return {'batch': source.name, 'receipt_sha256': chain['worker_receipt_sha256'],
            'status': receipt['status'], 'check_scope': 'off'}


def summarize_generation(records):
    tokens = sum(r['generated_tokens'] for r in records)
    seconds = sum(r['elapsed_seconds'] for r in records)
    return {'rows': len(records), 'eos': sum(r['eos'] for r in records),
            'capped': sum(r['capped'] for r in records),
            'chrfpp_mean': sum(r['chrfpp'] for r in records) / len(records),
            'digit_errors': sum(r['digit_multiset_diff'] > 0 for r in records),
            'generated_tokens': tokens, 'seconds': seconds,
            'generation_tokens_per_second': tokens / seconds if seconds else None,
            'memory_positions': sum((r.get('decoder_stats') or {}).get('memory_residual_positions', 0)
                                    for r in records)}


def worker_generate(args, out):
    """GPU: real free generation of N01 or N02, with the same frozen start for every arm."""
    import torch
    import b01_driver
    import memory_runtime
    panel, panel_report = load_panel(args.panel_version)
    state, start = eval_worker.load_checkpoint(args.start_batch, args.start_step)
    recovered = eval_worker.loaded_adapter(state)
    memory = load_memory('cuda')
    slots, _ = load_index()
    model = stage2_worker.build_model(args.grouped)
    score = b01_worker.score_factory(b01_worker.load_tokenizer(b01_worker.load_panel()[1]))
    check_pass = validated_check(args.check_version, panel_report['panel_sha256'], start['sha256'])

    def check():
        stage2_worker.guard(args.batch)()

    rows = panel['rows'] if args.experiment == 'n01' else [row for row in panel['rows'] if row['screen']]
    features = source_features(rows, slots)
    arms = N01_ARMS if args.experiment == 'n01' else N02_ARMS
    summary, all_decisions = {}, {}
    for arm_name in arms:
        use_adapter, memory_arm = arm_config(arm_name, args.experiment)
        adapter = recovered if use_adapter else None
        row_decisions = decisions(rows, features, memory_arm, args.experiment)
        all_decisions[arm_name] = row_decisions
        residual = residual_for_rows(memory, memory_arm, rows, row_decisions)
        decoder = memory_runtime.decoder_factory(model['model'], b01_worker.LAYERS, residual)
        started = time.monotonic()
        records = b01_driver.generate_panel(
            rows, adapter, model['hidden'], model['logits'], score, check=check,
            frozen_identity=model['frozen_identity'], eos=b01_worker.EOS, device='cuda',
            target=out / arm_name, name=arm_name, cache=decoder)
        summary[arm_name] = dict(summarize_generation(records), seconds=time.monotonic() - started,
                                 arm_meaning=ARM_NAMES[arm_name] if args.experiment == 'n02'
                                 else {'N0': 'K64_BASE', 'N1': 'RECOVERED_K64',
                                       'N2': 'K64_BASE_PLUS_EXISTING_NGRAM',
                                       'N3': 'RECOVERED_K64_PLUS_EXISTING_NGRAM'}[arm_name],
                                 enabled_rows=sum(d['enabled'] for d in row_decisions.values()))
    write_new(out / 'decisions.json', {'experiment': args.experiment, 'arms': all_decisions})
    receipt = {
        'batch': args.batch, 'phase': 'generate', 'experiment': args.experiment,
        'source_commit': args.source_commit, 'model_sha256': l02_worker.MODEL_SHA256,
        'panel_sha256': panel_report['panel_sha256'], 'start_checkpoint': start,
        'ngram_sha256': NGRAM_SHA256, 'memory_index_sha256': INDEX_SHA256,
        'runtime_check': check_pass, 'rows': len(rows), 'arms': summary,
        'decisions_sha256': l02_worker.sha256_file(out / 'decisions.json'),
        'decoder': 'kv_cache_memory', 'kv_generate_sha256': l02_worker.sha256_file(R5 / 'kv_generate.py'),
        'grouped_experts': args.grouped, 'scope': SCOPE,
        'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                   'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
        'promotion_eligible': False}
    write_new(out / 'worker_receipt.json', receipt)
    return receipt


def worker(args):
    os.umask(0o077)
    l02_worker.assert_pins()
    out = ROOT / args.batch
    out.mkdir(mode=0o700, exist_ok=False)
    try:
        if args.phase == 'check':
            receipt = worker_check(args, out)
        elif args.experiment == 'n03':
            import lexical_worker
            receipt = lexical_worker.worker_n03_generate(args, out)
        else:
            receipt = worker_generate(args, out)
    except Exception:
        (out / 'worker_error.log').write_text(traceback.format_exc(), encoding='utf-8')
        raise
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return 0


def resolve_batch(args):
    if args.phase == 'check':
        template = OFF_CHECK_BATCH if getattr(args, 'check_scope', 'full') == 'off' else CHECK_BATCH
        return template % args.version
    return GENERATE_BATCH[args.experiment] % args.version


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
    receipt = {'label': 'MT_PRUNING_R38_R6_1_' + args.experiment.upper(),
               'batch': batch, 'phase': args.phase, 'status': 'CONTROLLER_RESERVED',
               'source_commit': args.source_commit}
    with claim.open('x', encoding='utf-8') as handle:
        handle.write(batch + '\n')
    write_new(receipt_path, receipt)
    command = [str(l02_worker.LEASE), 'run', '--holder', HOLDER, '--project', PROJECT,
               '--batch', batch, '--kind', 'gpu', '--max-minutes', str(args.max_minutes),
               '--unit', batch, '--hold-akg-lock', '--', '/usr/bin/timeout', '--signal=TERM',
               '--kill-after=10s', '%ds' % args.timeout_s, str(l02_worker.WORKER_PY_GPU), '-B',
               str(Path(__file__).resolve()), 'worker', '--phase', args.phase,
               '--experiment', args.experiment, '--source-commit', args.source_commit,
               '--check-scope', args.check_scope,
               '--version', str(args.version), '--panel-version', str(args.panel_version),
               '--check-version', str(args.check_version),
               '--start-batch', args.start_batch, '--start-step', str(args.start_step)]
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
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            receipt.update(return_code=rc, status='LEASE_REFUSED_RELEASED', lease_refusals=refusals)
            write_new(receipt_path.with_name('%s.lease_refused-%s.json' % (batch, stamp)), receipt)
            receipt_path.unlink()
            claim.unlink()
            print('GPU or shared locks busy; the lease refused before acquisition', file=sys.stderr, flush=True)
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
    for name in ('preflight', 'controller', 'worker'):
        p = sub.add_parser(name)
        p.add_argument('--phase', default='generate', choices=('check', 'generate'))
        p.add_argument('--check-scope', default='full', choices=('full', 'off'))
        p.add_argument('--experiment', default='n01', choices=('n01', 'n02', 'n03'))
        p.add_argument('--source-commit', required=True)
        p.add_argument('--version', type=int, default=1)
        p.add_argument('--panel-version', type=int, default=1)
        p.add_argument('--check-version', type=int, default=1)
        p.add_argument('--n03-version', type=int, default=1)
        p.add_argument('--start-batch', default='r38-r5-b01-train-v8')
        p.add_argument('--start-step', type=int, default=128)
        p.add_argument('--grouped', action='store_true')
        if name == 'controller':
            p.add_argument('--max-minutes', type=int, default=175)
            p.add_argument('--timeout-s', type=int, default=10200)
    args = parser.parse_args()
    if args.mode == 'preflight':
        print(json.dumps(preflight(args), sort_keys=True))
        return
    args.batch = resolve_batch(args)
    if args.mode == 'controller':
        raise SystemExit(controller(args))
    try:
        raise SystemExit(worker(args))
    except SystemExit:
        raise
    except Exception:
        print(traceback.format_exc(), flush=True)
        raise SystemExit(4)


if __name__ == '__main__':
    main()
