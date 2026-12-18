"""R38-R8 P01: the reading of the runtime batch. CPU, standard library only.

Reads the terminal chain of `r38-r8-p01-runtime-vN` on the host and writes
`docs/research/r38-r8/results/P01/runtime.json` with the experience record: what the post-MoE
interface is, what the batch measured, and which mechanism it supports. A check that did not
pass is reported as such. Nothing here is a quality result: no reference text and no score is
read, and no trained module exists in this round to qualify on the interface.

  python -I -B scripts/r38_r8/p01/runtime_report.py [--version N] [--output DIR] [--code-commit SHA]
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parents[0]) not in sys.path:
    sys.path.insert(0, str(HERE.parents[0]))

import r8_common  # noqa: E402

NODE, PHASE = 'P01', 'runtime'
BATCHES = 'r38-r8-p01-runtime-v%d'
VERIFIED, FAILED = 'P01_INTERFACE_VERIFIED', 'P01_CHECKS_FAILED'
EXPERIMENT = 'r38-r8-p01-runtime-20261219'
TOLERANCE = 2e-4                            # the float32 tolerance of the arithmetic check
RULE = ('reuse the native K64 with a closable post-MoE interface; check the terminal norm, the closed state and '
        'the zero-weight state first, then a non-zero probe per module: prefill, token by token decode, logits on '
        'the same prefix, the first divergence, request reset and the cache; keep the existing tolerances '
        '(R8 README, the rule from P01 to P02)')
# the CPU steps before any lease: every one of them stayed on the host and is listed in the record
PREPARATION = (
    {'step': 'build', 'version': 1, 'outcome': 'the compiler ran out of its quota on the shared /tmp; the build '
     'directory now holds the intermediate files'},
    {'step': 'build', 'version': 2, 'outcome': 'compiled'},
    {'step': 'smoke', 'version': 1, 'outcome': 'the smoke parser lacked the server timeouts'},
    {'step': 'smoke', 'version': 2, 'outcome': 'the parser of the server reads a full argv; the model path came '
     'out as a positional argument'},
    {'step': 'build', 'version': 3, 'outcome': 'compiled'},
    {'step': 'smoke', 'version': 3, 'outcome': 'the callback answered false after a node it had only read; the '
     'scheduler stops the rest of the graph on that answer, and the traces had no directory'},
    {'step': 'build', 'version': 4, 'outcome': 'compiled; a run by hand over the five passes on the CPU then '
     'read: zero bitwise equal to the off pass, every probe reaching the logits'},
    {'step': 'build', 'version': 5, 'outcome': 'compiled; the probe scaled to about a tenth of the state'},
    {'step': 'smoke', 'version': 5, 'outcome': 'the arithmetic check looked for the traces at another path'},
    {'step': 'smoke', 'version': 6, 'outcome': 'the arithmetic check looked for the traces at another path'},
    {'step': 'smoke', 'version': 7, 'outcome': 'the pinned server and the sidecar on the CPU, a synthetic prompt: '
     'every check passed'},
    {'step': 'smoke', 'version': 8, 'outcome': 'the same, after the cache check took the statuses of R7'},
    {'step': 'smoke', 'version': 9, 'outcome': 'the batch read speed and memory; a repeat carried no timing'},
    {'step': 'smoke', 'version': 10, 'outcome': 'every check passed with speed and memory'},
    {'batch': 'r38-r8-p01-runtime-v1', 'outcome': 'terminal on the GPU with every check passed; the decode time of '
     'the pass without a hook measured the launch of the work, not the work (0.8 ms a step against 8.9 ms of the '
     'server); its token, bitwise, hook, arithmetic and cache readings stand, its speed does not'},
    {'step': 'smoke', 'version': 11, 'outcome': 'the wait for the device inside the timing'})
# what the batch shows for each mechanism of this round; a status is never better than what ran
SUPPORT = {
    'post_moe_additive': ('the form out = y + gate * up(rms(y - source)) at a block output, the correction of L01 '
                          'in its direct arm: a probe ran at block 15', 'PROBE_VERIFIED'),
    'low_rank_gate_and_bound': ('a rank-8 gate that reads the state, its bias -2 and its weights at zero, and the '
                                'bound of L01 at block 16 with the source block 14: a probe ran', 'PROBE_VERIFIED'),
    'extra_shared_visit': ('the shared arm of L01, one more visit of the shared expert of blocks 15 and 16: the '
                           'interface has no access to the weights of the block', 'NOT_IMPLEMENTED'),
    'retrieval_memory': ('a retrieved vector added at a block: the additive form with a second input; N02 released '
                         'no module to run', 'NOT_RUN'),
    'prefix_substitution': ('block outputs of prompt positions replaced by given values: a write of the same '
                            'tensors; B02 selected no cell', 'NOT_NEEDED'),
    'trained_weights': ('no module was trained for this interface in this round: a qualification binds a module, '
                        'its weights, the build and the arithmetic path', 'NONE_TO_QUALIFY')}


def compact(checks):
    """The checks without the traces and the per-pass accounting tables."""
    out = {}
    for name, item in checks.items():
        value = {key: item[key] for key in item if key not in ('traces', 'passes')}
        if 'traces' in item:
            gaps = [max(trace['gaps'].values()) for trace in item['traces']]
            value.update(traces=len(item['traces']), largest_gap=max(gaps) if gaps else None)
        if 'passes' in item:
            value['passes_with_mismatches'] = sorted(name for name, item in item['passes'].items()
                                                     if item['mismatches'])
        out[name] = value
    return out


TOKEN_IDENTICAL = 'KV_CACHE_TOKEN_IDENTICAL_ON_PANEL'


def fresh(source, receipt):
    """The fresh passes of every pass, from the receipt of the sidecar itself: the worker receipt
    keeps their status per pass but not the entries. A status that does not follow from the
    entries is a reading error, not a finding."""
    path = source / 'sidecar' / 'receipt.json'
    if r8_common.sha256_file(path) != receipt['sidecar']['receipt_sha256']:
        raise RuntimeError('the sidecar receipt of the batch does not match the worker receipt')
    entries = {item['name']: [entry for row in item['rows'] for entry in row.get('recompute', [])]
               for item in json.loads(path.read_bytes())['passes']}
    for item in receipt['analysis']['passes']:
        identical = bool(entries[item['name']]) and all(entry['argmax_equal'] for entry in entries[item['name']])
        if identical != (item['cache'] == TOKEN_IDENTICAL):
            raise RuntimeError('the cache status of %s does not follow from its fresh passes' % item['name'])
    return entries


def read(source, receipt):
    """The record of one terminal batch: identities, checks and the passes, without raw ids."""
    analysis = receipt['analysis']
    entries = fresh(source, receipt)
    rows = {row['name']: row for row in receipt['rows']}
    passes = []
    for item in analysis['passes']:
        passes.append({
            'name': item['name'], 'hooked': item['hooked'], 'zero': item['zero'], 'layers': item['layers'],
            'cache': item['cache'], 'seconds': item['seconds'], 'against_off': item['against_off'],
            'fresh_passes': len(entries[item['name']]),
            'fresh_argmax_equal': sum(entry['argmax_equal'] for entry in entries[item['name']]),
            'hook': {key: item['hook'][key] for key in ('calls', 'prefill_calls', 'decode_calls', 'prefill_tokens',
                                                        'decode_tokens', 'applied', 'applied_calls',
                                                        'readback_failures', 'guarded', 'rel_min', 'rel_max')},
            # only the keys of the summary: a raw token list never enters the record
            'rows': [dict({key: row[key] for key in ('name', 'finish', 'steps', 'prompt_tokens', 'ids_sha256',
                                                     'first_divergence', 'repeat_of', 'ids_equal', 'logits')
                           if key in row},
                          direction=rows[row['name']]['direction'], panel=rows[row['name']]['panel'])
                     for row in item['rows']]})
    server_rows = {}
    for name, row in receipt['server']['rows'].items():
        server_rows[name] = dict(row, direction=rows[name]['direction'], panel=rows[name]['panel'],
                                 prompt_tokens=rows[name]['start'])
    return {
        'status': receipt['status'], 'checks_failed': receipt['checks_failed'],
        'identity': {'model_sha256': receipt['identity'].get('model_sha256'),
                     'model_bytes': receipt['identity'].get('model_bytes'),
                     'binary_sha256': receipt['identity'].get('binary_sha256'),
                     'runtime_sha256': receipt['identity'].get('runtime_sha256'),
                     'protocol_sha256': receipt['server'].get('protocol_sha256'),
                     'sidecar_source_sha256': receipt['build']['source']['sha256'],
                     'sidecar_program_sha256': receipt['build']['program']['sha256'],
                     'compile_log_sha256': receipt['build']['compile_log_sha256'],
                     'probe_weights_sha256': receipt['weights_sha256'], 'panel_sha256': receipt['panel_sha256']},
        'profile': {'server_command': [str(item) for item in receipt['server']['command']],
                    'sidecar_arguments': receipt['sidecar']['arguments'],
                    'sidecar_context': receipt['sidecar']['context'], 'sidecar_model': receipt['sidecar']['model'],
                    'server_props': receipt['server']['props']},
        'rows': receipt['rows'], 'modules': receipt['modules'],
        'server': {'rows': server_rows, 'seconds': receipt['server']['seconds']},
        'passes': passes, 'logits_sha256': analysis['logits_sha256'], 'checks': compact(analysis['checks']),
        'registration': receipt['registration'], 'preparation': list(PREPARATION),
        'speed': analysis.get('speed'), 'memory': receipt.get('memory'),
        'support': {name: {'basis': basis, 'status': status} for name, (basis, status) in SUPPORT.items()},
        'seconds': {'batch': receipt['seconds'], 'sidecar': receipt['seconds_sidecar']}}


def measurements(record):
    """The numbers the findings quote: the first divergence and the logit change of every probe."""
    out = {}
    for item in record['passes']:
        if not item['hooked'] or item['zero']:
            continue
        out[item['name']] = {
            'rows': {row['name']: {'first_divergence': row['first_divergence'], 'steps': row['steps']}
                     for row in item['rows'] if 'repeat_of' not in row},
            'logit_change_max': {name: value['logits']['max_abs'] for name, value in item['against_off'].items()
                                 if name != '_all'},
            'terminal_norm_change_max': {name: value['norm']['max_abs'] for name, value in item['against_off'].items()
                                         if name != '_all' and value.get('norm')},
            'relative_correction': [item['hook']['rel_min'], item['hook']['rel_max']], 'cache': item['cache']}
    return out


def findings(record):
    checks, probes = record['checks'], measurements(record)
    failed = record['checks_failed']
    server = record['server']['rows']
    off = {row['name']: row for row in record['passes'][0]['rows'] if 'repeat_of' not in row}
    positive, negative = [], []
    if 'off_equals_server' not in failed:
        positive.append('the sidecar without a hook generated the token ids of the pinned server on all %d check '
                        'rows (token exact)' % len(server))
    else:
        negative.append('the sidecar without a hook did not reproduce the pinned server on rows %s'
                        % sorted(name for name, ok in checks['off_equals_server']['rows'].items() if not ok))
    if 'zero_equals_off' not in failed:
        positive.append('the hook with every weight read as zero left the logits bitwise equal to the pass without '
                        'a hook at every step of every row')
    else:
        negative.append('the zero-weight pass is not bitwise equal to the pass without a hook')
    if 'request_reset' not in failed:
        positive.append('a request that returned after another request in the same context reproduced its logits '
                        'bitwise in every pass (%d repeats)' % checks['request_reset']['repeats'])
    else:
        negative.append('a repeated request changed: %s' % checks['request_reset']['failed'])
    if 'hook_calls' not in failed and 'hook_write' not in failed:
        positive.append('the hook ran at every prefill chunk and at every decode step of every generation and '
                        'fresh pass, and every write read back (%d applications)' % sum(
                            item['hook']['applied'] for item in record['passes']))
    else:
        negative.append('the hook did not run where the passes say it should, or a write did not read back')
    if 'module_arithmetic' not in failed:
        positive.append('every dumped correction recomputed in float32 from the dumped tensors within %s (largest gap '
                        '%.3g over %d traces)' % (TOLERANCE, checks['module_arithmetic']['largest_gap'],
                                                  checks['module_arithmetic']['traces']))
    else:
        negative.append('a dumped correction does not match its recomputation')
    for name, probe in probes.items():
        reached = all(value > 0 for value in probe['logit_change_max'].values()) and \
            all(value > 0 for value in probe['terminal_norm_change_max'].values())
        if reached:
            first = {row: item['first_divergence'] for row, item in probe['rows'].items()}
            positive.append('%s: the correction changed the logits of every row on the same prefix (at most %.3g) '
                            'and the terminal norm (at most %.3g); the first diverging step is %s'
                            % (name, max(probe['logit_change_max'].values()),
                               max(probe['terminal_norm_change_max'].values()), first))
        else:
            negative.append('%s: the correction did not reach the logits or the terminal norm of some row' % name)
    cache = checks['cache_statuses_accepted']
    negative.append('the cached steps against a fresh pass over the same tokens: %s%s' % (
        ', '.join('%s %s' % (name, status.replace('KV_CACHE_', '').lower()) for name, status in cache['statuses'].items()),
        ('; hooked passes that read worse than the pass without a hook: %s' % cache['worse_than_off'])
        if cache['worse_than_off'] else '; no hooked pass reads worse than the pass without a hook'))
    negative.append('the sidecar computes the correction on the host in float32 and forces a sync at every hooked '
                    'block: it is an interface for measurement, not a delivery path; throughput was not measured '
                    'against the server')
    negative.append('the probes are weights of a registered seed, not trained modules: nothing here qualifies a '
                    'module for the native path')
    if failed:
        root = 'the interface did not pass its own checks: %s' % ', '.join(failed)
        action = 'repair the named check on the host CPU first (the smoke runs without a lease), then a new batch identity'
    else:
        root = ('the scheduler hands an observed node to the callback after it is computed and goes on when the '
                'callback says so: the same libraries, parameters and graph as the server give the server\'s '
                'arithmetic path when the hook is closed or has zero weights')
        action = ('P02 has no candidate to carry: the mechanisms of this round that reached a module are negative, '
                  'skipped or pending; a later candidate binds its module, weights, build and this sidecar by hash')
    return {'positive_findings': positive, 'negative_findings': negative, 'root_cause': root, 'next_action': action}


def experience_record(record, code_commit):
    found = findings(record)
    identity = record['identity']
    repeats = sum('repeat_of' in row for item in record['passes'] for row in item['rows'])
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': 'the native K64 takes a closable post-MoE correction that is the arithmetic path of the '
                      'server when closed and with zero weights, and that reaches the logits when open',
        'historical_basis': RULE,
        'code_commit': code_commit,
        'model_identity': 'K64 %s under the flex server %s with libraries %s; the sidecar is linked against them '
                          '(program %s)' % (identity['model_sha256'][:16], identity['binary_sha256'][:16],
                                             identity['runtime_sha256']['libllama.so.1.1.0'][:16],
                                             identity['sidecar_program_sha256'][:16]),
        'data_identity': 'the four check rows of the R7 development panel %s (prompts only, no reference) and a '
                         'synthetic prompt for the smoke' % identity['panel_sha256'],
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': 'none; the probe weights %s are of a registered seed' % identity['probe_weights_sha256'],
        'actual_generation': 'the pinned server %d rows; the sidecar %d passes over the same rows (%d repeats) '
                             'and %d fresh passes over the same tokens' % (
                                 len(record['server']['rows']), len(record['passes']), repeats,
                                 sum(item['fresh_passes'] for item in record['passes'])),
        'positive_findings': found['positive_findings'] or ['checks not passed: %s' % record['checks_failed']],
        'negative_findings': found['negative_findings'] + (['checks not passed: %s' % record['checks_failed']]
                                                           if record['checks_failed'] else []),
        'root_cause': found['root_cause'],
        'remaining_uncertainty': 'four rows of at most %d steps on one build: another batch shape, another device '
                                 'or a trained module has its own arithmetic path to qualify; the cache is read '
                                 'through the statuses of R5, not bitwise' % max(row['generation_cap'] for row in record['rows']),
        'resource_usage': 'one lease of %.0f s (%.0f s in the sidecar, %.0f s in the server); the preparation ran '
                          'on the CPU without a lease' % (record['seconds']['batch'], record['seconds']['sidecar'],
                                                          record['server']['seconds']),
        'reuse_value': 'a sidecar that reproduces the pinned server can carry any block-output correction with '
                       'its weights file; the smoke proves a change without a lease',
        'next_action': found['next_action'],
        'scope': 'R38_R8_RUNTIME_INTERFACE_NOT_A_QUALITY_RESULT'}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--version', type=int, default=1)
    parser.add_argument('--output', default=str(r8_common.RESULTS / NODE))
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    source, receipt = r8_common.terminal(BATCHES % args.version)
    record = read(source, receipt)
    record.update(schema='R38-R8-P01-RUNTIME-v1', node=NODE, batch=BATCHES % args.version,
                  written_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                  code_commit=args.code_commit, chain_source_commit=receipt['source_commit'],
                  measurements=measurements(record), findings=findings(record), promotion_eligible=False)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'runtime.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(record, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    r8_common.write_experience(out / 'experience' / (EXPERIMENT + '.yaml'), experience_record(record, args.code_commit))
    print(json.dumps({'status': record['status'], 'checks_failed': record['checks_failed']}, indent=1))
    return 0 if not record['checks_failed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
