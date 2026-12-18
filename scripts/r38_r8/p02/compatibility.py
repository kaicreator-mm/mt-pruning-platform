"""R38-R8 P02: the native path read per module. CPU, standard library only.

P02 reads the terminal chain of the P01 batch after P01 is terminal. For every module the
sidecar carried it lists the native control (the pass without a hook and the pinned server), the
difference on the same prefix, the measured speed and memory, and what was covered. No trained
candidate reached P02 in this round: the weights are a registered probe, so nothing is
qualified. A module the interface does not implement is listed as such, never as passed.

  python -I -B scripts/r38_r8/p02/compatibility.py [--version N] [--results DIR] [--output DIR] [--code-commit SHA]
"""
import argparse
import datetime
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[0], HERE.parents[0] / 'p01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r8_common  # noqa: E402

_spec = importlib.util.spec_from_file_location('_r8_p01_report_for_p02', str(HERE.parents[0] / 'p01' / 'runtime_report.py'))
runtime = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runtime)

NODE = 'P02'
MEASURED, BLOCKED = 'P02_INTERFACE_MEASURED_NO_CANDIDATE_QUALIFIED', 'P02_BLOCKED_BY_P01'
EXPERIMENT = 'r38-r8-p02-compatibility-20261219'
RULE = ('small real probes and non-zero weights verify prefill, incremental decode, logical KV slots and request '
        'isolation; every module is listed as covered or not implemented; a candidate that was not covered on the '
        'native path is not qualified (task-dag P02)')
# what the batch exercised for a stateless block-output correction, and what it did not
ASPECTS = ('prefill', 'incremental_decode', 'request_isolation', 'logical_kv_slot', 'trained_weights')
ASPECT_TEXT = {
    'prefill': 'the hook ran at every prefill chunk and the arithmetic of a dumped position was recomputed',
    'incremental_decode': 'the hook ran at every decode step; the cached steps stay in the statuses R7 admits',
    'request_isolation': 'a request that returned after another request reproduced its logits bitwise',
    'logical_kv_slot': 'not implemented: the correction holds no state, so no logical slot was given to it; a '
                       'module with memory needs its own design and its own check'}


def covered(record, hooked):
    """What the batch covered for the hooked passes, read from the checks of P01."""
    checks = record['checks']
    passed = {name: value['ok'] for name, value in checks.items()}
    return {
        'prefill': 'COVERED' if passed['hook_calls'] and passed['module_arithmetic'] else 'NOT_COVERED',
        'incremental_decode': 'COVERED' if passed['hook_calls'] and passed['cache_statuses_accepted'] else 'NOT_COVERED',
        'request_isolation': 'COVERED' if passed['request_reset'] else 'NOT_COVERED',
        'logical_kv_slot': 'NOT_IMPLEMENTED',
        'trained_weights': 'NONE: no trained module reached P02 in this round'}


def ratio(value, base):
    return value / base if value is not None and base else None


def modules(record):
    """Every hooked pass with its control, its difference on the same prefix, its speed and memory."""
    speed = record['speed']
    off, server = speed['off'], speed['server']
    memory = record['memory'] or {}
    out = {}
    for item in record['passes']:
        if not item['hooked']:
            continue
        name, own = item['name'], speed[item['name']]
        against = {row: value for row, value in item['against_off'].items() if row != '_all'}
        out[name] = {
            'kind': 'zero' if item['zero'] else 'probe', 'layers': item['layers'],
            'native_control': 'the pass without a hook, token-exact with the pinned server on %d rows'
                              % len(record['server']['rows']) if record['checks']['off_equals_server']['ok']
                              else 'NOT_ESTABLISHED: the pass without a hook differs from the server',
            'same_prefix': {row: {'logits_bitwise': value['logits']['bitwise'], 'logit_change_max': value['logits']['max_abs'],
                                  'terminal_norm_change_max': (value.get('norm') or {}).get('max_abs')}
                            for row, value in against.items()},
            'first_divergence': {row['name']: row['first_divergence'] for row in item['rows'] if 'repeat_of' not in row},
            'relative_correction': [item['hook']['rel_min'], item['hook']['rel_max']],
            'cache': item['cache'],
            'speed': {'prefill_ms_mean': own['prefill_ms_mean'], 'decode_ms_per_step_mean': own['decode_ms_per_step_mean'],
                      'prefill_over_off': ratio(own['prefill_ms_mean'], off['prefill_ms_mean']),
                      'decode_over_off': ratio(own['decode_ms_per_step_mean'], off['decode_ms_per_step_mean']),
                      'decode_over_server': ratio(own['decode_ms_per_step_mean'], server['decode_ms_per_step_mean'])},
            'memory': {'sidecar_buffers_mib': memory.get('sidecar', {}).get('buffers_mib'),
                       'sidecar_peak_mib': memory.get('sidecar', {}).get('peak_mib'),
                       'server_buffers_mib': memory.get('server', {}).get('buffers_mib'),
                       'server_peak_mib': memory.get('server', {}).get('peak_mib')},
            'covered': covered(record, item),
            'qualification': 'NOT_GRANTED: the weights are a registered probe, not a trained candidate' if not item['zero']
                             else 'NOT_A_MODULE: the interface with every weight at zero'}
    return out


def read(record):
    """The P02 record of a P01 batch."""
    failed = record['checks_failed']
    return {'status': BLOCKED if failed else MEASURED, 'p01_status': record['status'], 'p01_checks_failed': failed,
            'native_control': {'off_equals_server': record['checks']['off_equals_server'],
                               'zero_equals_off': record['checks']['zero_equals_off']},
            'modules': modules(record) if not failed else {},
            'aspects': {aspect: ASPECT_TEXT.get(aspect, '') for aspect in ASPECTS},
            'support': record['support'],
            'candidates': {'D04': 'not admitted: no offline scheme of D01 to D03 generalizes',
                           'N02': 'not released: N01 verified no retrieval gain',
                           'B02': 'no cell of the fixed prefix passes',
                           'L01_L02': 'L02 skipped by rule (B02 has no layer signal); L01 is read by its own record'},
            'speed': record['speed'], 'memory': record['memory'],
            'identity': record['identity'], 'batch': record['batch'], 'p01_code_commit': record['code_commit'],
            'qualification_granted': False}


def experience_record(result, record, code_commit):
    """The experience of P02; its identities and its generation are those of the batch it reads."""
    measured = result['modules']
    base = runtime.experience_record(record, record['code_commit'])
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': 'every module of the native interface has a native control, a difference on the same prefix '
                      'and a measured speed and memory',
        'historical_basis': RULE,
        'code_commit': code_commit,
        'model_identity': base['model_identity'],
        'data_identity': base['data_identity'],
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': base['checkpoint_identity'],
        'actual_generation': base['actual_generation'],
        'positive_findings': [
            'the native control holds: %s' % ('the sidecar without a hook is token-exact with the pinned server'
                                              if result['native_control']['off_equals_server']['ok'] else 'not established'),
            'the interface with zero weights is bitwise the pass without a hook' if result['native_control']['zero_equals_off']['ok']
            else 'the interface with zero weights is not bitwise the pass without a hook']
            + ['%s: prefill %.2f times and decode %.2f times the pass without a hook (%.2f times the server); %s'
               % (name, item['speed']['prefill_over_off'], item['speed']['decode_over_off'],
                  item['speed']['decode_over_server'], ', '.join('%s %s' % (k, v) for k, v in item['covered'].items()
                                                                   if k in ASPECT_TEXT))
               for name, item in measured.items()],
        'negative_findings': [
            'logical KV slots were not implemented: the correction holds no state; a module with memory has no '
            'native path here',
            'no trained candidate was covered: D04 not admitted, N02 not released, B02 empty; nothing is qualified',
            'the sidecar is a measurement interface: it synchronizes at every hooked block and computes on the host; '
            'the delivery gates of Q02 (bytes, experts, VRAM, TG, PP against Fusion) were not evaluated for a candidate']
            + (['P01 did not pass: %s' % ', '.join(result['p01_checks_failed'])] if result['p01_checks_failed'] else []),
        'root_cause': ('the probes ran natively on the same libraries as the server with their control, their '
                       'difference and their cost' if not result['p01_checks_failed']
                       else 'the upstream interface did not pass its own checks'),
        'remaining_uncertainty': 'speed was read on %d short rows in one lease next to a quiet GPU, not under the '
                                 'load of Q02; four modules of the interface were probed, none trained'
                                 % len(record['server']['rows']),
        'resource_usage': base['resource_usage'] + '; P02 itself used the CPU only',
        'reuse_value': 'a candidate that binds a module, its weights, the build and this sidecar by hash starts '
                       'from the measured control and cost of its pass',
        'next_action': 'a later round with a trained module qualifies it on this interface before any native '
                       'comparison; Q02 needs its own candidate and load',
        'scope': 'R38_R8_NATIVE_INTERFACE_NOT_A_CANDIDATE_QUALIFICATION'}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--version', type=int, default=1)
    parser.add_argument('--results', default=str(r8_common.RESULTS))
    parser.add_argument('--output', default=None)
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    results = Path(args.results)
    p01 = results / 'P01' / 'runtime.json'
    if not p01.is_file():
        raise SystemExit('P01 is not terminal: %s is missing' % p01)
    record = json.loads(p01.read_bytes())
    if record['batch'] != runtime.BATCHES % args.version:
        raise SystemExit('the P01 record is of another batch: %s' % record['batch'])
    result = read(record)
    result.update(schema='R38-R8-P02-COMPATIBILITY-v1', node=NODE, written_at_utc=datetime.datetime.now(
        datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), code_commit=args.code_commit,
        promotion_eligible=False)
    out = Path(args.output or results / NODE)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'compatibility.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(result, handle, sort_keys=True, indent=1, allow_nan=False)
    experience = experience_record(result, record, args.code_commit)
    r8_common.write_experience(out / 'experience' / (EXPERIMENT + '.yaml'), experience)
    print(json.dumps({'status': result['status'], 'modules': sorted(result['modules'])}, indent=1))
    return 0 if not result['p01_checks_failed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
