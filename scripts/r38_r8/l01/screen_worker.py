"""R38-R8 L01: the generation step of the loop gate on SCREEN-64, the development gate of A03.

The registration of L01 pairs every generation of a module with the same path and the module
output at zero, run in the reverse row order, and keeps a module only when it passes SCREEN-64
under R7-GATE-v1 in both directions. The cached decoder is not admitted for these panels, so
every pass is the full-prefix path: about 105 seconds a row, 64 rows. A pass is cut into two
shards of 32 rows; each shard is one no-replay batch under the shared lease, so a long pass is
continued in pieces and the GPU is released between them.

  smoke   GPU, a minute. The shortest row of each direction at four tokens: the base, a module
          ON and the same module OFF, for every arm.
  screen  one module at the checkpoint the L01 reading chose, ON over its shard of the rows.
  off     the pairing of an arm: the trainable checkpoint of the arm with its output projection
          at zero, over the rows in the reverse order.

The base is S0 on the same 64 rows by the same path (R7 A03, `r38-r7-a03-torch-s0-screen-v3`,
grouped experts). Every shard records which of its rows generate the tokens of the base, with
the chrF++ of both. Raw text and token ids stay on the V100; the receipt holds hashes, counts
and scores.

  screen_worker.py smoke|controller|worker --source-commit SHA --phase smoke|screen|off --version N
                        [--module L5-trainable] [--shard K] [--grouped]
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[0], HERE.parents[1] / 'r38_r7', HERE.parents[1] / 'r38_r7' / 'a03',
           HERE.parents[1] / 'r38_r7' / 'b02', HERE.parents[1] / 'r38_r7' / 'b01', HERE.parents[1] / 'r38_r6_1',
           HERE.parents[1] / 'r38_r6/b01', HERE.parents[1] / 'r38_r5/b01', HERE.parents[1] / 'r38_r4/l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r8_common  # noqa: E402
import b02_worker  # noqa: E402
import loop_gate_worker as loop_worker  # noqa: E402

common = r8_common.r7
LABEL = 'MT_PRUNING_R38_R8_L01_SCREEN'
SCOPE = loop_worker.SCOPE
OFF, SMOKE, SCREEN = 'off', 'smoke', 'screen'
SCREENED = ('L5-trainable', 'shared-trainable', 'direct-trainable', 'L5-fixed', 'shared-fixed', 'direct-fixed')
# the order of the passes: the screen of the trainable module of an arm, then the pairing of
# the arm, then the fixed gates
PLAN = ((SCREEN, 'L5-trainable'), (OFF, 'L5-trainable'), (SCREEN, 'shared-trainable'),
        (OFF, 'shared-trainable'), (SCREEN, 'direct-trainable'), (OFF, 'direct-trainable'),
        (SCREEN, 'L5-fixed'), (SCREEN, 'shared-fixed'), (SCREEN, 'direct-fixed'))
BASE = 'r38-r7-a03-torch-s0-screen-v3'
SCREEN_ROWS, SHARD_ROWS, SHARDS = 64, 32, 2
SMOKE_TOKENS = 4
LEASES = {SMOKE: (20, 900), SCREEN: (75, 4800), OFF: (75, 4800)}
FORWARDED = ('dataset_version', 'check_version', 'train_version', 'panel_version')
DEFAULTS = {'dataset_version': 1, 'check_version': 2, 'train_version': 1, 'panel_version': 1}
DIRECTIONS = r8_common.DIRECTIONS
STATUS = {SMOKE: 'L01_SCREEN_SMOKE_COMPLETE', SCREEN: 'L01_SCREEN_SHARD_COMPLETE',
          OFF: 'L01_OFF_PAIRING_SHARD_COMPLETE'}
REGISTRATION = {
    'passes': 'every module the L01 reading carried on, at its chosen checkpoint, over SCREEN-64 '
              'in the order of the panel; a pass is two shards of 32 rows, each one batch',
    'order': ['%s %s' % pair for pair in PLAN],
    'off_pairing': loop_worker.REGISTRATION['off_pairing'] + '. The OFF of an arm is the trainable checkpoint '
                   'of the arm with its output projection at zero: with a zero output both gates of the arm '
                   'walk the same path, so one pairing serves the two',
    'base': 'S0 on SCREEN-64 by the full-prefix path with the grouped experts, ' + BASE,
    'no_effect': 'a module that generates the tokens of the base on all 64 rows has no effect on the '
                 'generation and is no candidate',
    'mechanical_step': 'per direction the mean over the screen rows of chrF++(module) - chrF++(base) is '
                       'not negative (the screen step of R7-GATE-v1)',
    'gate': loop_worker.REGISTRATION['development_gate'] + ': the mechanical step, then the authored '
            'semantic review against the base with at most one new major class',
    'rows': 'the screen rows of the panel of A03 only; no dev_probe, holdout or independent row'}


def batch_name(phase, module, shard, version):
    if phase == SMOKE:
        return 'r38-r8-l01-screen-smoke-v%d' % version
    named = 'off-%s' % loop_worker.parse(module)[0] if phase == OFF else module
    return 'r38-r8-l01-screen-%s-s%d-v%d' % (named, shard, version)


def resolve_batch(args):
    return batch_name(args.phase, args.module, args.shard, args.version)


def pass_rows(rows, phase):
    """The 64 screening rows in the order of the panel, reversed for the OFF pairing."""
    if len(rows) != SCREEN_ROWS:
        raise RuntimeError('SCREEN-64 has %d rows, not %d' % (len(rows), SCREEN_ROWS))
    return list(reversed(rows)) if phase == OFF else list(rows)


def shard(rows, index):
    """Rows `index * 32` to the next cut of a pass."""
    if len(rows) != SCREEN_ROWS or not 0 <= index < SHARDS:
        raise RuntimeError('shard %d of %d rows' % (index, len(rows)))
    return rows[index * SHARD_ROWS:(index + 1) * SHARD_ROWS]


def load_module(name, train_version):
    """The module of a training batch at the checkpoint the L01 reading chose, reloaded to its identity."""
    if name not in SCREENED:
        raise RuntimeError('%s is not a screened module' % name)
    import torch
    import b02_driver as driver
    arm, gate = loop_worker.parse(name)
    source, receipt = r8_common.terminal(loop_worker.BATCHES['train'] % (name, train_version))
    reading = json.loads((r8_common.RESULTS / 'L01' / 'candidate.json').read_bytes())
    chosen = reading['modules'][name]
    kept = [item for item in receipt['checkpoints'] if item['step'] == chosen['chosen_step']]
    if receipt['status'] != loop_worker.TRAIN_STATUS or len(kept) != 1:
        raise RuntimeError('the training batch does not hold the chosen checkpoint')
    path = source / 'run' / kept[0]['path']
    if r8_common.sha256_file(path) != kept[0]['sha256']:
        raise RuntimeError('checkpoint drift: ' + str(path))
    module = loop_worker.build(arm, gate, receipt['bound'])
    module.load_state_dict(torch.load(path, map_location='cuda', weights_only=True)['adapter'])
    if driver.identity(module) != kept[0]['identity']:
        raise RuntimeError('the checkpoint does not reload to its identity')
    return module, {'train_batch': source.name, 'checkpoint': kept[0]['path'],
                    'checkpoint_sha256': kept[0]['sha256'], 'identity': kept[0]['identity'],
                    'step': chosen['chosen_step'], 'bound': receipt['bound'],
                    'cal_change': chosen['cal_change']['mean']}


def off_module(module):
    """The pairing of the path of a module: the module with its output projection at zero."""
    import torch
    import b02_driver as driver
    with torch.no_grad():
        module.up.weight.zero_()
    if int(torch.count_nonzero(module.up.weight)):
        raise RuntimeError('the output projection is not zero')
    return {'output_projection': 'zero', 'identity': driver.identity(module)}


def mounted(args):
    """The module of a pass: the checkpoint of the module, or that checkpoint with its output
    projection at zero for the pairing."""
    module, identity = load_module(args.module, args.train_version)
    if args.phase == OFF:
        identity['off'] = off_module(module)
    return module, identity


def base_results(source, base, rows):
    """The per-row chrF++ and token hash of the base for the rows of a shard, checked against its receipt."""
    out = {}
    for path in sorted((source / 'S0').glob('gen-*.result.json')):
        record = json.loads(path.read_bytes())
        out[record['token_record_sha256']] = {key: record[key] for key in ('chrfpp', 'generated_ids_sha256')}
    for row in rows:
        found = out.get(row['token_record_sha256'])
        if found is None or found['generated_ids_sha256'] != base['arms']['S0']['generated_ids_sha256'][row['group']]:
            raise RuntimeError('the base result of a row is missing or differs from the base receipt')
    return out


def base_of(screen, panel_sha256):
    """The S0 base of the screen: its receipt is checked against the model and the panel of this
    run; its per-row results come back by token record."""
    source, base = r8_common.terminal(BASE)
    if (base['row_keys'] != [row['token_record_sha256'] for row in screen]
            or base['panel_sha256'] != panel_sha256 or base['model_sha256'] != r8_common.MODEL_SHA256
            or base['grouped_experts'] is not True):
        raise RuntimeError('the base batch is not S0 of this model on these rows')
    return {'batch': BASE, 'receipt_sha256': r8_common.sha256_file(source / 'worker_receipt.json'),
            'source_commit': base['source_commit']}, base_results(source, base, screen)


def row_records(rows, records, results):
    """One line per row: hashes, counts and scores; no text and no token id."""
    lines = []
    for row, record in zip(rows, records):
        found = results[row['token_record_sha256']]
        lines.append({'token_record_sha256': row['token_record_sha256'], 'group': row['group'],
                      'direction': row['direction'], 'panel': row['panel'], 'family': row['semantic_family'],
                      'start': row['start'], 'cap': record['cap'], 'generated_tokens': record['generated_tokens'],
                      'eos': record['eos'], 'capped': record['capped'],
                      'generated_ids_sha256': record['generated_ids_sha256'],
                      'base_generated_ids_sha256': found['generated_ids_sha256'],
                      'identical_to_base': record['generated_ids_sha256'] == found['generated_ids_sha256'],
                      'chrfpp': record['chrfpp'], 'base_chrfpp': found['chrfpp'],
                      'seconds': record['elapsed_seconds']})
    return lines


def worker_generation(args, out):
    """GPU: one shard of a screen, or of the OFF pairing of an arm."""
    import torch
    import b01_driver
    import baseline_worker as b7
    import panels
    if not args.grouped:
        raise RuntimeError('the screen passes run with the grouped experts, as the base did')
    name = resolve_batch(args)
    model, hidden = loop_worker.parts(args)
    check = b02_worker.guard(args)
    panel, preflight = panels.load_panels(args.panel_version)
    screen = [row for row in panel['rows'] if row['screen']]
    rows = shard(pass_rows(screen, args.phase), args.shard)
    base, results = base_of(screen, preflight['panel_sha256'])
    module, identity = mounted(args)
    started = time.monotonic()
    records = b01_driver.generate_panel(
        rows, module, hidden, model['logits'], b7.score_factory(), check=check,
        frozen_identity=model['frozen_identity'], eos=r8_common.EOS, device='cuda',
        target=out / name, name=name, cache=None)
    lines = row_records(rows, records, results)
    by_direction = {}
    for direction in DIRECTIONS:
        part = [line for line in lines if line['direction'] == direction]
        by_direction[direction] = {'rows': len(part), 'identical': sum(l['identical_to_base'] for l in part),
                                   'eos': sum(l['eos'] for l in part), 'capped': sum(l['capped'] for l in part),
                                   'generated_tokens': sum(l['generated_tokens'] for l in part),
                                   'seconds_per_row': sum(l['seconds'] for l in part) / len(part) if part else None}
    return {'batch': name, 'phase': args.phase, 'source_commit': args.source_commit, 'status': STATUS[args.phase],
            'module': args.module if args.phase == SCREEN else None,
            'pairing_of': args.module if args.phase == OFF else None, 'arm': loop_worker.parse(args.module)[0],
            'shard': args.shard, 'shards': SHARDS, 'order': 'reverse' if args.phase == OFF else 'panel',
            'rows': lines, 'row_keys': [line['token_record_sha256'] for line in lines],
            'identical': sum(line['identical_to_base'] for line in lines),
            'changed': len(lines) - sum(line['identical_to_base'] for line in lines),
            'by_direction': by_direction, 'module_identity': identity, 'base': base,
            'panel_sha256': preflight['panel_sha256'], 'model_sha256': r8_common.MODEL_SHA256,
            'decoder': 'full_prefix', 'grouped_experts': args.grouped, 'registration': REGISTRATION,
            'seconds': time.monotonic() - started,
            'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20},
            'scope': SCOPE, 'promotion_eligible': False}


def worker_smoke(args, out):
    """GPU: the base, a module ON and the same module OFF at four tokens, for every arm, by the
    panel function of the shards. The OFF of every arm must generate the tokens of the base and
    give its next-token logits bitwise."""
    import torch
    import b01_driver
    import baseline_worker as b7
    import panels
    if not args.grouped:
        raise RuntimeError('the screen passes run with the grouped experts, as the base did')
    name = resolve_batch(args)
    model, hidden = loop_worker.parts(args)
    check = b02_worker.guard(args)
    panel, preflight = panels.load_panels(args.panel_version)
    screen = [row for row in panel['rows'] if row['screen']]
    base, results = base_of(screen, preflight['panel_sha256'])
    picked = [dict(min((row for row in screen if row['direction'] == d), key=lambda row: row['start']),
                   generation_cap=SMOKE_TOKENS) for d in DIRECTIONS]

    def generate(adapter, tag):
        records = b01_driver.generate_panel(
            picked, adapter, hidden, model['logits'], b7.score_factory(), check=check,
            frozen_identity=model['frozen_identity'], eos=r8_common.EOS, device='cuda',
            target=out / tag, name=tag, cache=None)
        return row_records(picked, records, results), [r['generated_ids_sha256'] for r in records]

    _, digests = generate(None, 'base')
    smoke = {}
    for module_name in SCREENED[:3]:
        module, identity = load_module(module_name, args.train_version)
        _, on = generate(module, 'on-' + module_name)
        zeroed = dict(identity, off=off_module(module))
        equal = []
        for row in picked:
            check()
            ids = torch.tensor(row['ids'][:row['start']], device='cuda')
            with torch.no_grad():
                first = model['logits'](hidden(None, ids, False)[:, -1:])
                second = model['logits'](hidden(module, ids, False)[:, -1:])
            equal.append(bool(torch.equal(first, second)))
        lines, off = generate(module, 'off-' + module_name)
        smoke[module_name] = {'on': on, 'off': off, 'off_chrfpp': [line['chrfpp'] for line in lines],
                              'off_logits_equal_base': equal, 'identity': zeroed, 'on_equals_base': on == digests}
        del module
    paired = all(item['off'] == digests and all(item['off_logits_equal_base']) for item in smoke.values())
    if not paired:
        raise RuntimeError('the OFF pairing of an arm does not equal the base: %s' % json.dumps(
            {key: (value['off'] == digests, value['off_logits_equal_base']) for key, value in smoke.items()}))
    return {'batch': name, 'phase': SMOKE, 'source_commit': args.source_commit, 'status': STATUS[SMOKE],
            'rows': [{key: row[key] for key in ('token_record_sha256', 'group', 'direction', 'start')}
                     for row in picked], 'tokens': SMOKE_TOKENS, 'base_hashes': digests, 'modules': smoke,
            'off_equals_base': paired, 'base': base, 'panel_sha256': preflight['panel_sha256'],
            'model_sha256': r8_common.MODEL_SHA256, 'registration': REGISTRATION,
            'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20},
            'scope': SCOPE, 'promotion_eligible': False}


def worker(args):
    run = {SMOKE: worker_smoke, SCREEN: worker_generation, OFF: worker_generation}[args.phase]
    return common.worker_shell(args, run, resolve_batch(args))


def forward(args):
    """The worker arguments after the source commit: phase and version first, so the worker
    resolves the batch the controller reserved."""
    return (['--phase', args.phase, '--version', str(args.version)]
            + [item for field in FORWARDED for item in ('--' + field.replace('_', '-'), str(getattr(args, field)))]
            + ['--module', args.module, '--shard', str(args.shard)]
            + (['--grouped'] if args.grouped else []))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='mode', required=True)
    for mode in (SMOKE, 'controller', 'worker'):
        p = sub.add_parser(mode)
        p.add_argument('--source-commit', required=True)
        p.add_argument('--phase', choices=[SMOKE, SCREEN, OFF], required=True)
        p.add_argument('--version', type=int, default=1)
        for field in FORWARDED:
            p.add_argument('--' + field.replace('_', '-'), type=int, default=DEFAULTS[field])
        p.add_argument('--module', choices=list(SCREENED), default=SCREENED[0])
        p.add_argument('--shard', type=int, default=0)
        p.add_argument('--grouped', action='store_true')
        if mode == 'controller':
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
        traceback.print_exc()
        raise SystemExit(4)


if __name__ == '__main__':
    main()
