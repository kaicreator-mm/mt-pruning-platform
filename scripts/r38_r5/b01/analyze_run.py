"""Derive R38-R5 B01 results for one training chain and its generation batches.

Usage: analyze_run.py TRAIN_BATCH[+CONTINUATION ...] OUT_DIR GENERATION_BATCH [...]

A chain that a lease interrupted continues in a later batch from a verified checkpoint;
name its segments in order. Every generation batch evaluates one checkpoint step with
the BASE and B01 arms in the same lease and decoder. Raw text (hypotheses, references,
token ids) is written only to files named *-v100-only.json; everything else is hashes
and metrics. The output directory must not exist; nothing is replayed.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
DIRECTIONS = ('my-zh', 'zh-my')
TIE_EPSILON = 0.25
STEP_KEYS = ('step', 'learning_rate', 'train_loss', 'gradient_norm', 'adapter_change_norm',
             'adapter_weight_norm', 'train_tokens', 'training_tokens_per_second',
             'optimizer_step_seconds', 'gpu_memory_reserved')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def dump(out, name, value, raw=False):
    with (out / name).open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write('\n')
    return name


def probe_summary(base_rows, rows):
    if [r['token_record_sha256'] for r in base_rows] != [r['token_record_sha256'] for r in rows]:
        raise ValueError('probe identity mismatch')
    summary = {}
    for direction in DIRECTIONS:
        pairs = [(b, r) for b, r in zip(base_rows, rows) if b['direction'] == direction]
        tokens = sum(b['tokens'] for b, _ in pairs)
        base = sum(b['nll'] * b['tokens'] for b, _ in pairs) / tokens
        after = sum(r['nll'] * r['tokens'] for _, r in pairs) / tokens
        summary[direction] = {
            'rows': len(pairs), 'tokens': tokens, 'base_nll': base, 'nll': after,
            'relative_change': (after - base) / base,
            'rows_improved': sum(r['nll'] < b['nll'] for b, r in pairs),
            'rows_worsened': sum(r['nll'] > b['nll'] for b, r in pairs)}
    return summary


def first_difference(base, candidate):
    """Where the two arms first pick different tokens, and how decisive that step was.

    The decision margin is the smaller top-2 gap of the two arms at that step. A small
    margin means a tie, where any numerically equivalent decoder may pick the other token.
    """
    limit = min(len(base['generated_ids']), len(candidate['generated_ids']))
    for step in range(limit):
        if base['generated_ids'][step] != candidate['generated_ids'][step]:
            break
    else:
        if len(base['generated_ids']) == len(candidate['generated_ids']):
            return None
        step = limit  # one arm stopped (EOS) while the other continued
    margins = [arm['top2_margins'][step] for arm in (base, candidate) if step < len(arm['top2_margins'])]
    return {'step': step, 'prefix_tokens': base['prompt_tokens'] + step,
            'base_margin': margins[0], 'b01_margin': margins[-1],
            'decision_margin': min(margins), 'robust': min(margins) > TIE_EPSILON}


def paired(out, generation, step, panel_rows):
    base_rows = [load(generation / 'BASE' / ('gen-%02d.result.json' % i)) for i in range(16)]
    candidate_rows = [load(generation / 'B01' / ('gen-%02d.result.json' % i)) for i in range(16)]
    receipt = load(generation / 'worker_receipt.json')
    records, translations = [], []
    for index, (base, candidate, panel) in enumerate(zip(base_rows, candidate_rows, panel_rows)):
        if not (base['token_record_sha256'] == candidate['token_record_sha256']
                == panel['token_record_sha256']):
            raise ValueError('generation row identity mismatch: %d' % index)
        reference = panel['reference']
        if hashlib.sha256(reference.encode('utf-8')).hexdigest() != base['reference_sha256']:
            raise ValueError('reference identity mismatch: %d' % index)
        complete = base['eos'] and not base['capped'] and candidate['eos'] and not candidate['capped']
        difference = first_difference(base, candidate)
        records.append({
            'index': index, 'direction': base['direction'], 'group': base['group'],
            'token_record_sha256': base['token_record_sha256'],
            'base_chrfpp': base['chrfpp'], 'b01_chrfpp': candidate['chrfpp'],
            'delta': candidate['chrfpp'] - base['chrfpp'],
            'eligible_delta': (candidate['chrfpp'] - base['chrfpp']) if complete else None,
            'complete_pair': complete, 'same_output': difference is None,
            'first_difference': difference,
            'base_min_top2_margin': base.get('min_top2_margin'),
            'b01_min_top2_margin': candidate.get('min_top2_margin'),
            'base_generated_ids_sha256': base['generated_ids_sha256'],
            'b01_generated_ids_sha256': candidate['generated_ids_sha256'],
            'base_tokens': base['generated_tokens'], 'b01_tokens': candidate['generated_tokens'],
            'base_digit_diff': base['digit_multiset_diff'], 'b01_digit_diff': candidate['digit_multiset_diff'],
            'reference_sha256': base['reference_sha256']})
        for arm, row in (('BASE', base), ('B01', candidate)):
            translations.append({k: row[k] for k in (
                'arm', 'direction', 'token_record_sha256', 'hypothesis', 'chrfpp', 'eos', 'capped',
                'generated_tokens', 'generated_ids_sha256')} | {'index': index, 'reference': reference})
    summary = {}
    for direction in DIRECTIONS:
        subset = [r for r in records if r['direction'] == direction]
        if len(subset) != 8:
            raise ValueError('expected eight pairs per direction')
        eligible = [r['eligible_delta'] for r in subset if r['complete_pair']]
        summary[direction] = {
            'pairs': len(subset), 'complete_pairs': len(eligible),
            'base_mean_chrfpp': sum(r['base_chrfpp'] for r in subset) / len(subset),
            'b01_mean_chrfpp': sum(r['b01_chrfpp'] for r in subset) / len(subset),
            'mean_paired_delta': (sum(eligible) / len(eligible)) if eligible else None,
            'improved': sum(r['complete_pair'] and r['delta'] > 0 for r in subset),
            'worsened': sum(r['complete_pair'] and r['delta'] < 0 for r in subset),
            'unchanged': sum(r['complete_pair'] and r['delta'] == 0 for r in subset),
            'same_output': sum(r['same_output'] for r in subset),
            'robust_differences': sum(bool(r['first_difference'] and r['first_difference']['robust'])
                                      for r in subset),
            'tie_level_differences': sum(bool(r['first_difference'] and not r['first_difference']['robust'])
                                         for r in subset),
            'new_digit_errors': sum(r['b01_digit_diff'] and not r['base_digit_diff'] for r in subset),
            'fixed_digit_errors': sum(r['base_digit_diff'] and not r['b01_digit_diff'] for r in subset)}
    dump(out, 'paired-generation-s%03d-v100-only.json' % step, translations)
    dump(out, 'paired-generation-s%03d.json' % step, {
        'generation_batch': generation.name, 'checkpoint_step': step,
        'decoder': receipt.get('decoder', 'full'), 'kv_generate_sha256': receipt.get('kv_generate_sha256'),
        'checkpoint_sha256': receipt['checkpoint_sha256'], 'directions': summary, 'rows': records})
    return summary


def segment(name):
    """One training batch of a chain: its verified checkpoints and its step records."""
    root = ROOT / name
    arm = root / 'run' / 'B01'
    receipt_path = root / 'worker_receipt.json'
    receipt = load(receipt_path) if receipt_path.is_file() else None
    if receipt is not None:
        checkpoints = [dict(c, path=str(arm / c['path']), segment=name)
                       for c in receipt['checkpoints']]
    else:
        # An interrupted chain has no receipt: the reload records the driver wrote before
        # it trained on authenticate the checkpoints it left.
        checkpoints = [{'step': r['step'], 'path': str(arm / r['checkpoint_path']),
                        'sha256': r['checkpoint_sha256'], 'adapter_identity': r['adapter_identity'],
                        'reload_verified': True, 'segment': name}
                       for r in (load(path) for path in sorted(arm.glob('reload-*.json')))
                       if r['status'] == 'VERIFIED' and (arm / r['checkpoint_path']).is_file()
                       and sha(arm / r['checkpoint_path']) == r['checkpoint_sha256']]
    chain_path = root.with_name(name + '.chain_receipt.json')
    return {'name': name, 'dir': root, 'receipt': receipt,
            'chain': load(chain_path) if chain_path.is_file() else None,
            'checkpoints': checkpoints,
            'steps': {row['step']: row for row in (load(path) for path in arm.glob('*.result.json'))}}


def assemble(names):
    """One training chain out of its segments, in order. A continuation replaces the
    steps it redid; its steps are the ancestors of the final checkpoint."""
    segments = [segment(name) for name in names]
    if segments[-1]['receipt'] is None:
        raise ValueError('the last training segment has no worker receipt')
    for earlier, later in zip(segments, segments[1:]):
        resumed = later['receipt'].get('resumed_from')
        prior = {c['step']: c for c in earlier['checkpoints']}
        if (not resumed or resumed.get('batch') != earlier['name']
                or resumed.get('step') not in prior
                or prior[resumed['step']]['sha256'] != resumed.get('sha256')):
            raise ValueError('training segments do not form one chain')
    checkpoints, steps = {}, {}
    for piece in segments:
        checkpoints.update({c['step']: c for c in piece['checkpoints']})
        steps.update(piece['steps'])
    ordered = [checkpoints[step] for step in sorted(checkpoints)]
    if segments[0]['receipt']:
        start = segments[0]['receipt'].get('start_step', 0)
    else:
        # An interrupted first segment has no final receipt; the continuation still names
        # the start of the whole chain. Falling back to zero would invent missing steps.
        start = segments[-1]['receipt'].get('start_step', min(steps) - 1)
    if sorted(steps) != list(range(start + 1, ordered[-1]['step'] + 1)):
        raise ValueError('step records incomplete')
    return segments, ordered, steps


def main():
    names, out_name, generations = sys.argv[1], Path(ROOT / sys.argv[2]), sys.argv[3:]
    if out_name.exists():
        raise SystemExit('output exists; no replay')
    segments, checkpoints, step_rows = assemble(names.split('+'))
    receipt = segments[-1]['receipt']
    out_name.mkdir(mode=0o700)
    train_dir = segments[0]['dir']
    base_probe = load(train_dir / 'run' / 'BASE' / 'probe.json')
    probes = {}
    for checkpoint in checkpoints:
        step = checkpoint['step']
        rows = load(ROOT / checkpoint['segment'] / 'run' / 'B01' / ('probe-%03d.json' % step))
        if sha(checkpoint['path']) != checkpoint['sha256']:
            raise ValueError('checkpoint drift: %d' % step)
        probes[step] = probe_summary(base_probe, rows)
    steps = []
    for step in sorted(step_rows):
        row = step_rows[step]
        steps.append({k: row[k] for k in STEP_KEYS} | {
            'micro_directions': [m['direction'] for m in row['micro_samples']],
            'micro_losses': row['micro_losses']})
    # Steps each segment contributed once later segments replaced the ones they redid.
    contributed = {}
    for index, piece in enumerate(segments):
        redone = set().union(*(later['steps'] for later in segments[index + 1:]))
        mine = sorted(set(piece['steps']) - redone)
        if mine:
            contributed[piece['name']] = [mine[0], mine[-1]]
    with (out_name / 'training-steps.jsonl').open('x', encoding='utf-8', newline='\n') as handle:
        for row in steps:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
    blocks = {}
    for checkpoint in checkpoints:
        block = [r for r in steps if checkpoint['step'] - 31 <= r['step'] <= checkpoint['step']]
        if not block:
            continue
        blocks[str(checkpoint['step'])] = {
            'mean_loss': sum(r['train_loss'] for r in block) / len(block),
            'mean_gradient_norm': sum(r['gradient_norm'] for r in block) / len(block),
            'mean_step_seconds': sum(r['optimizer_step_seconds'] for r in block) / len(block),
            'first_step': block[0]['step'], 'last_step': block[-1]['step']}
    panel_rows = load(ROOT / 'r38-r5-b01-panel-v1' / 'panel.json')['rows']['generation']
    generation_summaries = {}
    for name in generations:
        generation = ROOT / name
        generation_receipt = load(generation / 'worker_receipt.json')
        if (generation_receipt['checkpoint_sha256']
                != [c for c in checkpoints if c['step'] == generation_receipt['checkpoint_step']][0]['sha256']):
            raise ValueError('generation checkpoint is not from this training batch')
        generation_summaries[name] = paired(out_name, generation, generation_receipt['checkpoint_step'], panel_rows)
    files = []
    for base in [piece['dir'] for piece in segments] + [ROOT / name for name in generations]:
        for path in sorted(base.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                files.append({'path': str(path.relative_to(ROOT)), 'bytes': path.stat().st_size,
                              'sha256': sha(path)})
        chain = base.with_name(base.name + '.chain_receipt.json')
        if chain.is_file():
            files.append({'path': chain.name, 'bytes': chain.stat().st_size, 'sha256': sha(chain)})
    result = {
        'status': 'DEVELOPMENT_RESULT_SEE_PAIRED_GENERATION',
        'scope': 'B01_DEVELOPMENT_ONLY_NOT_INDEPENDENT_QUALITY',
        'training_batch': segments[-1]['name'], 'training_chain': names.split('+'),
        'source_commit': receipt['source_commit'],
        'worker_source_commit': receipt.get('worker_source_commit', receipt['source_commit']),
        'model_sha256': receipt['model_sha256'], 'panel_sha256': receipt['panel_sha256'],
        'training_config_sha256': receipt['training_config_sha256'],
        'checkpoints': [{k: c[k] for k in ('step', 'sha256', 'adapter_identity', 'reload_verified', 'segment')}
                        for c in checkpoints],
        'start_step': segments[0]['receipt'].get('start_step', 0) if segments[0]['receipt'] else 0,
        'segments': [{'batch': piece['name'],
                      'chain_status': piece['chain'].get('status') if piece['chain'] else None,
                      'return_code': piece['chain'].get('return_code') if piece['chain'] else None,
                      'terminal': piece['receipt'] is not None,
                      'resumed_from': piece['receipt'].get('resumed_from') if piece['receipt'] else None,
                      'steps_contributed': contributed.get(piece['name']),
                      'checkpoints': [c['step'] for c in piece['checkpoints']]}
                     for piece in segments],
        'totals': receipt['totals'], 'train_seconds': receipt['train_seconds'],
        'mean_optimizer_step_seconds': receipt['train_seconds'] / len(steps),
        'training_tokens_per_second': receipt['totals']['supervised_tokens'] / receipt['train_seconds'],
        'loss_blocks': blocks, 'probe_checkpoints': probes, 'generation': generation_summaries,
        'tie_epsilon': TIE_EPSILON, 'memory': receipt['memory'], 'promotion_eligible': False,
        'raw_evidence_manifest': files}
    dump(out_name, 'actual-results.json', result)
    print(json.dumps({'loss_blocks': blocks, 'probe': probes, 'generation': generation_summaries,
                      'segments': result['segments'], 'files': len(files)}, sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
