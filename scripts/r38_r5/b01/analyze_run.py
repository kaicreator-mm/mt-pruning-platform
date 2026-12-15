"""Derive R38-R5 B01 results for one training batch and its generation batches.

Usage: analyze_run.py TRAIN_BATCH OUT_DIR GENERATION_BATCH [...]

Every generation batch evaluates one checkpoint step with the BASE and B01 arms
in the same lease and decoder. Raw text (hypotheses, references, token ids) is
written only to files named *-v100-only.json; everything else is hashes and
metrics. The output directory must not exist; nothing is replayed.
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


def main():
    train, out_name, generations = sys.argv[1], Path(ROOT / sys.argv[2]), sys.argv[3:]
    train_dir = ROOT / train
    if out_name.exists():
        raise SystemExit('output exists; no replay')
    out_name.mkdir(mode=0o700)
    receipt = load(train_dir / 'worker_receipt.json')
    checkpoints = receipt['checkpoints']
    base_probe = load(train_dir / 'run' / 'BASE' / 'probe.json')
    probes = {}
    for checkpoint in checkpoints:
        step = checkpoint['step']
        rows = load(train_dir / 'run' / 'B01' / ('probe-%03d.json' % step))
        if sha(train_dir / 'run' / 'B01' / checkpoint['path']) != checkpoint['sha256']:
            raise ValueError('checkpoint drift: %d' % step)
        probes[step] = probe_summary(base_probe, rows)
    steps = []
    for path in sorted((train_dir / 'run' / 'B01').glob('*.result.json')):
        row = load(path)
        steps.append({k: row[k] for k in STEP_KEYS} | {
            'micro_directions': [m['direction'] for m in row['micro_samples']],
            'micro_losses': row['micro_losses']})
    if len(steps) != checkpoints[-1]['step'] - receipt.get('start_step', 0):
        raise ValueError('step records incomplete')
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
    for base in [train_dir] + [ROOT / name for name in generations]:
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
        'training_batch': train, 'source_commit': receipt['source_commit'],
        'model_sha256': receipt['model_sha256'], 'panel_sha256': receipt['panel_sha256'],
        'training_config_sha256': receipt['training_config_sha256'],
        'checkpoints': checkpoints, 'start_step': receipt.get('start_step', 0),
        'totals': receipt['totals'], 'train_seconds': receipt['train_seconds'],
        'mean_optimizer_step_seconds': receipt['train_seconds'] / len(steps),
        'training_tokens_per_second': receipt['totals']['supervised_tokens'] / receipt['train_seconds'],
        'loss_blocks': blocks, 'probe_checkpoints': probes, 'generation': generation_summaries,
        'tie_epsilon': TIE_EPSILON, 'memory': receipt['memory'], 'promotion_eligible': False,
        'raw_evidence_manifest': files}
    dump(out_name, 'actual-results.json', result)
    print(json.dumps({'loss_blocks': blocks, 'probe': probes, 'generation': generation_summaries,
                      'files': len(files)}, sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
