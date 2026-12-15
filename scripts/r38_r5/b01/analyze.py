"""Derive compact B01 analysis from the raw training and generation evidence."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
TRAIN = ROOT / 'r38-r5-b01-train-v5'
GEN = ROOT / 'r38-r5-b01-generate-v1'
PANEL = ROOT / 'r38-r5-b01-panel-v1'
OUT = ROOT / 'r38-r5-b01-derived-v1'
DIRECTIONS = ('my-zh', 'zh-my')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def dump(name, value):
    with (OUT / name).open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write('\n')


def load(path):
    return json.loads(Path(path).read_bytes())


def paired(direction):
    rows = []
    for index in range(16):
        base = load(GEN / 'BASE' / f'gen-{index:02d}.result.json')
        if base['direction'] != direction:
            continue
        candidate = load(GEN / 'B01' / f'gen-{index:02d}.result.json')
        if base['token_record_sha256'] != candidate['token_record_sha256']:
            raise ValueError('paired row identity mismatch')
        complete = base['eos'] and not base['capped'] and candidate['eos'] and not candidate['capped']
        delta = candidate['chrfpp'] - base['chrfpp']
        rows.append({
            'token_record_sha256': base['token_record_sha256'], 'group': base['group'],
            'role': base['group'].split(':')[0] if ':' in base['group'] else base['group'],
            'base_chrfpp': base['chrfpp'], 'b01_chrfpp': candidate['chrfpp'],
            'delta': delta, 'eligible_delta': delta if complete else None,
            'complete_pair': complete,
            'same_output': base['hypothesis_sha256'] == candidate['hypothesis_sha256'],
            'base_eos': base['eos'], 'b01_eos': candidate['eos'],
            'base_capped': base['capped'], 'b01_capped': candidate['capped'],
            'base_tokens': base['generated_tokens'], 'b01_tokens': candidate['generated_tokens'],
            'reference_tokens': base['reference_tokens'],
            'base_digit_diff': base['digit_multiset_diff'],
            'b01_digit_diff': candidate['digit_multiset_diff'],
            'base_hypothesis_sha256': base['hypothesis_sha256'],
            'b01_hypothesis_sha256': candidate['hypothesis_sha256'],
            'reference_sha256': base['reference_sha256'],
        })
    if len(rows) != 8:
        raise ValueError('expected eight paired rows per direction')
    return rows


def summarize(rows):
    eligible = [r['eligible_delta'] for r in rows if r['complete_pair']]
    return {
        'pairs': len(rows), 'complete_pairs': len(eligible),
        'base_mean_chrfpp': sum(r['base_chrfpp'] for r in rows) / len(rows),
        'b01_mean_chrfpp': sum(r['b01_chrfpp'] for r in rows) / len(rows),
        'mean_paired_delta': (sum(eligible) / len(eligible)) if eligible else None,
        'improved': sum(r['complete_pair'] and r['delta'] > 0 for r in rows),
        'worsened': sum(r['complete_pair'] and r['delta'] < 0 for r in rows),
        'unchanged': sum(r['complete_pair'] and r['delta'] == 0 for r in rows),
        'same_output': sum(r['same_output'] for r in rows),
        'new_digit_errors': sum(r['b01_digit_diff'] and not r['base_digit_diff'] for r in rows),
        'fixed_digit_errors': sum(r['base_digit_diff'] and not r['b01_digit_diff'] for r in rows),
        'incomplete_pairs': sum(not r['complete_pair'] for r in rows),
    }


def main():
    OUT.mkdir(mode=0o700, exist_ok=False)
    terminal = load(TRAIN / 'run' / 'terminal.json')
    receipt = load(TRAIN / 'worker_receipt.json')
    train_steps = terminal['steps']
    with (OUT / 'training-steps.jsonl').open('x', encoding='utf-8', newline='\n') as handle:
        for row in train_steps:
            handle.write(json.dumps({k: row[k] for k in (
                'step', 'global_step', 'micro_steps', 'learning_rate', 'weight_decay',
                'train_loss', 'ce_loss', 'retention_loss', 'kd_loss', 'semantic_loss',
                'gradient_norm', 'gradient_norm_post_clip', 'gradient_norms',
                'adapter_weight_norm', 'adapter_change_norm', 'train_tokens',
                'training_tokens_per_second', 'optimizer_step_seconds', 'direction_tokens',
                'micro_samples', 'gpu_memory_allocated', 'gpu_memory_reserved',
                'elapsed_seconds')}, sort_keys=True, allow_nan=False) + '\n')
    probe = terminal['probe']
    fixed = []
    for before, after, base in zip(load(TRAIN / 'run' / 'B01' / 'probe-before.json'),
                                   load(TRAIN / 'run' / 'B01' / 'probe-after.json'),
                                   load(TRAIN / 'run' / 'BASE' / 'probe.json')):
        if not (before['token_record_sha256'] == after['token_record_sha256'] == base['token_record_sha256']):
            raise ValueError('probe identity mismatch')
        fixed.append({'token_record_sha256': before['token_record_sha256'],
                      'direction': before['direction'], 'tokens': before['tokens'],
                      'base_nll': base['nll'], 'before_nll': before['nll'], 'after_nll': after['nll'],
                      'delta_nll': after['nll'] - before['nll']})
    directions = {d: summarize(paired(d)) for d in DIRECTIONS}
    result = {
        'status': 'DEVELOPMENT_RESULT_SEE_PAIRED_GENERATION',
        'scope': 'B01_DEVELOPMENT_ONLY_NOT_INDEPENDENT_QUALITY',
        'source_commit': receipt['source_commit'],
        'model_sha256': receipt['model_sha256'],
        'panel_sha256': receipt['panel_sha256'],
        'training_config_sha256': receipt['training_config_sha256'],
        'checkpoint_sha256': receipt['checkpoint_sha256'],
        'adapter_identity': receipt['adapter_identity'],
        'totals': receipt['totals'],
        'train_seconds': receipt['train_seconds'],
        'train_tokens_per_second': receipt['totals']['supervised_tokens'] / receipt['train_seconds'],
        'mean_optimizer_step_seconds': receipt['train_seconds'] / receipt['totals']['optimizer_steps'],
        'probe': probe,
        'fixed_probe_rows': fixed,
        'fixed_probe_summary': {
            d: {'rows': sum(r['direction'] == d for r in fixed),
                'improved_rows': sum(r['direction'] == d and r['delta_nll'] < 0 for r in fixed),
                'worsened_rows': sum(r['direction'] == d and r['delta_nll'] > 0 for r in fixed),
                'mean_delta_nll': (sum(r['delta_nll'] for r in fixed if r['direction'] == d)
                                   / sum(r['direction'] == d for r in fixed))}
            for d in DIRECTIONS},
        'paired_generation': directions,
        'generation_receipt': load(GEN / 'worker_receipt.json'),
        'memory': receipt['memory'],
        'promotion_eligible': False,
    }
    dump('actual-results.json', result)
    dump('paired-generation.json', {d: paired(d) for d in DIRECTIONS})
    # Result rows carry the reference hash only; the text is joined from the frozen panel
    # and must match both the token record and the reference hash of the result.
    panel_rows = load(PANEL / 'panel.json')['rows']['generation']
    translations = []
    for arm in ('BASE', 'B01'):
        for index in range(16):
            row = load(GEN / arm / f'gen-{index:02d}.result.json')
            reference = panel_rows[index]['reference']
            if (panel_rows[index]['token_record_sha256'] != row['token_record_sha256']
                    or hashlib.sha256(reference.encode('utf-8')).hexdigest() != row['reference_sha256']):
                raise ValueError('generation row identity mismatch: %s %d' % (arm, index))
            translations.append({**{k: row[k] for k in (
                'arm', 'direction', 'group', 'token_record_sha256', 'hypothesis',
                'chrfpp', 'eos', 'capped', 'generated_tokens', 'elapsed_seconds',
                'hypothesis_sha256', 'reference_sha256', 'generated_ids_sha256')},
                'index': index, 'reference': reference, 'prompt_tokens': row['prompt_tokens'],
                'reference_tokens': row['reference_tokens'], 'cap': row['cap']})
    dump('translations-v100-only.json', translations)
    dump('adapter-assets.json', {
        'base_model_sha256': receipt['model_sha256'],
        'source_commit': receipt['source_commit'],
        'adapter': {'class': 'adapter.MultiLayerOutputAdapter', 'layers': [3, 8, 15, 31],
                    'rank': 8, 'alpha': 16, 'trainable_parameters': 131072,
                    'checkpoint': 'run/B01/32.pt', 'checkpoint_sha256': receipt['checkpoint_sha256'],
                    'adapter_identity': receipt['adapter_identity'],
                    'reload': receipt['reload'], 'optimizer_steps': 32},
        'status': 'LOADABLE_RESEARCH_ASSET_DEVELOPMENT_ONLY',
    })
    files = []
    for base in (TRAIN, GEN):
        for path in sorted(base.rglob('*')):
            if path.is_file():
                files.append({'path': str(path.relative_to(ROOT)), 'bytes': path.stat().st_size,
                              'sha256': sha(path)})
        chain = base.with_name(base.name + '.chain_receipt.json')
        if chain.is_file():
            files.append({'path': chain.name, 'bytes': chain.stat().st_size, 'sha256': sha(chain)})
    dump('raw-evidence-manifest.json', {'files': files})
    print(json.dumps({'fixed_probe': result['fixed_probe_summary'],
                      'paired': directions,
                      'train_tokens_per_second': result['train_tokens_per_second'],
                      'mean_step_seconds': result['mean_optimizer_step_seconds'],
                      'files': len(files)}, sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
