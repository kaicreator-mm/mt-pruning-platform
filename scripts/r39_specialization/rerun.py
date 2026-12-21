"""Prepare K01 or L01 from checked fit units. The default is CPU-only, without any model load.

K01 takes --purpose loop to translate the admitted loop rows for the distillation arms of L02."""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
for directory in (HERE, HERE / 'p01_baseline', HERE.parents[1]):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
import admission
import common
import p01_budget

MODELS = {'K01': 'hy-mt3-7b', 'L01': 'hy-mt3-1.8b'}


def prepare(node, data_root, per_direction, purpose=None):
    """K01 over the admitted teacher_source units (default) or, for the distillation arms of L02, over the admitted loop
    units; L01 over the loop units. A unit of the loop pool holds two rows and the teacher translates both."""
    purpose = purpose or ('teacher_source' if node == 'K01' else 'loop')
    if purpose not in ('teacher_source', 'loop') or (node != 'K01' and purpose != 'loop'):
        raise ValueError('%s does not run over %r' % (node, purpose))
    rows, review_sha = admission.admitted(data_root, purpose)
    groups, held = admission.units(rows, purpose)
    if held or per_direction < 0:
        raise RuntimeError('bad admission or limit')
    selected = []
    for direction in common.DIRECTIONS:
        available = [g for g in groups if g[0]['direction'] == direction]
        if not available:
            raise RuntimeError('a balanced pilot needs both directions')
        if per_direction > len(available):
            raise RuntimeError('insufficient admitted units in ' + direction)
        selected.extend(available[:per_direction or None])
    model = MODELS[node]
    results = common.RESULTS
    f = common.read_json(results / ('F02' if node == 'K01' else 'F01') / 'receipt.json')
    if f['status'] not in common.TERMINAL or not f['usable7' if node == 'K01' else 'usable18']:
        raise RuntimeError('no usable base')
    p01 = common.read_json(results / 'P01' / 'receipt.json')
    if p01['status'] != 'PASS' or model not in p01['qualified_models']:
        raise RuntimeError('unqualified model')
    identity = common.read_json(results / 'P01' / 'identity.json')['models'][model]
    hf = Path(p01_budget.HF[model])
    config = common.read_json(hf / 'config.json')
    if any(config.get(k) != v for k, v in identity['config']['hf_config'].items()):
        raise RuntimeError('HF config drift')
    name = 'tokens-' + model + '.jsonl'
    path = Path(data_root) / 'd03-v2' / name
    snapshot = common.read_json(results / 'D03' / 'receipt.json')['snapshot']
    if common.sha256_file(path) != snapshot[name]['sha256']:
        raise RuntimeError('changed token snapshot')
    ids = {r['id'] for g in selected for r in g}
    tokens = {v['id']: v['prompt_ids'] for v in common.read_jsonl(path) if v['id'] in ids}
    if set(tokens) != ids or not all(tokens.values()):
        raise RuntimeError('incomplete prompt coverage')
    plan = {'node': node, 'role': 'fit', 'purpose': purpose, 'original_model': model, 'revision': identity['revision'],
            'inputs': snapshot, 'review_sha256': review_sha, 'training_admitted': False,
            'units': [admission.identity(g, purpose) for g in selected],
            'source_commit': common.git('rev-parse', 'HEAD'), 'code': common.code_sha256(['admission.py', 'rerun.py'])}
    if node == 'L01':
        plan.update(layers=config['num_hidden_layers'], hidden_size=config['hidden_size'],
                    window_sizes=[2, 3, 4], extra_visits=1, controls=['off', 'direct', 'equal_compute_nonloop'],
                    selection='fit perturbation only', teacher_required=False)
        return plan, []
    from transformers import AutoTokenizer
    from mtpruning.corpus import build_prompt
    tokenizer = AutoTokenizer.from_pretrained(hf, local_files_only=True)
    budget_path = results / 'P01' / 'budget.json'
    budget = common.read_json(budget_path)
    pin = common.sha256_file(budget_path)
    if pin != common.read_json(results / 'P01' / 'hf7-nf4.worker_receipt.json')['budget']['sha256']:
        raise RuntimeError('budget drift')
    plan.update(budget_sha256=pin, arm='hf7-nf4', adapter=None, seed=0, greedy=True)
    prompts = []
    for group in selected:
        for row in group:
            d = row['direction']
            content = build_prompt(*d.split('-'), row['source'])[0]
            prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': content}],
                                                   tokenize=True, add_generation_prompt=True)
            prompt = prompt if isinstance(prompt, list) else prompt['input_ids']
            if prompt != tokens[row['id']]:
                raise RuntimeError('source-only prompt mismatch')
            count = p01_budget.source_tokens(tokenizer, row['source'])
            cap = min(p01_budget.budget(count, budget['models'][model][d]['slope']), p01_budget.CONTEXT - len(prompt))
            if cap < 1:
                raise RuntimeError('no room for output')
            prompts.append((row['id'], prompt, cap))
    return plan, prompts


def intact(prior, key, plan_sha):
    """A stored candidate is what it says: its id, the plan it was generated under, and a text that hashes to the
    digest it carries. A file without its text is old or damaged, not a key error (finding of review 6432369045)."""
    return (isinstance(prior, dict) and prior.get('id') == key and prior.get('plan_sha256') == plan_sha
            and isinstance(prior.get('text'), str) and prior.get('text_sha256') == common.text_sha(prior['text']))


def run_teacher(plan, prompts, directory, plan_sha, limit):
    """Caller holds the #27 GPU lease. Completed rows are immutable and resumable."""
    import torch
    import p01_hf
    from transformers import AutoTokenizer
    todo = []
    for key, ids, cap in prompts:
        path = directory / (common.sha(key) + '.json')
        if path.exists():
            if not intact(common.read_json(path), key, plan_sha):
                raise RuntimeError('old or damaged candidate')
            continue
        todo.append((key, ids, cap, path))
    if not todo:
        return 0
    name = plan['original_model']
    hf = Path(p01_budget.HF[name])
    identity = common.read_json(common.RESULTS / 'P01' / 'identity.json')['models'][name]
    for filename, info in identity['weights'].items():
        if common.sha256_file(hf / filename) != info['sha256']:
            raise RuntimeError('teacher weights changed')
    tokenizer = AutoTokenizer.from_pretrained(hf, local_files_only=True)
    torch.manual_seed(0)
    model = p01_hf.load('hf7-nf4')
    eos = p01_hf.as_list(model.generation_config.eos_token_id)
    pad = model.generation_config.pad_token_id or tokenizer.pad_token_id or eos[0]
    with torch.inference_mode():
        for key, ids, cap, path in todo[:limit]:
            x = torch.tensor([ids], device='cuda', dtype=torch.long)
            seq = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=cap,
                                 do_sample=False, repetition_penalty=1.0, num_beams=1, pad_token_id=pad)
            output = seq[0, len(ids):].tolist()
            text = tokenizer.decode(output, skip_special_tokens=True)
            data = {'id': key, 'plan_sha256': plan_sha, 'text': text, 'text_sha256': common.text_sha(text),
                    'finish': p01_hf.finish_of(output, cap, eos)[0], 'tokens': len(output), 'cap': cap,
                    'status': 'CANDIDATE_ONLY'}
            with tempfile.TemporaryDirectory(dir=directory) as temp:
                staged = Path(temp) / 'new'
                common.write_new(staged, data)
                os.link(staged, path)
    return min(limit, len(todo))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('node', choices=MODELS)
    cli.add_argument('--data-root', type=Path, default=admission.ROOT)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--per-direction', type=int, default=0, help='units per direction, zero takes all admitted')
    cli.add_argument('--generate', type=int, default=0, help='K01 only, maximum new candidates inside a #27 lease')
    cli.add_argument('--purpose', choices=('teacher_source', 'loop'), help='K01 only: the fit rows the teacher translates')
    args = cli.parse_args()
    if args.generate < 0 or (args.generate and args.node != 'K01'):
        cli.error('generation applies only to a positive K01 batch')
    plan, prompts = prepare(args.node, args.data_root, args.per_direction, args.purpose)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = args.out / 'plan.json'
    if path.exists():
        if common.read_json(path) != plan:
            raise RuntimeError('plan changed, use a new output directory')
    else:
        common.write_new(path, plan)
    digest = common.sha256_file(path)
    made = run_teacher(plan, prompts, args.out, digest, args.generate) if args.generate else 0
    print(json.dumps({'node': args.node, 'plan_sha256': digest, 'units': len(plan['units']),
                      'generated_now': made, 'training_admitted': False}))


if __name__ == '__main__':
    main()
