"""F01: the 1.8B fine-tuned on the SFT fit pairs of D03, with the checkpoint chosen on the cal rows.
GPU, under the #27 lease, after f01_plan.py has registered the arm.

  python -I -B scripts/r39_specialization/f01_sft/f01_train.py --arm attention --out DIR

Each step holds both directions in equal numbers, sorted by length inside a direction so that a
step pads little. A step is run as micro-batches of `microbatch_rows` rows with the losses scaled by
their supervised tokens: the loss of the step is still the token-mean cross-entropy over the
translation and the end token, and the logits of one micro-batch stay inside the memory of the GPU
(the first run of this node, 16 rows of up to 1024 tokens in one forward, ran out of memory on them). At the registered checkpoints the token-mean cross-entropy on the cal rows is read and
the adapters are saved; the checkpoint with the lowest cal reading is the candidate. The candidate
is then checked the way P02 checked the path: adapters off equal the base token for token, and the
saved adapters on a fresh base reproduce the trained answers. Raw text and token ids stay on the V100.
"""
import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', NODES / 'p02_smoke'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import p01_budget  # noqa: E402
import common  # noqa: E402
import p02_path  # noqa: E402

NODE = 'F01'
MODEL = 'hy-mt3-1.8b'
LORA = {'r': 16, 'lora_alpha': 32, 'lora_dropout': 0.0}
MODULES = {'attention': ('q_proj', 'k_proj', 'v_proj', 'o_proj'),
           'attention-ffn': ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')}
RECIPE = {'optimizer': 'AdamW', 'lr': 1e-4, 'weight_decay': 0.0, 'warmup_share': 0.05,
          'decay': 'cosine from the learning rate to a tenth of it', 'epochs': 3, 'rows_per_direction_per_step': 8,
          'gradient_clip': 1.0, 'seed': 0, 'max_sequence': 1024, 'cal_every': 60, 'gradient_checkpointing': True,
          'microbatch_rows': 4,
          'precision': 'float16 base, float32 adapters',
          'loss': 'token-mean cross-entropy of the step over the translation and the end token; every step holds '
                  'both directions in equal numbers'}
ROLES = ('fit', 'cal', 'dev_probe')


def sft_rows(data_root, model=MODEL):
    """The SFT pairs of D03 by role with their tokens; the D03 files are checked against its receipt."""
    receipt = common.read_json(common.RESULTS / 'D03' / 'receipt.json')
    names = ('rows.jsonl', 'tokens-%s.jsonl' % model)
    facts = {}
    for name in names:
        digest = common.sha256_file(Path(data_root) / 'd03-v2' / name)
        if digest != receipt['snapshot'][name]['sha256']:
            raise RuntimeError('D03 output changed since its receipt: %s' % name)
        facts[name] = digest
    tokens = {row['id']: row for row in common.read_jsonl(Path(data_root) / 'd03-v2' / names[1])}
    rows = []
    for row in common.read_jsonl(Path(data_root) / 'd03-v2' / names[0]):
        if row['kind'] == 'pair' and row['track'] in p01_budget.SFT_TRACKS and row['role'] in ROLES and row['id'] in tokens:
            token = tokens[row['id']]
            prompt, response = token['prompt_ids'], token['response_ids']
            rows.append({'id': row['id'], 'track': row['track'], 'role': row['role'], 'direction': row['direction'],
                         'input_ids': prompt + response, 'labels': [-100] * len(prompt) + list(response),
                         'length': len(prompt) + len(response)})
    return rows, facts


def steps_of(rows, recipe):
    """The steps: per epoch a fresh sample of each direction, sorted by length, cut into chunks, the
    order of the steps shuffled; every step holds both directions in equal numbers."""
    rng = random.Random(recipe['seed'])
    size, limit = recipe['rows_per_direction_per_step'], recipe['max_sequence']
    fit = {d: sorted((r for r in rows if r['role'] == 'fit' and r['direction'] == d and r['length'] <= limit),
                     key=lambda r: r['length']) for d in common.DIRECTIONS}
    per_epoch = min(len(v) for v in fit.values()) // size
    steps = []
    for epoch in range(recipe['epochs']):
        chunks = {}
        for direction in common.DIRECTIONS:
            sample = sorted(rng.sample(fit[direction], per_epoch * size), key=lambda r: r['length'])
            chunks[direction] = [sample[n * size:(n + 1) * size] for n in range(per_epoch)]
        epoch_steps = [chunks['zh-my'][n] + chunks['my-zh'][n] for n in range(per_epoch)]
        rng.shuffle(epoch_steps)
        steps += epoch_steps
    return steps


def lr_at(step, total, warmup, lr):
    """The learning rate of a step: linear warm-up, then cosine to a tenth."""
    if step < warmup:
        return lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def cross_entropy(model, rows, pad, size=4, device='cuda'):
    """The token-mean cross-entropy of rows under eval, longest first in batches of `size`."""
    import torch
    model.eval()
    total = count = 0.0
    with torch.inference_mode():
        for start in range(0, len(rows), size):
            batch = rows[start:start + size]
            supervised = sum(sum(label != -100 for label in row['labels']) for row in batch)
            total += float(model(**p02_path.tensors(batch, pad, device)).loss) * supervised
            count += supervised
    return total / count


def parts(rows, size):
    """Consecutive runs of rows of a step, each a micro-batch."""
    return [rows[start:start + size] for start in range(0, len(rows), size)]


def supervised_tokens(rows):
    return sum(sum(label != -100 for label in row['labels']) for row in rows)


def backward_step(peft, rows, pad, device, size):
    """The gradients of one step over its micro-batches; the token-mean loss of the whole step."""
    total = supervised_tokens(rows)
    loss = 0.0
    for part in parts(rows, size):
        output = peft(**p02_path.tensors(part, pad, device))
        share = supervised_tokens(part) / total
        (output.loss * share).backward()
        loss += float(output.loss.detach()) * share
    return loss


def wrap(model, modules):
    """The base with LoRA adapters on the named projections, ready for gradient checkpointing."""
    from peft import LoraConfig, get_peft_model
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    return get_peft_model(model, LoraConfig(r=LORA['r'], lora_alpha=LORA['lora_alpha'], lora_dropout=LORA['lora_dropout'],
                                            bias='none', task_type='CAUSAL_LM', target_modules=modules))


def train(arm, out, plan, data_root='/home/cc/.cache/mt-pruning/r39-r1-data', loader=None, pad=None, device=None):
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer
    out = Path(out)
    if out.exists():
        raise SystemExit('output directory exists; not repeated: %s' % out)
    on_gpu = torch.cuda.is_available() if device is None else str(device).startswith('cuda')
    device = device or ('cuda' if on_gpu else 'cpu')
    recipe = plan['recipe']
    rows, facts = sft_rows(data_root)
    if facts != plan['data']['inputs']:
        raise RuntimeError('the dataset is not the one the plan registered')
    steps = steps_of(rows, recipe)
    if len(steps) != plan['steps']['total']:
        raise RuntimeError('%d steps against the %d the plan registered' % (len(steps), plan['steps']['total']))
    cal = sorted((r for r in rows if r['role'] == 'cal' and r['length'] <= recipe['max_sequence']), key=lambda r: r['length'])
    probe = [next(r for r in cal if r['direction'] == d) for d in common.DIRECTIONS]
    if pad is None:
        pad = AutoTokenizer.from_pretrained(p01_budget.HF[MODEL]).pad_token_id
    torch.manual_seed(recipe['seed'])
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    loader = loader or (lambda: p02_path.load('hf18-fp16'))
    base = loader()
    modules = [name for name in p02_path.attention_modules(base) + mlp_modules(base) if name.rsplit('.', 1)[-1] in MODULES[arm]]
    peft = wrap(base, modules)
    trainable = sum(p.numel() for p in peft.parameters() if p.requires_grad)
    with peft.disable_adapter():
        reference = p02_path.answer(peft, p02_path.tensors(probe, pad, device))
    cal_before = cross_entropy(peft, cal, pad, device=device)
    parameters = [p for p in peft.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=recipe['lr'], weight_decay=recipe['weight_decay'])
    warmup, total = plan['steps']['warmup'], plan['steps']['total']
    checkpoints, log = set(plan['steps']['checkpoints']), []
    (out / 'checkpoints').mkdir(mode=0o700, parents=True)
    readings = [{'step': 0, 'cal_cross_entropy': cal_before}]
    peft.train()
    for index, batch_rows in enumerate(steps, 1):
        if on_gpu:
            torch.cuda.synchronize()
        tick = time.perf_counter()
        rate = lr_at(index - 1, total, warmup, recipe['lr'])
        for group in optimizer.param_groups:
            group['lr'] = rate
        optimizer.zero_grad(set_to_none=True)
        loss = backward_step(peft, batch_rows, pad, device, recipe['microbatch_rows'])
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, recipe['gradient_clip']))
        optimizer.step()
        if on_gpu:
            torch.cuda.synchronize()
        log.append({'step': index, 'loss': float(loss.detach()), 'gradient_norm': norm, 'lr': rate,
                    'tokens': sum(r['length'] for r in batch_rows),
                    'supervised_tokens': sum(sum(label != -100 for label in r['labels']) for r in batch_rows),
                    'seconds': time.perf_counter() - tick})
        if index in checkpoints:
            peft.save_pretrained(str(out / 'checkpoints' / ('step-%05d' % index)))
            readings.append({'step': index, 'cal_cross_entropy': cross_entropy(peft, cal, pad, device=device),
                             'train_seconds_so_far': sum(entry['seconds'] for entry in log)})
            peft.train()
            print(json.dumps(readings[-1]), flush=True)
    selected = min(readings[1:], key=lambda r: (round(r['cal_cross_entropy'], 9), -r['step']))
    chosen = out / 'checkpoints' / ('step-%05d' % selected['step'])
    if selected['step'] != total:                      # bring the selected adapters back into memory
        peft.load_adapter(str(chosen), adapter_name='selected')
        peft.set_adapter('selected')
    trained = p02_path.answer(peft, p02_path.tensors(probe, pad, device))
    with peft.disable_adapter():
        off = p02_path.compare(p02_path.answer(peft, p02_path.tensors(probe, pad, device)), reference)
    del peft, base
    import gc
    gc.collect()
    if on_gpu:
        torch.cuda.empty_cache()
    reloaded = PeftModel.from_pretrained(loader(), str(chosen)).eval()
    reload = p02_path.compare(p02_path.answer(reloaded, p02_path.tensors(probe, pad, device)), trained)
    del reloaded
    gc.collect()
    shutil.copytree(chosen, out / 'candidate')
    first, last = log[0]['loss'], sum(e['loss'] for e in log[-10:]) / 10
    value = {
        'node': NODE, 'part': 'sft_training', 'arm': arm, 'status': 'TRAINED',
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(['f01_sft/f01_train.py']), 'host': common.host_facts(),
        'plan': {'file': 'plan-%s.json' % plan['name'], 'sha256': common.sha256_file(common.RESULTS / NODE / ('plan-%s.json' % plan['name']))},
        'environment': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'device': device,
                        'gpu': torch.cuda.get_device_name(0) if on_gpu else None,
                        'bf16_in_hardware': bool(torch.cuda.is_bf16_supported(including_emulation=False)) if on_gpu else None,
                        'peak_allocated_mib': (torch.cuda.max_memory_allocated() >> 20) if on_gpu else None},
        'recipe': recipe, 'modules_wrapped': len(modules), 'trainable_parameters': trainable,
        'data': {'inputs': facts, 'rows_trained_on': len({r['id'] for step in steps for r in step}),
                 'steps': total, 'tokens_seen': sum(e['tokens'] for e in log),
                 'supervised_tokens': sum(e['supervised_tokens'] for e in log), 'cal_rows': len(cal)},
        'training_quality': {'loss_first_step': first, 'loss_mean_last_10': last,
                             'gradient_norm_min': min(e['gradient_norm'] for e in log),
                             'gradient_norm_max': max(e['gradient_norm'] for e in log),
                             'seconds_per_step': sum(e['seconds'] for e in log) / len(log)},
        'cal_readings': readings, 'selected': dict(selected, path=str(chosen)),
        'off': off, 'reload': reload,
        'checks': {'off_equals_the_base_token_for_token': p02_path.close(off),
                   'reload_reproduces_the_trained_answers': p02_path.close(reload),
                   'cal_cross_entropy_lower_than_the_base': selected['cal_cross_entropy'] < cal_before},
        'actual_training_updates': total, 'actual_training_tokens': sum(e['supervised_tokens'] for e in log),
        'wall_seconds': time.perf_counter() - started, 'log': log,
        'scope': 'R39_DENSE_R1_F01_SFT_TRAINING_NOT_A_QUALITY_RESULT',
    }
    common.write_new(out / 'train_receipt.json', value)
    return value


def mlp_modules(model):
    return [name for name, module in model.named_modules()
            if name.rsplit('.', 1)[-1] in ('gate_proj', 'up_proj', 'down_proj')]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=sorted(MODULES), default='attention')
    parser.add_argument('--plan', help='the registered plan by name (default: the arm)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--data-root', default='/home/cc/.cache/mt-pruning/r39-r1-data')
    args = parser.parse_args()
    plan = common.read_json(common.RESULTS / NODE / ('plan-%s.json' % (args.plan or args.arm)))
    if plan['status'] != 'REGISTERED_BEFORE_TRAINING':
        raise SystemExit('the plan of the arm is not registered')
    value = train(args.arm, args.out, plan, args.data_root)
    print(json.dumps({k: value[k] for k in ('arm', 'status', 'checks', 'selected', 'training_quality', 'actual_training_tokens',
                                            'wall_seconds')}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
