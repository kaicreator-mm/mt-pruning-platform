"""F01: the 1.8B fine-tuned on the SFT fit pairs of D03, with the checkpoint chosen on the cal rows.
GPU, under the #27 lease, after f01_plan.py has registered the arm.

  python -I -B scripts/r39_specialization/f01_sft/f01_train.py --arm attention --out DIR

Each step holds both directions in equal numbers, sorted by length inside a direction so that a
step pads little. A step is run as micro-batches of `microbatch_rows` rows with the losses scaled by
their supervised tokens: the loss of the step is still the token-mean cross-entropy over the
translation and the end token, and the logits of one micro-batch stay inside the memory of the GPU
(the first run of this node, 16 rows of up to 1024 tokens in one forward, ran out of memory on them). Under the
weighting `direction` the loss of a step is instead the mean over the two directions of the token-mean
cross-entropy of each direction, so that the direction of short answers weighs as much as the other; the cal
reading that selects the checkpoint follows the same weighting. At the registered checkpoints the cal rows are read and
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
import admission  # noqa: E402
import common  # noqa: E402
import p02_path  # noqa: E402

NODE = 'F01'
MODEL = 'hy-mt3-1.8b'
MODELS = {'hy-mt3-1.8b': 'hf18-fp16', 'hy-mt3-7b': 'hf7-nf4'}    # the runtime arm of each capacity
LORA = {'r': 16, 'lora_alpha': 32, 'lora_dropout': 0.0}
MODULES = {'attention': ('q_proj', 'k_proj', 'v_proj', 'o_proj'),
           'attention-ffn': ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')}
RECIPE = {'optimizer': 'AdamW', 'lr': 1e-4, 'weight_decay': 0.0, 'warmup_share': 0.05,
          'decay': 'cosine from the learning rate to a tenth of it', 'epochs': 3, 'rows_per_direction_per_step': 8,
          'gradient_clip': 1.0, 'seed': 0, 'max_sequence': 1024, 'cal_every': 60, 'gradient_checkpointing': True,
          'microbatch_rows': 4,
          'precision': 'float16 base, float32 adapters',
          'loss': 'token-mean cross-entropy of the step over the translation and the end token; every step holds '
                  'both directions in equal numbers', 'loss_weighting': 'tokens'}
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
    accepted, facts['sft_review_sha256'] = admission.admitted(data_root, 'sft')
    allowed = {row['id'] for row in accepted}
    if {row['direction'] for row in accepted} != set(common.DIRECTIONS):
        raise RuntimeError('both directions require admitted SFT fit rows')
    tokens = {row['id']: row for row in common.read_jsonl(Path(data_root) / 'd03-v2' / names[1])}
    rows = []
    for row in common.read_jsonl(Path(data_root) / 'd03-v2' / names[0]):
        if row['state'] != 'IN_DATASET' or row['role'] == 'dev_probe':
            continue
        if row['role'] == 'fit' and row['id'] not in allowed:
            continue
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


def direction_piece(logits, labels, index, count):
    """One direction's share of the loss of a step under the weighting `direction`: the summed cross-entropy of
    its rows, over the supervised tokens of the direction in the whole step and the number of directions."""
    import torch
    summed = torch.nn.functional.cross_entropy(logits[index][:, :-1].reshape(-1, logits.shape[-1]).float(),
                                               labels[index][:, 1:].reshape(-1), ignore_index=-100, reduction='sum')
    return summed / count


def backward_step(peft, rows, pad, device, size, weighting='tokens'):
    """The gradients of one step over its micro-batches; the loss of the step is the token-mean cross-entropy,
    or under the weighting `direction` the mean over the directions of the token-mean of each direction."""
    if weighting not in ('tokens', 'direction'):
        raise RuntimeError('unknown loss weighting %r' % weighting)
    counted = {d: supervised_tokens([r for r in rows if r['direction'] == d]) for d in common.DIRECTIONS}
    if weighting == 'direction' and not all(counted.values()):
        raise RuntimeError('a step without rows of a direction cannot weigh the directions alike')
    total, loss = sum(counted.values()), 0.0
    for part in parts(rows, size):
        batch = p02_path.tensors(part, pad, device)
        output = peft(**batch)
        if weighting == 'tokens':
            share = supervised_tokens(part) / total
            (output.loss * share).backward()
            loss += float(output.loss.detach()) * share
            continue
        piece = 0.0
        for direction, count in counted.items():
            index = [n for n, r in enumerate(part) if r['direction'] == direction]
            if index:
                piece = piece + direction_piece(output.logits, batch['labels'], index, len(counted) * count)
        piece.backward()
        loss += float(piece.detach())
    return loss


def cal_reading(model, cal, pad, device, weighting='tokens'):
    """The cal rows at a checkpoint: the pooled token-mean cross-entropy, that of each direction, and the
    reading the selection reads, which follows the weighting of the recipe."""
    pooled = cross_entropy(model, cal, pad, device=device)
    by_direction = {d: cross_entropy(model, [r for r in cal if r['direction'] == d], pad, device=device)
                    for d in common.DIRECTIONS}
    return {'cal_cross_entropy': pooled, 'cal_by_direction': by_direction,
            'selection_reading': pooled if weighting == 'tokens' else sum(by_direction.values()) / len(by_direction)}


def wrap(model, modules, model_name=MODEL):
    """The base with LoRA adapters on the named projections, ready for gradient checkpointing; a
    quantized base goes through the preparation peft asks of it."""
    from peft import LoraConfig, get_peft_model
    if p02_path.ARMS[MODELS[model_name]]['quantization']:
        return p02_path.lora_model(MODELS[model_name], model, modules)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    return get_peft_model(model, LoraConfig(r=LORA['r'], lora_alpha=LORA['lora_alpha'], lora_dropout=LORA['lora_dropout'],
                                            bias='none', task_type='CAUSAL_LM', target_modules=modules))


def train(arm, out, plan, data_root='/home/cc/.cache/mt-pruning/r39-r1-data', loader=None, pad=None, device=None,
          model=MODEL, node=NODE):
    """One run of a registered plan: F02 trains the 7B with the same code, data and recipe family."""
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer
    out = Path(out)
    if out.exists():
        raise SystemExit('output directory exists; not repeated: %s' % out)
    code = {'code_commit': common.git('rev-parse', 'HEAD'),        # read before anything runs: what the receipt names is what ran
            'code_sha256': common.code_sha256(['f01_sft/f01_train.py'])}
    on_gpu = torch.cuda.is_available() if device is None else str(device).startswith('cuda')
    device = device or ('cuda' if on_gpu else 'cpu')
    recipe = plan['recipe']
    rows, facts = sft_rows(data_root, model)
    if facts != plan['data']['inputs']:
        raise RuntimeError('the dataset is not the one the plan registered')
    steps = steps_of(rows, recipe)
    if len(steps) != plan['steps']['total']:
        raise RuntimeError('%d steps against the %d the plan registered' % (len(steps), plan['steps']['total']))
    cal = sorted((r for r in rows if r['role'] == 'cal' and r['length'] <= recipe['max_sequence']), key=lambda r: r['length'])
    probe = [next(r for r in cal if r['direction'] == d) for d in common.DIRECTIONS]
    if pad is None:
        pad = AutoTokenizer.from_pretrained(p01_budget.HF[model]).pad_token_id
    torch.manual_seed(recipe['seed'])
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    loader = loader or (lambda: p02_path.load(MODELS[model]))
    base = loader()
    modules = [name for name in p02_path.attention_modules(base) + mlp_modules(base) if name.rsplit('.', 1)[-1] in MODULES[arm]]
    peft = wrap(base, modules, model)
    trainable = sum(p.numel() for p in peft.parameters() if p.requires_grad)
    with peft.disable_adapter():
        reference = p02_path.answer(peft, p02_path.tensors(probe, pad, device))
    weighting = recipe.get('loss_weighting', 'tokens')
    cal_before = cal_reading(peft, cal, pad, device, weighting)
    parameters = [p for p in peft.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=recipe['lr'], weight_decay=recipe['weight_decay'])
    warmup, total = plan['steps']['warmup'], plan['steps']['total']
    checkpoints, log = set(plan['steps']['checkpoints']), []
    (out / 'checkpoints').mkdir(mode=0o700, parents=True)
    readings = [dict(cal_before, step=0)]
    peft.train()
    for index, batch_rows in enumerate(steps, 1):
        if on_gpu:
            torch.cuda.synchronize()
        tick = time.perf_counter()
        rate = lr_at(index - 1, total, warmup, recipe['lr'])
        for group in optimizer.param_groups:
            group['lr'] = rate
        optimizer.zero_grad(set_to_none=True)
        loss = backward_step(peft, batch_rows, pad, device, recipe['microbatch_rows'], weighting)
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, recipe['gradient_clip']))
        optimizer.step()
        if on_gpu:
            torch.cuda.synchronize()
        log.append({'step': index, 'loss': loss, 'gradient_norm': norm, 'lr': rate,
                    'tokens': sum(r['length'] for r in batch_rows),
                    'supervised_tokens': sum(sum(label != -100 for label in r['labels']) for r in batch_rows),
                    'seconds': time.perf_counter() - tick})
        if index in checkpoints:
            peft.save_pretrained(str(out / 'checkpoints' / ('step-%05d' % index)))
            readings.append(dict(cal_reading(peft, cal, pad, device, weighting), step=index,
                                 train_seconds_so_far=sum(entry['seconds'] for entry in log)))
            peft.train()
            print(json.dumps(readings[-1]), flush=True)
    selected = min(readings[1:], key=lambda r: (round(r['selection_reading'], 9), -r['step']))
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
    reloaded = PeftModel.from_pretrained(p02_path.prepare(MODELS[model], loader()), str(chosen)).eval()
    reload = p02_path.compare(p02_path.answer(reloaded, p02_path.tensors(probe, pad, device)), trained)
    del reloaded
    gc.collect()
    shutil.copytree(chosen, out / 'candidate')
    first, last = log[0]['loss'], sum(e['loss'] for e in log[-10:]) / 10
    value = {
        'node': node, 'part': 'sft_training', 'arm': arm, 'model': model, 'runtime_arm': MODELS[model], 'status': 'TRAINED',
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': code['code_commit'],
        'code_sha256': code['code_sha256'], 'host': common.host_facts(),
        'plan': {'file': 'plan-%s.json' % plan['name'],
                 'sha256': common.sha256_file(common.RESULTS / node / ('plan-%s.json' % plan['name']))},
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
                   'cal_cross_entropy_lower_than_the_base': selected['cal_cross_entropy'] < cal_before['cal_cross_entropy'],
                   'selection_reading_lower_than_the_base': selected['selection_reading'] < cal_before['selection_reading']},
        'actual_training_updates': total, 'actual_training_tokens': sum(e['supervised_tokens'] for e in log),
        'wall_seconds': time.perf_counter() - started, 'log': log,
        'scope': 'R39_DENSE_R1_%s_SFT_TRAINING_NOT_A_QUALITY_RESULT' % node,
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
