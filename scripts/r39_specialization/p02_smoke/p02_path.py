"""P02: is there a real fine-tuning path for each model on this GPU. One arm per run, under the #27 lease.

  python -I -B scripts/r39_specialization/p02_smoke/p02_path.py --arm hf18-fp16 --out DIR

The V100 has no BF16 and no FlashAttention: the 1.8B is loaded in float16 with float32 adapters, the
7B as NF4 weights in float16 compute with float32 adapters. What is measured, in this order:

1. the base answers one probe batch with the adapters off: the reference for every later comparison,
   and the adapters at their zero start leave that answer unchanged;
2. real training: LoRA on the attention projections, AdamW, a few optimizer steps over a batch of
   SFT fit pairs of D03 with the loss on the translation and the end token only: the loss, the
   gradient norm, that the adapters moved and the frozen weights did not, the time and the memory;
3. OFF: with the adapters disabled the probe answers equal the base, token for token;
4. ON: the adapters change the probe answers, and the loss on the training batch is lower than
   before the steps;
5. reload: the adapter saved and loaded onto a fresh base reproduces the trained answers.

The arm is USABLE when every check holds. exercise() is device neutral, so a tiny model on the CPU
runs the same path in the tests. Raw text and token ids stay on the V100.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
SCRIPTS = NODES.parent
REPO = SCRIPTS.parent
for _p in (NODES, HERE.parent / 'p01_baseline', REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import p01_budget  # noqa: E402  the HF directories, the operator
import admission  # noqa: E402
import common  # noqa: E402

NODE = 'P02'
ARMS = {
    'hf18-fp16': {'model': 'hy-mt3-1.8b', 'meaning': 'HUNYUAN_MT3_1_8B_HF_FLOAT16_LORA', 'quantization': None},
    'hf7-nf4': {'model': 'hy-mt3-7b', 'meaning': 'HUNYUAN_MT3_7B_HF_NF4_FLOAT16_COMPUTE_QLORA',
                'quantization': {'bnb_4bit_quant_type': 'nf4', 'bnb_4bit_use_double_quant': True}},
}
ATTENTION = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'query_key_value')
LORA = {'r': 16, 'lora_alpha': 32, 'lora_dropout': 0.0, 'lr': 1e-4, 'steps': 3, 'seed': 0,
        'max_sequence': 384, 'rows_per_direction': 4, 'gradient_clip': 1.0}
TOLERANCE = 0.01                 # logits: a difference at most this large, and the same argmax everywhere


def fit_rows(data_root, model):
    """SFT fit pairs of D03 with their tokens under one model: the shortest `rows_per_direction` per direction."""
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
    chosen = []
    for direction in common.DIRECTIONS:
        pairs = [row for row in common.read_jsonl(Path(data_root) / 'd03-v2' / names[0])
                 if row['kind'] == 'pair' and row['track'] in p01_budget.SFT_TRACKS and row['role'] == 'fit'
                 and row['direction'] == direction and row['id'] in tokens and row['id'] in allowed]
        pairs = [row for row in pairs
                 if len(tokens[row['id']]['prompt_ids']) + len(tokens[row['id']]['response_ids']) <= LORA['max_sequence']]
        for row in sorted(pairs, key=lambda r: r['id'])[:LORA['rows_per_direction']]:
            token = tokens[row['id']]
            chosen.append({'id': row['id'], 'direction': direction, 'track': row['track'],
                           'input_ids': token['prompt_ids'] + token['response_ids'],
                           'labels': [-100] * len(token['prompt_ids']) + list(token['response_ids'])})
    if len(chosen) != len(common.DIRECTIONS) * LORA['rows_per_direction']:
        raise RuntimeError('not enough admitted rows within the smoke budget')
    return chosen, facts


def tensors(rows, pad, device='cuda'):
    """The rows as one padded batch; the loss sees the translation and the end token only."""
    import torch
    width = max(len(row['input_ids']) for row in rows)
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    labels = torch.full((len(rows), width), -100, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for index, row in enumerate(rows):
        n = len(row['input_ids'])
        ids[index, :n], labels[index, :n], mask[index, :n] = torch.tensor(row['input_ids']), torch.tensor(row['labels']), 1
    return {'input_ids': ids.to(device), 'attention_mask': mask.to(device), 'labels': labels.to(device)}


def attention_modules(model):
    """The attention projections of the model by their last name, among the modules LoRA can wrap."""
    names = []
    for name, module in model.named_modules():
        weight = getattr(module, 'weight', None)
        if name.rsplit('.', 1)[-1] in ATTENTION and weight is not None and callable(getattr(weight, 'dim', None)) \
                and weight.dim() == 2:
            names.append(name)
    return sorted(names)


def fingerprint(model):
    """Two sums over every frozen weight: equal before and after training when the base did not move."""
    total = absolute = 0.0
    for parameter in model.parameters():
        if not parameter.requires_grad:
            for chunk in parameter.detach().flatten().split(1 << 24):      # no copy of a whole tensor in double
                total += float(chunk.double().sum())
                absolute += float(chunk.double().abs().sum())
    return [round(total, 3), round(absolute, 3)]


def answer(model, batch):
    """The logits of a batch under eval, as a float32 copy on the CPU."""
    import torch
    model.eval()
    with torch.inference_mode():
        return model(**batch).logits.float().cpu()


def compare(left, right):
    """How far two logit tensors are apart, and whether they pick the same token everywhere."""
    difference = (left - right).abs()
    return {'max_abs': float(difference.max()), 'mean_abs': float(difference.mean()),
            'same_argmax': int((left.argmax(-1) == right.argmax(-1)).sum()), 'positions': left.shape[0] * left.shape[1]}


def close(facts):
    return facts['max_abs'] <= TOLERANCE and facts['same_argmax'] == facts['positions']


def load(arm):
    """The base model from its HF weights, in the precision of the arm."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    kwargs = {'dtype': torch.float16, 'device_map': {'': 0}, 'trust_remote_code': False, 'local_files_only': True}
    if ARMS[arm]['quantization']:
        spec = ARMS[arm]['quantization']
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type=spec['bnb_4bit_quant_type'], bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=spec['bnb_4bit_use_double_quant'])
    return AutoModelForCausalLM.from_pretrained(p01_budget.HF[ARMS[arm]['model']], **kwargs)


def prepare(arm, model):
    """A base as the training path holds it. The preparation peft asks of a quantized base casts every parameter that
    is not quantized to float32, so the layer norms of a trained 4-bit model run in float32 while those of a base
    loaded for inference stay in float16: the two are not compared as if they were one path."""
    from peft import prepare_model_for_kbit_training
    if not ARMS[arm]['quantization']:
        return model
    return prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                           gradient_checkpointing_kwargs={'use_reentrant': False})


def lora_model(arm, model, modules):
    """The base with LoRA adapters on its attention projections, ready for gradient checkpointing."""
    from peft import LoraConfig, get_peft_model
    if ARMS[arm]['quantization']:
        model = prepare(arm, model)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    config = LoraConfig(r=LORA['r'], lora_alpha=LORA['lora_alpha'], lora_dropout=LORA['lora_dropout'], bias='none',
                        task_type='CAUSAL_LM', target_modules=modules)
    return get_peft_model(model, config)


def adapter_norm(peft):
    import torch
    return float(sum(p.detach().float().norm() ** 2 for name, p in peft.named_parameters() if 'lora_B' in name))


def train(peft, batch, on_gpu=True):
    """The optimizer steps: loss, gradient norm, time and memory of each."""
    import torch
    torch.manual_seed(LORA['seed'])
    parameters = [p for p in peft.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=LORA['lr'])
    steps = []
    peft.train()
    for step in range(LORA['steps']):
        if on_gpu:
            torch.cuda.synchronize()
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = peft(**batch).loss
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, LORA['gradient_clip']))
        before = adapter_norm(peft)
        optimizer.step()
        if on_gpu:
            torch.cuda.synchronize()
        steps.append({'step': step + 1, 'loss': float(loss.detach()), 'gradient_norm': norm,
                      'parameters_with_gradient': sum(p.grad is not None for p in parameters),
                      'adapter_b_norm_before': before, 'adapter_b_norm_after': adapter_norm(peft),
                      'seconds': time.perf_counter() - started,
                      'peak_allocated_mib': (torch.cuda.max_memory_allocated() >> 20) if on_gpu else None})
    return steps


def loss_on(peft, batch):
    import torch
    peft.train()
    with torch.inference_mode():
        return float(peft(**batch).loss)


def exercise(arm, loader, pad, rows, out, device='cuda', inputs=None):
    """The whole path over one arm: checks, steps and readings; the receipt is written once."""
    import torch
    from peft import PeftModel
    if ARMS[arm]['quantization']:
        import bitsandbytes
    out = Path(out)
    if out.exists():
        raise SystemExit('output directory exists; not repeated: %s' % out)
    code = {'code_commit': common.git('rev-parse', 'HEAD'),        # read before anything runs: what the receipt names is what ran
            'code_sha256': common.code_sha256(['p02_smoke/p02_path.py'])}
    spec = ARMS[arm]
    on_gpu = str(device).startswith('cuda')
    torch.manual_seed(LORA['seed'])
    if len(rows) != 2 * LORA['rows_per_direction']:
        raise RuntimeError('%d rows for the batch, %d needed' % (len(rows), 2 * LORA['rows_per_direction']))
    batch, probe = tensors(rows, pad, device), tensors([rows[0], rows[LORA['rows_per_direction']]], pad, device)
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    base = loader()
    load_seconds = time.perf_counter() - started
    modules = attention_modules(base)
    if not modules:
        raise RuntimeError('no attention projection found among the modules LoRA can wrap')
    peft = lora_model(arm, base, modules)
    trainable = sum(p.numel() for p in peft.parameters() if p.requires_grad)
    frozen_before = fingerprint(peft)
    with peft.disable_adapter():
        reference = answer(peft, probe)
    at_zero = compare(answer(peft, probe), reference)             # adapters on, still at their zero start
    steps = train(peft, batch, on_gpu)
    frozen_after = fingerprint(peft)
    with peft.disable_adapter():
        off = compare(answer(peft, probe), reference)
    trained = answer(peft, probe)
    on = compare(trained, reference)
    loss_after = loss_on(peft, batch)
    out.mkdir(mode=0o700, parents=True)
    peft.save_pretrained(str(out / 'adapter'))
    del peft, base
    gc.collect()
    if on_gpu:
        torch.cuda.empty_cache()
    reloaded = PeftModel.from_pretrained(prepare(arm, loader()), str(out / 'adapter')).eval()
    reload = compare(answer(reloaded, probe), trained)              # both are CPU copies
    del reloaded
    gc.collect()
    served = None
    if spec['quantization']:                 # the same adapters on a base loaded the way P01 loads one
        if on_gpu:
            torch.cuda.empty_cache()
        plain = PeftModel.from_pretrained(loader(), str(out / 'adapter')).eval()
        served = compare(answer(plain, probe), trained)
        del plain
        gc.collect()
    checks = {
        'adapters_at_zero_leave_the_base_unchanged': close(at_zero),
        'loss_finite_and_lower_after_the_steps': all(step['loss'] == step['loss'] for step in steps)
        and loss_after < steps[0]['loss'],
        'gradient_norm_positive_at_every_step': all(step['gradient_norm'] > 0 for step in steps),
        'every_trainable_parameter_got_a_gradient': all(step['parameters_with_gradient'] > 0 for step in steps),
        'adapters_moved': steps[-1]['adapter_b_norm_after'] > 0
        and steps[-1]['adapter_b_norm_after'] != steps[0]['adapter_b_norm_before'],
        'frozen_weights_unchanged': frozen_before == frozen_after,
        'off_equals_the_base_token_for_token': close(off),
        'on_changes_the_probe': on['same_argmax'] < on['positions'] or on['max_abs'] > TOLERANCE,
        'reload_reproduces_the_trained_answers': close(reload),
    }
    supervised = sum(sum(label != -100 for label in row['labels']) for row in rows)
    facts = {
        'node': NODE, 'part': 'fine_tuning_smoke', 'arm': arm, 'meaning': spec['meaning'],
        'status': 'USABLE' if all(checks.values()) else 'FAILED_TECHNICAL',
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': code['code_commit'],
        'code_sha256': code['code_sha256'], 'host': common.host_facts(),
        'environment': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'device': device,
                        'bf16_in_hardware': bool(torch.cuda.is_bf16_supported(including_emulation=False)) if on_gpu else None,
                        'quantization': spec['quantization'], 'load_seconds': load_seconds,
                        'bitsandbytes': bitsandbytes.__version__ if spec['quantization'] else None,
                        'peak_allocated_mib': (torch.cuda.max_memory_allocated() >> 20) if on_gpu else None,
                        'attention_modules_wrapped': len(modules),
                        'module_suffixes': sorted({name.rsplit('.', 1)[-1] for name in modules})},
        'recipe': dict(LORA, trainable_parameters=trainable, optimizer='AdamW',
                       precision='float16 base, float32 adapters' if not spec['quantization']
                       else 'NF4 weights, float16 compute, float32 adapters'),
        'data': {'rows': len(rows), 'supervised_tokens': supervised, 'tracks': sorted({row['track'] for row in rows}),
                 'row_ids': [row['id'] for row in rows], 'inputs': inputs},
        'checks': checks, 'failed_checks': sorted(k for k, v in checks.items() if not v),
        'at_zero': at_zero, 'off': off, 'on': on, 'reload': reload,
        'reload_under_the_inference_preparation': served,
        'steps': steps, 'loss_after_on_the_training_batch': loss_after,
        'actual_training_updates': len(steps), 'actual_training_tokens': len(steps) * supervised,
        'frozen_before': frozen_before, 'frozen_after': frozen_after,
        'wall_seconds': time.perf_counter() - started,
        'meaning_of_usable': 'a real optimizer step, gradients, moved adapters, unchanged base, OFF and reload equal: '
                             'a path, not a result; nothing here says a fine-tuned model is better',
        'scope': 'R39_DENSE_R1_P02_TRAINING_PATH_SMOKE_NOT_A_QUALITY_RESULT',
    }
    common.write_new(out / 'worker_receipt.json', facts)
    return facts


def run(arm, out, data_root='/home/cc/.cache/mt-pruning/r39-r1-data'):
    from transformers import AutoTokenizer
    rows, inputs = fit_rows(data_root, ARMS[arm]['model'])
    tokenizer = AutoTokenizer.from_pretrained(p01_budget.HF[ARMS[arm]['model']])
    facts = exercise(arm, lambda: load(arm), tokenizer.pad_token_id, rows, out, inputs=inputs)
    return facts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=sorted(ARMS), required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--data-root', default='/home/cc/.cache/mt-pruning/r39-r1-data')
    args = parser.parse_args()
    facts = run(args.arm, args.out, args.data_root)
    print(json.dumps({k: facts[k] for k in ('arm', 'status', 'checks', 'failed_checks', 'actual_training_updates',
                                            'actual_training_tokens', 'wall_seconds')}, ensure_ascii=False))
    return 0 if facts['status'] == 'USABLE' else 3


if __name__ == '__main__':
    raise SystemExit(main())
