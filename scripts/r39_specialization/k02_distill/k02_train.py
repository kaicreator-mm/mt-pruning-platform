"""K02: the two arms trained under one registered plan. GPU, under the #27 lease, after k02_plan.py registered.

  python -I -B scripts/r39_specialization/k02_distill/k02_train.py --plan NAME --out DIR [--arm NAME]

Each arm is trained from a freshly loaded base with the recipe of the plan: LoRA on the attention projections,
AdamW, every step 8 rows of each direction, the loss the mean over the directions of the token-mean cross-entropy
over the translation and the end token. The steps of the two arms are the same rows in the same order; only the
supervised text differs. No checkpoint is selected: the adapters of the last step are the candidate of the arm.
The cal rows are read before and after for diagnosis only. The path is then checked the way F01 checks it: with
the adapters off the base answers token for token, and the saved adapters on a fresh base reproduce the trained
answers. An arm whose train_receipt.json exists is not trained again (the resume after an interrupted batch).
Raw text and token ids stay on the V100.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', NODES / 'p02_smoke', NODES / 'f01_sft', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import f01_train  # noqa: E402
import k02_common  # noqa: E402
import k02_rows  # noqa: E402
import p01_budget  # noqa: E402
import p02_path  # noqa: E402

NODE = k02_common.NODE
MODEL = k02_common.MODEL
ARM = k02_common.ARM


def steps_digest(steps):
    """What the steps are, as one hash: the ids of the rows of every step, in order."""
    return common.sha(common.canonical([[row['id'] for row in step] for step in steps]))


def train(arm, rows, steps, cal, plan, out, pad=None, device=None, loader=None, node=NODE, targets=None):
    """One arm of a registered plan, from the base to the saved adapters and the training receipt."""
    import torch
    from peft import PeftModel
    out = Path(out)
    if out.exists():
        raise SystemExit('output directory exists; not repeated: %s' % out)
    code = {'code_commit': common.git('rev-parse', 'HEAD'),        # read before anything runs: what the receipt names is what ran
            'code_sha256': common.code_sha256(['k02_distill/k02_train.py', 'k02_distill/k02_multi.py'] if node != NODE
                                             else ['k02_distill/k02_train.py'])}
    on_gpu = torch.cuda.is_available() if device is None else str(device).startswith('cuda')
    device = device or ('cuda' if on_gpu else 'cpu')
    recipe = plan['recipe']
    total, warmup = plan['steps']['total'], plan['steps']['warmup']
    if len(steps) != total:
        raise RuntimeError('%d steps against the %d the plan registered' % (len(steps), total))
    probe = [next(r for r in cal if r['direction'] == d) for d in common.DIRECTIONS]
    if pad is None:
        from transformers import AutoTokenizer
        pad = AutoTokenizer.from_pretrained(p01_budget.HF[MODEL]).pad_token_id
    torch.manual_seed(recipe['seed'])
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    loader = loader or (lambda: p02_path.load(ARM))
    base = loader()
    modules = [name for name in p02_path.attention_modules(base) if name.rsplit('.', 1)[-1] in recipe['modules']]
    peft = f01_train.wrap(base, modules, MODEL)
    trainable = sum(p.numel() for p in peft.parameters() if p.requires_grad)
    with peft.disable_adapter():
        reference = p02_path.answer(peft, p02_path.tensors(probe, pad, device))
    weighting = recipe['loss_weighting']
    cal_before = f01_train.cal_reading(peft, cal, pad, device, weighting)
    parameters = [p for p in peft.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=recipe['lr'], weight_decay=recipe['weight_decay'])
    log = []
    peft.train()
    for index, batch_rows in enumerate(steps, 1):
        if on_gpu:
            torch.cuda.synchronize()
        tick = time.perf_counter()
        rate = f01_train.lr_at(index - 1, total, warmup, recipe['lr'])
        for group in optimizer.param_groups:
            group['lr'] = rate
        optimizer.zero_grad(set_to_none=True)
        loss = f01_train.backward_step(peft, batch_rows, pad, device, recipe['microbatch_rows'], weighting)
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, recipe['gradient_clip']))
        optimizer.step()
        if on_gpu:
            torch.cuda.synchronize()
        log.append({'step': index, 'loss': loss, 'gradient_norm': norm, 'lr': rate,
                    'tokens': sum(r['length'] for r in batch_rows),
                    'supervised_tokens': sum(sum(label != -100 for label in r['labels']) for r in batch_rows),
                    'seconds': time.perf_counter() - tick})
        if index % 20 == 0 or index == total:
            print(json.dumps({'arm': arm, 'step': index, 'of': total, 'loss': loss, 'at': common.now()}), flush=True)
    cal_after = f01_train.cal_reading(peft, cal, pad, device, weighting)
    peft.save_pretrained(str(out / 'candidate'))
    trained = p02_path.answer(peft, p02_path.tensors(probe, pad, device))
    with peft.disable_adapter():
        off = p02_path.compare(p02_path.answer(peft, p02_path.tensors(probe, pad, device)), reference)
    del peft, base
    gc.collect()
    if on_gpu:
        torch.cuda.empty_cache()
    reloaded = PeftModel.from_pretrained(loader(), str(out / 'candidate')).eval()
    reload = p02_path.compare(p02_path.answer(reloaded, p02_path.tensors(probe, pad, device)), trained)
    del reloaded
    gc.collect()
    first, last = log[0]['loss'], sum(e['loss'] for e in log[-10:]) / len(log[-10:])
    value = {
        'node': node, 'part': 'distillation_training', 'arm': arm, 'target': (targets or k02_common.ARMS)[arm],
        'model': MODEL, 'runtime_arm': ARM, 'status': 'TRAINED',
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': code['code_commit'],
        'code_sha256': code['code_sha256'], 'host': common.host_facts(),
        'plan': {'file': 'plan-%s.json' % plan['name'],
                 'sha256': common.sha256_file(common.RESULTS / node / ('plan-%s.json' % plan['name']))},
        'environment': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'device': device,
                        'gpu': torch.cuda.get_device_name(0) if on_gpu else None,
                        'bf16_in_hardware': bool(torch.cuda.is_bf16_supported(including_emulation=False)) if on_gpu else None,
                        'peak_allocated_mib': (torch.cuda.max_memory_allocated() >> 20) if on_gpu else None},
        'recipe': recipe, 'modules_wrapped': len(modules), 'trainable_parameters': trainable,
        'data': {'inputs': plan['data']['inputs'], 'rows_trained_on': len({r['id'] for step in steps for r in step}),
                 'steps': total, 'tokens_seen': sum(e['tokens'] for e in log),
                 'supervised_tokens': sum(e['supervised_tokens'] for e in log), 'cal_rows': len(cal),
                 'steps_sha256': steps_digest(steps)},
        'training_quality': {'loss_first_step': first, 'loss_mean_last_10': last,
                             'gradient_norm_min': min(e['gradient_norm'] for e in log),
                             'gradient_norm_max': max(e['gradient_norm'] for e in log),
                             'seconds_per_step': sum(e['seconds'] for e in log) / len(log)},
        'cal_readings': [dict(cal_before, step=0, meaning='diagnosis only: the references of the cal rows, '
                                                       'which the reference arm trains toward'),
                         dict(cal_after, step=total, meaning='diagnosis only; selects nothing')],
        'selected': dict(cal_after, step=total, path=str(out / 'candidate'),
                         rule='the last step: no checkpoint is selected'),
        'off': off, 'reload': reload,
        'checks': {'off_equals_the_base_token_for_token': p02_path.close(off),
                   'reload_reproduces_the_trained_answers': p02_path.close(reload),
                   'the_steps_are_those_of_the_plan': len(steps) == total},
        'actual_training_updates': total, 'actual_training_tokens': sum(e['supervised_tokens'] for e in log),
        'wall_seconds': time.perf_counter() - started, 'log': log,
        'scope': 'R39_DENSE_R1_%s_%s_TRAINING_NOT_A_QUALITY_RESULT' % (node, arm.upper()),
    }
    common.write_new(out / 'train_receipt.json', value)
    return value


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('--plan', required=True, help='the registered plan by name')
    cli.add_argument('--out', required=True, help='the training directory; one subdirectory an arm')
    cli.add_argument('--arm', action='append', choices=sorted(k02_common.ARMS), help='default: both, in the order of ARMS')
    cli.add_argument('--data-root', default=k02_rows.DATA_ROOT)
    cli.add_argument('--device', help='cpu for a rehearsal on a tiny loader; default cuda when there is one')
    args = cli.parse_args()
    plan = common.read_json(common.RESULTS / NODE / ('plan-%s.json' % args.plan))
    if plan['status'] != 'REGISTERED_BEFORE_TRAINING':
        raise SystemExit('the plan is not registered')
    if common.code_sha256(k02_common.CODE) != plan['code_sha256']:
        raise SystemExit('the code changed since the plan was registered: register another plan with its reason')
    arms, cal, facts = k02_rows.build([Path(item['file']) for item in plan['data']['inputs']['sets']], args.data_root)
    if {k: facts[k] for k in plan['data']['inputs']} != plan['data']['inputs']:
        raise SystemExit('the data is not the one the plan registered')
    first, second = k02_common.steps_of(arms['distill'], arms['reference'], plan['recipe'])
    steps = {'distill': first, 'reference': second}
    if steps_digest(first) != steps_digest(second) or len(first) != plan['steps']['total']:
        raise SystemExit('the steps are not those of the plan')
    for arm in args.arm or list(k02_common.ARMS):
        out = Path(args.out) / arm
        if (out / 'train_receipt.json').is_file():
            print(json.dumps({'arm': arm, 'status': 'TRAINED_ALREADY', 'at': common.now()}), flush=True)
            continue
        value = train(arm, arms[arm], steps[arm], cal, plan, out, device=args.device)
        print(json.dumps({'arm': arm, 'status': value['status'], 'checks': value['checks'],
                          'cal_before': value['cal_readings'][0]['selection_reading'],
                          'cal_after': value['cal_readings'][1]['selection_reading'],
                          'training_quality': value['training_quality'], 'actual_training_tokens': value['actual_training_tokens'],
                          'wall_seconds': value['wall_seconds']}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
