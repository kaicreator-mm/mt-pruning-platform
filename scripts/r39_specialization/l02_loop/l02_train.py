"""L02: the arms trained under registered plans. GPU, under the #27 lease, after l02_plan.py registered them.

  python -I -B scripts/r39_specialization/l02_loop/l02_train.py --plan NAME --out DIR [--arm NAME]

Every arm starts from a freshly loaded base and runs the steps of its plan with the recipe: AdamW, each step 8 rows
of a direction, the loss the mean over the directions of the token-mean cross-entropy. off trains LoRA on the
attention projections; the other arms train the two matrices of a block that l01_model installs on the window of
L01, in the mode of the arm. No checkpoint is selected: the state of the last step is the candidate. The cal rows
are read before and after for diagnosis only. The path is then checked: with the trained state off (the adapters
disabled, or the block uninstalled) the base answers token for token, and the saved state on a fresh base reproduces
the trained answers. An arm whose train_receipt.json exists is not trained again. Raw text and token ids stay on
the V100.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', NODES / 'p02_smoke', NODES / 'f01_sft', NODES / 'k02_distill', NODES / 'l01_loop', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import f01_train  # noqa: E402
import k02_common  # noqa: E402
import l01_model  # noqa: E402
import l02_common  # noqa: E402
import l02_rows  # noqa: E402
import p01_budget  # noqa: E402
import p02_path  # noqa: E402

NODE = l02_common.NODE
MODEL = l02_common.MODEL
ARM = l02_common.ARM


def steps_digest(steps):
    """What the steps are, as one hash: the ids of the rows of every step, in order."""
    return common.sha(common.canonical([[row['id'] for row in step] for step in steps]))


def files(directory):
    return {f.name: common.sha256_file(f) for f in sorted(Path(directory).iterdir()) if f.is_file()}


def train(arm, rows, steps, cal, plan, out, window, pad=None, device=None, loader=None, node=NODE):
    """One arm of a registered plan, from the base to the saved state and the training receipt. `node` is L02B
    when the rows and the steps are those of an arm of K02 (l02_multi.py)."""
    import torch
    from peft import PeftModel
    out = Path(out)
    if out.exists():
        raise SystemExit('output directory exists; not repeated: %s' % out)
    code = {'code_commit': common.git('rev-parse', 'HEAD'),        # read before anything runs: what the receipt names is what ran
            'code_sha256': common.code_sha256(['l02_loop/l02_train.py'] + (['l02_loop/l02_multi.py'] if node != NODE else []))}
    spec = l02_common.ARMS[arm]
    recipe = plan['recipe']
    group = plan['arms'][arm]['group']
    total, warmup = plan['steps'][group]['total'], plan['steps'][group]['warmup']
    if len(steps) != total:
        raise RuntimeError('%d steps against the %d the plan registered' % (len(steps), total))
    on_gpu = torch.cuda.is_available() if device is None else str(device).startswith('cuda')
    device = device or ('cuda' if on_gpu else 'cpu')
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
    reference = p02_path.answer(base, p02_path.tensors(probe, pad, device))      # the base itself, before anything is put on it
    if spec['kind'] == l02_common.LORA:
        model = f01_train.wrap(base, [name for name in p02_path.attention_modules(base)
                                      if name.rsplit('.', 1)[-1] in recipe['modules']], MODEL)
        block = None
    else:
        model = base
        block = l01_model.install(model, window, spec['mode'], recipe['seed'])
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in l01_model.trainable(block):
            parameter.requires_grad_(True)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.config.use_cache = False
    parameters = [p for p in model.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in parameters)
    if trainable != plan['structure']['trainable_parameters'][arm]:
        raise RuntimeError('%d trainable parameters against the %d the plan counted' % (trainable, plan['structure']['trainable_parameters'][arm]))
    weighting = recipe['loss_weighting']
    cal_before = f01_train.cal_reading(model, cal, pad, device, weighting)
    optimizer = torch.optim.AdamW(parameters, lr=recipe['lr'], weight_decay=recipe['weight_decay'])
    log = []
    model.train()
    for index, batch_rows in enumerate(steps, 1):
        if on_gpu:
            torch.cuda.synchronize()
        tick = time.perf_counter()
        rate = f01_train.lr_at(index - 1, total, warmup, recipe['lr'])
        for group_ in optimizer.param_groups:
            group_['lr'] = rate
        optimizer.zero_grad(set_to_none=True)
        loss = f01_train.backward_step(model, batch_rows, pad, device, recipe['microbatch_rows'], weighting)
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
    cal_after = f01_train.cal_reading(model, cal, pad, device, weighting)
    model.eval()
    if block is None:
        model.save_pretrained(str(out / 'candidate'))
        trained = p02_path.answer(model, p02_path.tensors(probe, pad, device))
        with model.disable_adapter():
            off = p02_path.compare(p02_path.answer(model, p02_path.tensors(probe, pad, device)), reference)
    else:
        l01_model.save(block, out / 'candidate')
        trained = p02_path.answer(model, p02_path.tensors(probe, pad, device))
        l01_model.uninstall(model, block)
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        off = p02_path.compare(p02_path.answer(model, p02_path.tensors(probe, pad, device)), reference)
    del model, base, block
    gc.collect()
    if on_gpu:
        torch.cuda.empty_cache()
    fresh = loader()
    if spec['kind'] == l02_common.LORA:
        reloaded = PeftModel.from_pretrained(fresh, str(out / 'candidate')).eval()
    else:
        l01_model.restore(fresh, out / 'candidate')                    # the block, with its saved matrices, on the fresh base
        reloaded = fresh
    reload = p02_path.compare(p02_path.answer(reloaded, p02_path.tensors(probe, pad, device)), trained)
    del reloaded
    gc.collect()
    first, last = log[0]['loss'], sum(e['loss'] for e in log[-10:]) / len(log[-10:])
    value = {
        'node': node, 'part': 'loop_training', 'arm': arm, 'meaning': spec['meaning'], 'targets': spec.get('targets', 'reference'),
        'model': MODEL, 'runtime_arm': ARM, 'status': 'TRAINED',
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': code['code_commit'],
        'code_sha256': code['code_sha256'], 'host': common.host_facts(),
        'plan': {'file': 'plan-%s.json' % plan['name'],
                 'sha256': common.sha256_file(common.RESULTS / node / ('plan-%s.json' % plan['name']))},
        'environment': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'device': device,
                        'gpu': torch.cuda.get_device_name(0) if on_gpu else None,
                        'bf16_in_hardware': bool(torch.cuda.is_bf16_supported(including_emulation=False)) if on_gpu else None,
                        'peak_allocated_mib': (torch.cuda.max_memory_allocated() >> 20) if on_gpu else None},
        'recipe': recipe, 'window': {'start': window[0], 'size': window[1]},
        'state': {'kind': spec['kind'], 'path': str(out / 'candidate'), 'files': files(out / 'candidate')},
        'modules_wrapped': (len(plan['recipe']['modules']) * plan['structure']['layers'])
                          if spec['kind'] == l02_common.LORA else window[1],
        'trainable_parameters': trainable,
        'data': {'inputs': plan['data']['inputs'], 'rows_trained_on': len({r['id'] for step in steps for r in step}),
                 'steps': total, 'tokens_seen': sum(e['tokens'] for e in log),
                 'supervised_tokens': sum(e['supervised_tokens'] for e in log), 'cal_rows': len(cal),
                 'steps_sha256': steps_digest(steps)},
        'training_quality': {'loss_first_step': first, 'loss_mean_last_10': last,
                             'gradient_norm_min': min(e['gradient_norm'] for e in log),
                             'gradient_norm_max': max(e['gradient_norm'] for e in log),
                             'seconds_per_step': sum(e['seconds'] for e in log) / len(log)},
        'cal_readings': [dict(cal_before, step=0, meaning='diagnosis only: the references of the cal rows, '
                                                       'which the CE arms train toward'),
                         dict(cal_after, step=total, meaning='diagnosis only; selects nothing')],
        'selected': dict(cal_after, step=total, path=str(out / 'candidate'), rule='the last step: no checkpoint is selected'),
        'off': off, 'reload': reload,
        'checks': {'off_equals_the_base_token_for_token': p02_path.close(off),
                   'reload_reproduces_the_trained_answers': p02_path.close(reload),
                   'the_steps_are_those_of_the_plan': len(steps) == total,
                   'the_parameters_are_those_of_the_plan': trainable == plan['structure']['trainable_parameters'][arm]},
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
    cli.add_argument('--arm', action='append', help='the arms to train, in the plan; default: those of the plan without a receipt')
    cli.add_argument('--data-root', default=l02_rows.DATA_ROOT)
    cli.add_argument('--device', help='cpu for a rehearsal on a tiny loader; default cuda when there is one')
    args = cli.parse_args()
    plan = common.read_json(common.RESULTS / NODE / ('plan-%s.json' % args.plan))
    if plan['status'] != 'REGISTERED_BEFORE_TRAINING':
        raise SystemExit('the plan is not registered')
    if common.code_sha256(l02_common.CODE) != plan['code_sha256']:
        raise SystemExit('the code changed since the plan was registered: register another plan with its reason')
    sets = [Path(item['file']) for item in (plan.get('teacher') or {}).get('sets', [])]
    groups, cal, facts = l02_rows.build(args.data_root, sets)
    if {k: facts[k] for k in plan['data']['inputs']} != plan['data']['inputs'] or facts['cal_rows'] != plan['data']['cal_rows']:
        raise SystemExit('the data is not the one the plan registered')
    window = (plan['structure']['window']['start'], plan['structure']['window']['size'])
    recipe = plan['recipe']
    draws = {group: f01_train.steps_of(rows, recipe) for group, rows in groups.items() if group in plan['steps']}
    for group, steps in draws.items():
        if len(steps) != plan['steps'][group]['total']:
            raise SystemExit('the steps of the %s arms are not those of the plan' % group)
    digests = {group: steps_digest(steps) for group, steps in draws.items()}
    todo = args.arm or [arm for arm in plan['arms'] if not (Path(args.out) / arm / 'train_receipt.json').is_file()]
    unknown = [arm for arm in todo if arm not in plan['arms']]
    if unknown:
        raise SystemExit('arms outside the plan: %s' % ', '.join(unknown))
    for arm in todo:
        out = Path(args.out) / arm
        if (out / 'train_receipt.json').is_file():
            print(json.dumps({'arm': arm, 'status': 'TRAINED_ALREADY', 'at': common.now()}), flush=True)
            continue
        value = train(arm, groups[plan['arms'][arm]['group']], draws[plan['arms'][arm]['group']], cal, plan, out, window, device=args.device)
        print(json.dumps({'arm': arm, 'status': value['status'], 'checks': value['checks'],
                          'cal_before': value['cal_readings'][0]['selection_reading'],
                          'cal_after': value['cal_readings'][1]['selection_reading'],
                          'training_quality': value['training_quality'], 'actual_training_tokens': value['actual_training_tokens'],
                          'wall_seconds': value['wall_seconds']}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
