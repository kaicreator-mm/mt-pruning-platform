"""E02: one arm trained under the registered plan. GPU, under the #27 lease, after e02_plan.py.

  python -I -B scripts/r39_specialization/e02_engram/e02_train.py --arm memory --out DIR
  python -I -B scripts/r39_specialization/e02_engram/e02_train.py --arm adapter --out DIR

The memory arm: the base frozen, the memory (a vector a key, a gate, an output projection) trained on
the SFT fit pairs of D03 with the recipe F01 used, the steps and the cal selection of the plan. The
hits of a row come from its prompt: a key of the address matched in its source, written at the last
prompt token of the key; keys with a second supported sense are refused. The adapter arm: LoRA of the
rank the plan fixed on the query projections of every layer, as many parameters as the memory and no
memory, on the same steps. The functional gates of the memory are read on the real model before the
training (zero injection) and after it (the others). Raw text and token ids stay on the V100.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (HERE, NODES, NODES / 'p01_baseline', NODES / 'e01_memory', NODES / 'f01_sft', NODES / 'p02_smoke'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import admission  # noqa: E402
import common  # noqa: E402
import e01_coverage  # noqa: E402
import e02_memory  # noqa: E402
import f01_train  # noqa: E402
import p01_budget  # noqa: E402
import p02_path  # noqa: E402
from e02_torch import Memoried  # noqa: E402

NODE = 'E02'
CODE = ['e02_engram/e02_memory.py', 'e02_engram/e02_torch.py', 'e02_engram/e02_plan.py', 'e02_engram/e02_train.py']
ARMS = ('memory', 'adapter')


def carries(model):
    return isinstance(model, Memoried)


def tensors(model, rows, pad, device, hits=True):
    """The batch of p02_path.tensors, with the hits of the rows when the model carries the memory; `hits` may
    name the hits of every row of the batch in place of those of the rows (a list), or none (False)."""
    batch = p02_path.tensors(rows, pad, device)
    if carries(model) and hits is not False and hits is not None:
        batch['hits'] = [e02_memory.pairs(r) for r in rows] if hits is True else hits
    return batch


def cross_entropy(model, rows, pad, device, size=4):
    """The token-mean cross-entropy of rows under eval (f01_train.cross_entropy), with their hits."""
    import torch
    model.eval()
    total = count = 0.0
    with torch.inference_mode():
        for start in range(0, len(rows), size):
            batch = rows[start:start + size]
            supervised = f01_train.supervised_tokens(batch)
            total += float(model(**tensors(model, batch, pad, device)).loss) * supervised
            count += supervised
    return total / count


def cal_reading(model, cal, pad, device):
    """The cal rows at a checkpoint under the weighting `direction`: pooled, by direction, and the reading
    the selection reads."""
    by_direction = {d: cross_entropy(model, [r for r in cal if r['direction'] == d], pad, device) for d in common.DIRECTIONS}
    return {'cal_cross_entropy': cross_entropy(model, cal, pad, device), 'cal_by_direction': by_direction,
            'selection_reading': sum(by_direction.values()) / len(by_direction)}


def backward_step(model, rows, pad, device, size):
    """The gradients of one step under the weighting `direction` (f01_train.backward_step), with the hits;
    returns the loss of the step and the norm of the gradient of every group of the memory."""
    import torch
    counted = {d: f01_train.supervised_tokens([r for r in rows if r['direction'] == d]) for d in common.DIRECTIONS}
    loss, norms = 0.0, {}
    for part in f01_train.parts(rows, size):
        batch = tensors(model, part, pad, device)
        output = model(**batch)
        piece = 0.0
        for direction, count in counted.items():
            index = [n for n, r in enumerate(part) if r['direction'] == direction]
            if index:
                piece = piece + f01_train.direction_piece(output.logits, batch['labels'], index, len(counted) * count)
        piece.backward()
        loss += float(piece.detach())
    if carries(model):
        for name, parameter in (('out', model.memory.out.weight), ('table', model.memory.table),
                                ('gate', model.memory.gate.weight)):
            norms[name] = float(parameter.grad.norm()) if parameter.grad is not None else None
    return loss, norms


def answer(model, rows, pad, device, hits=True):
    """The logits of rows under eval as a float32 copy on the CPU, with or without their hits."""
    import torch
    model.eval()
    with torch.inference_mode():
        return model(**tensors(model, rows, pad, device, hits)).logits.float().cpu()


def exact(facts):
    return facts['max_abs'] == 0.0 and facts['same_argmax'] == facts['positions']


def gate(name, ok, detail):
    return {'name': name, 'ok': bool(ok), 'detail': detail}


def functional(model, rows, pad, device, keys, stage, hit_facts, log=()):
    """The functional gates of the memory on the model as it is: at the start of the training only zero injection
    is read; at its end the others. Two cal rows stand for a request with hits and one without."""
    if not carries(model):
        return []
    with_hit = next(r for r in rows if r.get('hits') and r['role'] == 'cal')
    without = next(r for r in rows if not r.get('hits') and r['role'] == 'cal' and r['direction'] == with_hit['direction'])
    if stage == 'start':
        facts = p02_path.compare(answer(model, [with_hit, without], pad, device),
                                 p02_path.answer(model.base, p02_path.tensors([with_hit, without], pad, device)))
        return [gate('zero_injection', exact(facts), facts)]
    prompt = sum(label == -100 for label in with_hit['labels'])
    size = with_hit['input_ids'][prompt:]
    altered = dict(with_hit, input_ids=with_hit['input_ids'][:prompt] + [(t + 1) % 501 for t in size])
    alone = answer(model, [with_hit], pad, device)
    both = answer(model, [with_hit, without], pad, device)
    future = p02_path.compare(alone[:, :prompt], answer(model, [altered], pad, device)[:, :prompt])
    # the same batch with no request carrying hits: the request without hits must not see the hits of its neighbour
    quiet = answer(model, [with_hit, without], pad, device, hits=[[], []])
    neighbour = p02_path.compare(both[1:2, :len(without['input_ids'])], quiet[1:2, :len(without['input_ids'])])
    alone_in_batch = [p02_path.compare(both[n:n + 1, :len(row['input_ids'])],
                                       answer(model, [row], pad, device)[:, :len(row['input_ids'])])
                      for n, row in enumerate((with_hit, without))]
    after = p02_path.compare(answer(model, [without], pad, device, hits=False),
                             p02_path.answer(model.base, p02_path.tensors([without], pad, device)))
    learnable = {'loss_first_step': log[0]['loss'], 'loss_mean_last_10': sum(e['loss'] for e in log[-10:]) / min(10, len(log)),
                 'out_gradient_step_1': log[0]['gradient_norms']['out'],
                 'table_gradient_step_2': log[1]['gradient_norms']['table'],
                 'gate_gradient_step_2': log[1]['gradient_norms']['gate'],
                 'output_abs_max': float(model.memory.out.weight.detach().abs().max())}
    return [
        gate('miss_equivalence', exact(after),
             dict(after, cal_requests_without_hits=sum(not r.get('hits') for r in rows if r['role'] == 'cal'))),
        gate('future_isolation', hit_facts['max_position_before_the_answer'] and p02_path.close(future),
             dict(future, hits_before_the_answer=hit_facts['max_position_before_the_answer'], prompt_tokens=prompt)),
        gate('request_isolation', exact(after) and exact(neighbour),
             {'request_without_hits_after_hits': after, 'neighbour_with_and_without_hits': neighbour,
              'alone_and_in_a_padded_batch': alone_in_batch,
              'batch_numerics': 'a request alone and the same request in a padded float16 batch differ by the kernels; '
                                'read apart, not gated'}),
        gate('conflict_refusal', all(not keys[h['index']]['collision'] for r in rows for h in r.get('hits', ())),
             {'keys_with_a_second_sense': sum(k['collision'] for k in keys), 'refused_matches': hit_facts['refused'],
              'hits': hit_facts['hits']}),
        gate('learnable', learnable['out_gradient_step_1'] > 0 and learnable['table_gradient_step_2'] > 0
             and learnable['loss_mean_last_10'] < learnable['loss_first_step'], learnable),
    ]


def train(arm, out, plan, data_root='/home/cc/.cache/mt-pruning/r39-r1-data', loader=None, pad=None, device=None,
          rows=None, sources=None, tokenizer=None, segment=None, hidden=e02_memory.HIDDEN, dim=e02_memory.DIM,
          address=None, limit_steps=None):
    """One run of one arm of the registered plan; with `limit_steps` the first steps only, a smoke that is not evidence."""
    import torch
    out = Path(out)
    if arm not in ARMS:
        raise ValueError('unknown arm %r' % arm)
    if out.exists():
        raise SystemExit('output directory exists; not repeated: %s' % out)
    code = {'code_commit': common.git('rev-parse', 'HEAD'),        # read before anything runs: what the receipt names is what ran
            'code_sha256': common.code_sha256(CODE)}
    recipe = plan['recipe']
    if rows is None:
        _, pin = admission.admitted(data_root, 'index')
        if common.read_json(common.RESULTS / 'E01' / 'fit.json').get('index_review_sha256') != pin:
            raise RuntimeError('E01 index lacks its matching semantic admission')
        rows, facts = f01_train.sft_rows(data_root, e02_memory.MODEL)
        if facts != plan['data']['inputs']:
            raise RuntimeError('the dataset is not the one the plan registered')
    steps = f01_train.steps_of(rows, recipe)[:limit_steps or None]
    if not limit_steps and len(steps) != plan['steps']['total']:
        raise RuntimeError('%d steps against the %d the plan registered' % (len(steps), plan['steps']['total']))
    keys, tables = address or e02_memory.address(common.read_json(common.RESULTS / 'E01' / 'fit.json'), plan['index']['raw_dir'])
    if e02_memory.address_facts(keys)['sha256'] != plan['index']['address']['sha256']:
        raise RuntimeError('the address is not the one the plan registered')
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(p01_budget.HF[e02_memory.MODEL])
    hit_facts = {'max_position_before_the_answer': None, 'refused': 0, 'hits': 0}
    if arm == 'memory':
        hit_facts = e02_memory.training_rows(                          # fit and cal only: dev_probe is not read
            [r for r in rows if r['role'] in ('fit', 'cal')], keys, tables, segment or e01_coverage.dense(), tokenizer, sources)
    cal = sorted((r for r in rows if r['role'] == 'cal' and r['length'] <= recipe['max_sequence']), key=lambda r: r['length'])
    probe = [next(r for r in cal if r['direction'] == d) for d in common.DIRECTIONS]
    if pad is None:
        pad = tokenizer.pad_token_id
    torch.manual_seed(recipe['seed'])
    on_gpu = torch.cuda.is_available() if device is None else str(device).startswith('cuda')
    device = device or ('cuda' if on_gpu else 'cpu')
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    loader = loader or (lambda: p02_path.load(e02_memory.ARM))
    base = loader()
    load_seconds = time.perf_counter() - started
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    base.enable_input_require_grads()
    base.config.use_cache = False
    if arm == 'memory':
        for parameter in base.parameters():
            parameter.requires_grad_(False)
        memory = e02_memory.memory_of(base, keys, tokenizer, hidden, dim)
        model = Memoried(base, memory)
        wrapped = 'the output of the embedding'
        parameters_of = dict(plan['memory']['parameters'])
    else:
        from peft import LoraConfig, get_peft_model
        spec = plan['controls']['adapter']
        modules = [name for name in p02_path.attention_modules(base) if name.rsplit('.', 1)[-1] in spec['modules']]
        model = get_peft_model(base, LoraConfig(r=spec['r'], lora_alpha=spec['lora_alpha'], lora_dropout=spec['lora_dropout'],
                                                bias='none', task_type='CAUSAL_LM', target_modules=modules))
        wrapped, parameters_of = len(modules), None
    parameters = [p for p in model.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in parameters)
    expected = plan['memory']['trainable_parameters'] if arm == 'memory' else plan['controls']['adapter']['trainable_parameters']
    if trainable != expected:
        raise RuntimeError('%d trainable parameters against the %d the plan registered' % (trainable, expected))
    frozen = p02_path.fingerprint(model)
    reference = p02_path.answer(model.base if carries(model) else model, p02_path.tensors(probe, pad, device)) \
        if carries(model) else None
    if reference is None:
        with model.disable_adapter():
            reference = p02_path.answer(model, p02_path.tensors(probe, pad, device))
    gates = functional(model, rows, pad, device, keys, 'start', hit_facts)
    optimizer = torch.optim.AdamW(parameters, lr=recipe['lr'], weight_decay=recipe['weight_decay'])
    warmup, total = plan['steps']['warmup'], plan['steps']['total']
    checkpoints, log = ({len(steps)} if limit_steps else set(plan['steps']['checkpoints'])), []
    (out / 'checkpoints').mkdir(mode=0o700, parents=True)
    before = cal_reading(model, cal, pad, device)
    readings = [dict(before, step=0)]

    def save(where):
        if carries(model):
            torch.save(model.memory.state_dict(), str(where / 'memory.pt'))
        else:
            model.save_pretrained(str(where))

    def restore(where):
        if carries(model):
            model.memory.load_state_dict(torch.load(str(where / 'memory.pt'), map_location=device, weights_only=True))
        else:
            model.load_adapter(str(where), adapter_name='selected')
            model.set_adapter('selected')

    model.train()
    for index, batch_rows in enumerate(steps, 1):
        if on_gpu:
            torch.cuda.synchronize()
        tick = time.perf_counter()
        rate = f01_train.lr_at(index - 1, total, warmup, recipe['lr'])
        for group in optimizer.param_groups:
            group['lr'] = rate
        optimizer.zero_grad(set_to_none=True)
        loss, norms = backward_step(model, batch_rows, pad, device, recipe['microbatch_rows'])
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, recipe['gradient_clip']))
        optimizer.step()
        if on_gpu:
            torch.cuda.synchronize()
        log.append({'step': index, 'loss': loss, 'gradient_norm': norm, 'lr': rate, 'gradient_norms': norms,
                    'tokens': sum(r['length'] for r in batch_rows),
                    'supervised_tokens': sum(sum(label != -100 for label in r['labels']) for r in batch_rows),
                    'seconds': time.perf_counter() - tick})
        if index in checkpoints:
            where = out / 'checkpoints' / ('step-%05d' % index)
            where.mkdir(mode=0o700)
            save(where)
            readings.append(dict(cal_reading(model, cal, pad, device), step=index,
                                 train_seconds_so_far=sum(entry['seconds'] for entry in log)))
            model.train()
            print(json.dumps(readings[-1]), flush=True)
    selected = min(readings[1:], key=lambda r: (round(r['selection_reading'], 9), -r['step']))
    chosen = out / 'checkpoints' / ('step-%05d' % selected['step'])
    if selected['step'] != total:                      # bring the selected state back into memory
        restore(chosen)
    trained = answer(model, probe, pad, device)
    if carries(model):
        off = p02_path.compare(answer(model, probe, pad, device, hits=False), reference)
    else:
        with model.disable_adapter():
            off = p02_path.compare(p02_path.answer(model, p02_path.tensors(probe, pad, device)), reference)
    moved = p02_path.fingerprint(model)
    gates += functional(model, rows, pad, device, keys, 'end', hit_facts, log)
    del model, base
    import gc
    gc.collect()
    if on_gpu:
        torch.cuda.empty_cache()
    if arm == 'memory':
        reloaded = Memoried(loader(), e02_memory.load_memory(chosen / 'memory.pt', len(keys), hidden, dim)).eval()
        trained_again = answer(reloaded, probe, pad, device)
    else:
        from peft import PeftModel
        reloaded = PeftModel.from_pretrained(loader(), str(chosen)).eval()
        trained_again = p02_path.answer(reloaded, p02_path.tensors(probe, pad, device))
    reload = p02_path.compare(trained_again, trained)
    gates.append(gate('reload', p02_path.close(reload), reload))
    out.joinpath('candidate').mkdir(mode=0o700)
    if arm == 'memory':
        shutil.copy(chosen / 'memory.pt', out / 'candidate' / 'memory.pt')
        common.write_new(out / 'candidate' / 'address.json', {
            'keys': len(keys), 'hidden': hidden, 'dim': dim, 'address_sha256': plan['index']['address']['sha256']})
    else:
        shutil.copytree(chosen, out / 'candidate', dirs_exist_ok=True)
    first, last = log[0]['loss'], sum(e['loss'] for e in log[-10:]) / len(log[-10:])
    value = {
        'node': NODE, 'part': 'engram_training', 'arm': arm, 'model': e02_memory.MODEL, 'runtime_arm': e02_memory.ARM,
        'status': 'SMOKE' if limit_steps else 'TRAINED', 'smoke': bool(limit_steps),
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR,
        'code_commit': code['code_commit'], 'code_sha256': code['code_sha256'], 'host': common.host_facts(),
        'plan': {'file': 'plan.json', 'sha256': common.sha256_file(common.RESULTS / NODE / 'plan.json')},
        'environment': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'device': device,
                        'gpu': torch.cuda.get_device_name(0) if on_gpu else None, 'load_seconds': load_seconds,
                        'peak_allocated_mib': (torch.cuda.max_memory_allocated() >> 20) if on_gpu else None},
        'recipe': recipe, 'modules_wrapped': wrapped, 'trainable_parameters': trainable,
        'parameters': parameters_of if arm == 'memory' else {'lora': trainable},
        'address': plan['index']['address'], 'hits': hit_facts,
        'data': {'inputs': plan['data']['inputs'], 'rows_trained_on': len({r['id'] for step in steps for r in step}),
                 'steps': total, 'tokens_seen': sum(e['tokens'] for e in log),
                 'supervised_tokens': sum(e['supervised_tokens'] for e in log), 'cal_rows': len(cal)},
        'training_quality': {'loss_first_step': first, 'loss_mean_last_10': last,
                             'gradient_norm_min': min(e['gradient_norm'] for e in log),
                             'gradient_norm_max': max(e['gradient_norm'] for e in log),
                             'seconds_per_step': sum(e['seconds'] for e in log) / len(log)},
        'cal_readings': readings, 'selected': dict(selected, path=str(chosen)),
        'off': off, 'reload': reload, 'base_fingerprint': {'before': frozen, 'after': moved},
        'functional_gates': gates, 'functional_failed': [g['name'] for g in gates if not g['ok']],
        'checks': dict({'off_equals_the_base_token_for_token': p02_path.close(off),
                        'reload_reproduces_the_trained_answers': p02_path.close(reload),
                        'cal_cross_entropy_lower_than_the_base': selected['cal_cross_entropy'] < before['cal_cross_entropy'],
                        'selection_reading_lower_than_the_base': selected['selection_reading'] < before['selection_reading'],
                        'base_not_moved': frozen == moved},
                       **{g['name']: g['ok'] for g in gates}),
        'actual_training_updates': total, 'actual_training_tokens': sum(e['supervised_tokens'] for e in log),
        'wall_seconds': time.perf_counter() - started, 'log': log,
        'scope': 'R39_DENSE_R1_E02_ENGRAM_TRAINING_%s' % ('SMOKE_NOT_EVIDENCE' if limit_steps else 'NOT_A_QUALITY_RESULT'),
    }
    common.write_new(out / 'train_receipt.json', value)
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--data-root', default='/home/cc/.cache/mt-pruning/r39-r1-data')
    parser.add_argument('--limit-steps', type=int, help='the first steps only: a smoke on the real model, not evidence')
    args = parser.parse_args()
    plan = common.read_json(common.RESULTS / NODE / 'plan.json')
    if plan['status'] != 'REGISTERED_BEFORE_TRAINING':
        raise SystemExit('the plan of E02 is not registered')
    value = train(args.arm, args.out, plan, args.data_root, limit_steps=args.limit_steps)
    print(json.dumps({k: value[k] for k in ('arm', 'status', 'checks', 'functional_failed', 'selected',
                                            'training_quality', 'wall_seconds')}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
