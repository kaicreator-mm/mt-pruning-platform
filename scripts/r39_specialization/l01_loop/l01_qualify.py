"""L01: the structural qualification of the Loop on the original 1.8B. GPU, under the #27 lease, after the plan.

  python -I -B scripts/r39_specialization/l01_loop/l01_qualify.py --plan FILE --out DIR [--data-root DIR]

The base is read first and every structural arm is put on it in turn (loop, equal_compute_nonloop, direct):
  1. the start: before its first update an arm gives the logits of the base on the probe rows, through a forward
     without a cache and through a prefill with one;
  2. the visits: after a prefill of one row the cache holds an entry a layer of the second pass; the entries of the
     first visit equal those of the base, those of the second equal keys and values recomputed by hand from the
     stream of the second visit, and they differ from the first visit under an output that is not zero;
  3. the paths: the prompt in one prefill and the answer tokens one by one with a cache against one forward over
     the whole sequence (the reference), under a test state with an identity output and again under the trained
     state; the base is read the same way, to show the noise between the two paths;
  4. the steps: AdamW over the admitted loop fit rows, both directions in every step: the loss, the gradient of R
     and of O, the norms of the stream at the checkpoints, the frozen weights before and after;
  5. reload: the state saved and put on a freshly loaded base gives the answers of the trained arm;
  6. the cost: a prefill, a decoded token and a training step of the base against those of the trained arm.
DIR gets qualification.json and the state of each arm: numbers and hashes, no text and no token.
"""
import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', NODES / 'p02_smoke', NODES / 'f01_sft', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import l01_common  # noqa: E402
import l01_model  # noqa: E402
import l01_select  # noqa: E402
import p01_budget  # noqa: E402
import p02_path  # noqa: E402

CODE = ['l01_loop/l01_common.py', 'l01_loop/l01_model.py', 'l01_loop/l01_select.py', 'l01_loop/l01_qualify.py',
        'f01_sft/f01_train.py', 'p02_smoke/p02_path.py']
DECODE_STEPS = 64
PATH_STEPS = 48
PROBE_ROWS_A_DIRECTION = 4


def answer(model, batch):
    """The logits of a batch under eval: a float32 copy on the CPU, without a cache."""
    import torch
    model.eval()
    with torch.inference_mode():
        return model(**batch, use_cache=False).logits.float().cpu()


def cached(model, **inputs):
    """The output of a forward with a cache."""
    import torch
    model.eval()
    with torch.inference_mode():
        return model(**inputs, use_cache=True)


def by_hand(attention, states, cos, sin):
    """Keys and values of an attention as its forward makes them, from the states it was given."""
    import torch
    from transformers.models.hunyuan_v1_dense.modeling_hunyuan_v1_dense import apply_rotary_pos_emb
    batch, length = states.shape[0], states.shape[1]
    heads, dim = attention.k_proj.out_features // attention.head_dim, attention.head_dim
    with torch.inference_mode():                          # the states were read under inference
        keys = attention.k_proj(states).view(batch, length, heads, dim).transpose(1, 2)
        queries = attention.q_proj(states).view(batch, length, -1, dim).transpose(1, 2)
        _, keys = apply_rotary_pos_emb(queries, keys, cos, sin)
        return attention.key_layernorm(keys), attention.v_proj(states).view(batch, length, heads, dim).transpose(1, 2)


def visits(model, block, ids, own):
    """The cache after a prefill of one row: how many entries, how long, and whose keys and values they hold."""
    copies = block.visits() if block.mode in l01_model.SECOND_PASS else []
    seen = []
    handles = [twin.self_attn.register_forward_pre_hook(
        lambda module, args, kwargs: seen.append((kwargs['hidden_states'], kwargs['position_embeddings'])), with_kwargs=True)
        for twin in copies]
    cache = cached(model, input_ids=ids).cache
    for handle in handles:
        handle.remove()
    import torch
    fact = {'entries': len(cache.layers), 'entries_of_the_base': len(own.layers), 'tokens': int(ids.shape[1]),
            'lengths': sorted({layer.get_seq_length() for layer in cache.layers}),
            'first_visit_equals_the_base': all(torch.equal(cache.layers[n].keys, own.layers[n].keys)
                                               and torch.equal(cache.layers[n].values, own.layers[n].values)
                                               for n in range(len(own.layers))), 'second': []}
    for n, twin in enumerate(copies):
        attention, index = block.layers[n].self_attn, twin.self_attn.layer_idx
        keys, values = by_hand(attention, seen[n][0], *seen[n][1])
        stored, first = cache.layers[index], own.layers[attention.layer_idx]
        fact['second'].append({'layer': attention.layer_idx, 'entry': index,
                               'keys_against_the_hand': float((stored.keys - keys).abs().max()),
                               'values_against_the_hand': float((stored.values - values).abs().max()),
                               'keys_against_the_first_visit': float((stored.keys - first.keys).abs().max()),
                               'values_against_the_first_visit': float((stored.values - first.values).abs().max())})
    return fact


def paths(model, rows):
    """The incremental path against the whole prefix on every probe row: the prompt in one prefill, then a token
    at a time; positions whose two best tokens of the whole prefix lie nearer than the margin are near ties."""
    import torch
    totals = {'rows': len(rows), 'steps': 0, 'positions': 0, 'same_argmax': 0, 'near_ties': 0,
              'mismatches_outside_near_ties': 0, 'max_abs': 0.0, 'mean_abs': 0.0}
    model.eval()
    for row in rows:
        steps = min(PATH_STEPS, row['length'] - row['prompt'])
        ids = torch.tensor([row['input_ids'][:row['prompt'] + steps]], device='cuda')
        with torch.inference_mode():
            whole = model(input_ids=ids, use_cache=False).logits[0, row['prompt'] - 1:].float().cpu()
            out = model(input_ids=ids[:, :row['prompt']], use_cache=True)
            last = [out.logits[0, -1].float().cpu()]
            for k in range(steps):
                out = model(input_ids=ids[:, row['prompt'] + k: row['prompt'] + k + 1], cache=out.cache, use_cache=True)
                last.append(out.logits[0, -1].float().cpu())
        stepwise = torch.stack(last)
        best = whole.topk(2, dim=-1).values
        near = (best[:, 0] - best[:, 1]) < l01_common.MARGIN
        agree = whole.argmax(-1) == stepwise.argmax(-1)
        difference = (whole - stepwise).abs()
        totals['steps'] += steps
        totals['positions'] += whole.shape[0]
        totals['same_argmax'] += int(agree.sum())
        totals['near_ties'] += int(near.sum())
        totals['mismatches_outside_near_ties'] += int((~agree & ~near).sum())
        totals['max_abs'] = max(totals['max_abs'], float(difference.max()))
        totals['mean_abs'] += float(difference.mean()) * whole.shape[0]
    totals['mean_abs'] = totals['mean_abs'] / totals['positions']
    return totals


def cost(model, long_rows, row, pad):
    """A prefill of the long probe rows and a decoded token of one row: time and memory under eval."""
    import torch
    model.eval()
    batch = p02_path.tensors(long_rows, pad, 'cuda')
    prefill, decode = [], []
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(5):
            torch.cuda.synchronize()
            tick = time.perf_counter()
            model(**batch, use_cache=False)
            torch.cuda.synchronize()
            prefill.append(time.perf_counter() - tick)
        prefill_memory = torch.cuda.max_memory_allocated() >> 20
        torch.cuda.reset_peak_memory_stats()
        tokens = row['input_ids'][row['prompt']:]
        prompt = torch.tensor([row['input_ids'][:row['prompt']]], device='cuda')
        for _ in range(3):
            torch.cuda.synchronize()
            tick = time.perf_counter()
            out = model(input_ids=prompt, use_cache=True)
            for k in range(DECODE_STEPS):
                out = model(input_ids=torch.tensor([[tokens[k % len(tokens)]]], device='cuda'), cache=out.cache, use_cache=True)
            torch.cuda.synchronize()
            decode.append((time.perf_counter() - tick) / DECODE_STEPS)
        decode_memory = torch.cuda.max_memory_allocated() >> 20
    return {'prefill': {'rows': len(long_rows), 'tokens': int(batch['input_ids'].shape[1]),
                        'seconds': statistics.median(prefill), 'peak_allocated_mib': prefill_memory},
            'decode': {'prompt_tokens': row['prompt'], 'steps': DECODE_STEPS, 'seconds_a_token': statistics.median(decode),
                       'tokens_a_second': 1 / statistics.median(decode), 'peak_allocated_mib': decode_memory}}


def steps(model, block, rows, pad, recipe, plan, probe_batch, probe_rows):
    """The optimizer steps of one arm: what the state does, read at every step and at the checkpoints."""
    import torch
    import f01_train
    torch.manual_seed(recipe['seed'])
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in l01_model.trainable(block):
        parameter.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False
    frozen = p02_path.fingerprint(model)
    epochs = -(-recipe['steps'] // plan['steps']['per_epoch'])
    schedule = f01_train.steps_of(rows, dict(recipe, epochs=epochs))[:recipe['steps']]
    parameters = l01_model.trainable(block)
    optimizer = torch.optim.AdamW(parameters, lr=recipe['lr'], weight_decay=recipe['weight_decay'])
    log, stream = [], []

    def read(step):
        """The norms of the stream over the probe rows under eval (what the re-entry and the output add) and the
        cross-entropy on the same fixed rows: a reading of the same rows at every checkpoint."""
        model.eval()
        block.watch = {}
        with torch.inference_mode():
            model(**probe_batch, use_cache=False)
        value = dict(block.watch, step=step, reentry_matrix_norm=float(block.reentry.weight.norm()),
                     output_matrix_norm=float(block.output.weight.norm()),
                     probe_cross_entropy=f01_train.cross_entropy(model, probe_rows, pad, 4, 'cuda'))
        block.watch = None
        model.train()
        return value

    torch.cuda.reset_peak_memory_stats()
    stream.append(read(0))
    for index, batch_rows in enumerate(schedule, 1):
        torch.cuda.synchronize()
        tick = time.perf_counter()
        rate = f01_train.lr_at(index - 1, len(schedule), plan['steps']['warmup'], recipe['lr'])
        for group in optimizer.param_groups:
            group['lr'] = rate
        optimizer.zero_grad(set_to_none=True)
        loss = f01_train.backward_step(model, batch_rows, pad, 'cuda', recipe['microbatch_rows'], recipe['loss_weighting'])
        gradients = {name: float(parameter.grad.norm()) if parameter.grad is not None else None
                     for name, parameter in zip(('reentry', 'output'), parameters)}
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, recipe['gradient_clip']))
        optimizer.step()
        torch.cuda.synchronize()
        log.append(dict(step=index, loss=loss, gradient_norm=norm, gradient_reentry=gradients['reentry'],
                        gradient_output=gradients['output'], lr=rate, rows=len(batch_rows),
                        supervised_tokens=f01_train.supervised_tokens(batch_rows), seconds=time.perf_counter() - tick))
        if index in recipe['watch_at']:
            stream.append(read(index))
    peak = torch.cuda.max_memory_allocated() >> 20
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    return {'log': log, 'stream': stream, 'frozen_before': frozen, 'frozen_after': p02_path.fingerprint(model),
            'rows_trained_on': len({row['id'] for step in schedule for row in step}), 'actual_updates': len(log),
            'actual_supervised_tokens': sum(entry['supervised_tokens'] for entry in log),
            'peak_allocated_mib': peak, 'seconds_a_step': sum(entry['seconds'] for entry in log) / len(log)}


def release():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def run(plan_file, out, data_root='/home/cc/.cache/mt-pruning/r39-r1-data', rehearsal=False, steps_at_most=None):
    import torch
    from transformers import AutoTokenizer
    out = Path(out)
    if out.exists():
        raise SystemExit('output directory exists; not repeated: %s' % out)
    plan = common.read_json(plan_file)
    if plan.get('status') != 'REGISTERED_BEFORE_TRAINING' or plan.get('node') != l01_common.NODE:
        raise RuntimeError('the plan is not registered')
    if common.code_sha256(l01_common.CODE) != plan['code_sha256'] and not rehearsal:
        raise RuntimeError('the code is not the code of the plan')
    if rehearsal:                                             # a rehearsal: the path with few steps, for nothing
        plan['recipe']['steps'] = steps_at_most or 4
        plan['recipe']['watch_at'] = (0, plan['recipe']['steps'])
        plan['steps']['warmup'] = 1
    code = {'code_commit': common.git('rev-parse', 'HEAD'),        # read before anything runs: what the receipt names is what ran
            'code_sha256': common.code_sha256(CODE)}
    rows, facts = l01_common.loop_rows(data_root)
    if facts != plan['data']['inputs'] or [row['id'] for row in rows] != plan['data']['row_ids']:
        raise RuntimeError('the admitted rows are not those of the plan')
    window, recipe, seed = [plan['window']['start'], plan['window']['size']], plan['recipe'], plan['seed']
    tokenizer = AutoTokenizer.from_pretrained(plan['hf_directory'], local_files_only=True)
    pad = tokenizer.pad_token_id
    probe = []
    for direction in common.DIRECTIONS:
        probe += sorted((row for row in rows if row['direction'] == direction and row['length'] <= 512),
                        key=lambda r: r['length'])[:PROBE_ROWS_A_DIRECTION]
    long_rows = sorted((row for row in rows if row['length'] <= 512), key=lambda r: -r['length'])[:4]
    started = time.perf_counter()
    torch.manual_seed(seed)
    base = p02_path.load(l01_common.ARM)
    base.eval()
    identity = l01_select.identity(l01_common.MODEL)
    probe_batch = p02_path.tensors(probe, pad, 'cuda')
    one = torch.tensor([probe[0]['input_ids']], device='cuda')
    reference = answer(base, probe_batch)
    own = cached(base, input_ids=one).cache                      # what the base keeps after a prefill
    arms = {'off': {'trainable_parameters': 0, 'start': p02_path.compare(answer(base, probe_batch), reference),
                    'visits': {'entries': len(own.layers), 'entries_of_the_base': len(own.layers),
                               'tokens': int(one.shape[1]), 'lengths': sorted({layer.get_seq_length() for layer in own.layers}),
                               'first_visit_equals_the_base': True, 'second': []},
                    'paths': paths(base, probe), 'cost': cost(base, long_rows, probe[0], pad)}}
    for arm in l01_model.STRUCTURAL:
        block = l01_model.install(base, window, arm, seed)
        facts_of_arm = {'trainable_parameters': sum(p.numel() for p in l01_model.trainable(block)),
                        'start': p02_path.compare(answer(base, probe_batch), reference),
                        'start_with_a_cache': p02_path.compare(cached(base, **probe_batch).logits.float().cpu(), reference)}
        with torch.no_grad():                                   # a test state: the second pass reaches the output
            block.output.weight.copy_(torch.eye(plan['hidden_size'], device=block.output.weight.device))
        facts_of_arm['visits'] = visits(base, block, one, own)
        facts_of_arm['paths_test_state'] = paths(base, probe)
        l01_model.uninstall(base, block)
        del block
        block = l01_model.install(base, window, arm, seed)       # at its start again, for the steps
        facts_of_arm['steps'] = steps(base, block, rows, pad, recipe, plan, probe_batch, probe)
        facts_of_arm['paths_trained_state'] = paths(base, probe)
        trained = answer(base, probe_batch)
        facts_of_arm['trained_against_the_base'] = p02_path.compare(trained, reference)
        facts_of_arm['cost'] = cost(base, long_rows, probe[0], pad)
        out.mkdir(mode=0o700, parents=True, exist_ok=True)         # absent when the run began; made once here
        facts_of_arm['state_files'] = l01_model.save(block, out / ('state-' + arm))
        l01_model.uninstall(base, block)
        del block
        release()
        fresh = p02_path.load(l01_common.ARM)
        restored, config = l01_model.restore(fresh, out / ('state-' + arm))
        facts_of_arm['reload'] = p02_path.compare(answer(fresh, probe_batch), trained)
        facts_of_arm['reload']['window'] = config['window']
        del fresh, restored
        release()
        arms[arm] = facts_of_arm
    value = {
        'node': l01_common.NODE, 'part': 'structure_qualification', 'status': 'REHEARSAL' if rehearsal else 'READ', 'recorded_at': common.now(),
        'operator': p01_budget.OPERATOR, 'code_commit': code['code_commit'], 'code_sha256': code['code_sha256'],
        'host': common.host_facts(),
        'plan': {'file': str(plan_file), 'sha256': common.sha256_file(plan_file)}, 'window': plan['window']['layers'],
        'model': l01_common.MODEL, 'runtime_arm': l01_common.ARM, 'revision': plan['revision'],
        'weights': plan['weights'],
        'environment': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'device': torch.cuda.get_device_name(0),
                        'total_memory_mib': torch.cuda.get_device_properties(0).total_memory >> 20,
                        'attention': base.config._attn_implementation,
                        'peak_allocated_mib': torch.cuda.max_memory_allocated() >> 20},
        'data': {'inputs': facts, 'rows': len(rows), 'probe_rows': [row['id'] for row in probe],
                 'long_rows': [row['id'] for row in long_rows], 'path_steps_a_row_at_most': PATH_STEPS,
                 'decode_steps': DECODE_STEPS, 'identity_checked': identity['revision']},
        'arms': arms, 'base_again_after_the_arms': p02_path.compare(answer(base, probe_batch), reference),
        'wall_seconds': time.perf_counter() - started,
        'scope': ('R39_DENSE_R1_L01_STRUCTURE_REHEARSAL_NOT_A_RECEIPT' if rehearsal else
                  'R39_DENSE_R1_L01_STRUCTURE_READ_NOT_A_QUALITY_RESULT'),
    }
    common.write_new(out / 'qualification.json', value)
    return value


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('--plan', required=True, type=Path)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--data-root', type=Path, default='/home/cc/.cache/mt-pruning/r39-r1-data')
    cli.add_argument('--rehearsal', action='store_true', help='the path with a few steps, for nothing: not a reading')
    cli.add_argument('--steps', type=int, help='with --rehearsal: the steps an arm takes')
    args = cli.parse_args()
    value = run(args.plan, args.out, args.data_root, args.rehearsal, args.steps)
    print(json.dumps({'node': value['node'], 'status': value['status'], 'window': value['window'],
                      'arms': {arm: {'start': facts['start']['max_abs'], 'reload_max_abs': facts.get('reload', {}).get('max_abs')}
                               for arm, facts in value['arms'].items()},
                      'wall_seconds': round(value['wall_seconds'], 1)}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
