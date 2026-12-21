"""E02: one candidate on dev192 beside the 1.8B base of P01, on the same runtime and budget. GPU, under the
#27 lease, after the training of its arm.

  python -I -B scripts/r39_specialization/e02_engram/e02_candidate.py --arm memory   --train DIR --out DIR
  python -I -B scripts/r39_specialization/e02_engram/e02_candidate.py --arm shuffled --train DIR --out DIR
  python -I -B scripts/r39_specialization/e02_engram/e02_candidate.py --arm adapter  --train DIR --out DIR
  python -I -B scripts/r39_specialization/e02_engram/e02_candidate.py --arm hint                  --out DIR

The records are those p01_hf.py writes, so f01_gate.py pairs them with the baseline of P01. The
memory arms write their hits at the prompt of every row (the shuffled arm with the vectors passed along
among the keys); the hint arm appends the retrieval data of the matched keys to the user prompt and
shortens the budget by the tokens it adds; the adapter arm is the LoRA of equal parameter count.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (HERE, NODES, NODES / 'p01_baseline', NODES / 'e01_memory', NODES / 'f01_sft', NODES / 'p02_smoke'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import e01_coverage  # noqa: E402
import e02_memory  # noqa: E402
import f01_gate  # noqa: E402
import p01_budget  # noqa: E402
import p01_hf  # noqa: E402
import p01_scores  # noqa: E402
import p02_path  # noqa: E402

NODE = 'E02'
ARMS = ('memory', 'shuffled', 'adapter', 'hint')
TRAINED = ('memory', 'shuffled', 'adapter')
CODE = ['p01_baseline/p01_budget.py', 'p01_baseline/p01_scores.py', 'p01_baseline/p01_hf.py', 'e01_memory/e01_coverage.py',
        'e02_engram/e02_memory.py', 'e02_engram/e02_torch.py', 'e02_engram/e02_candidate.py']


def carries(model):
    from e02_torch import Memoried
    return isinstance(model, Memoried)


def run(arm, out, train_dir=None, limit=None, data_root='/home/cc/.cache/mt-pruning/r39-r1-data'):
    model_name = e02_memory.MODEL
    import torch
    from transformers import AutoTokenizer
    out = Path(out)
    if arm not in ARMS:
        raise ValueError('unknown arm %r' % arm)
    if arm in TRAINED and not train_dir:
        raise SystemExit('the arm %s needs its training directory' % arm)
    if out.exists():
        raise SystemExit('output directory exists; not repeated: %s' % out)
    code = {'code_commit': common.git('rev-parse', 'HEAD'),        # read before anything runs
            'code_sha256': common.code_sha256(CODE)}
    plan = common.read_json(common.RESULTS / NODE / 'plan.json')
    if plan['status'] != 'REGISTERED_BEFORE_TRAINING':
        raise RuntimeError('the plan of E02 is not registered')
    rows, panel_sha = p01_budget.dev192(data_root)
    if limit:
        keep = {d: [r for r in rows if r['direction'] == d][:limit // 2] for d in common.DIRECTIONS}
        rows = [r for d in common.DIRECTIONS for r in keep[d]]
    tokenizer = AutoTokenizer.from_pretrained(p01_budget.HF[model_name])
    prepared, budget_sha, registered = p01_hf.prompts(tokenizer, rows, model_name)
    fit = common.read_json(common.RESULTS / 'E01' / 'fit.json')
    keys, tables = e02_memory.address(fit, plan['index']['raw_dir'])
    if e02_memory.address_facts(keys)['sha256'] != plan['index']['address']['sha256']:
        raise RuntimeError('the address is not the one the plan registered')
    facts = {'rows': len(prepared), 'rows_with_a_hit': {d: 0 for d in common.DIRECTIONS}, 'hits': 0, 'refused': 0,
             'hints': 0, 'hint_tokens_added': 0}
    if arm != 'adapter':
        segment = e01_coverage.dense()
        for row, source_row in zip(prepared, rows):
            user, text, ids = e02_memory.prompt(tokenizer, row['direction'], source_row['source'])
            if ids != row['prompt_ids']:
                raise RuntimeError('the prompt of a dev192 row is not rebuilt as P01 built it')
            row['hits'], refused = e02_memory.hits(text, ids, source_row['source'], row['direction'], tables, segment, tokenizer)
            facts['rows_with_a_hit'][row['direction']] += bool(row['hits'])
            facts['hits'] += len(row['hits'])
            facts['refused'] += refused
            if arm == 'hint' and row['hits']:
                block, count, omitted = e02_memory.hint_of(row, keys, decode=lambda token: tokenizer.decode([int(token)]).strip())
                messages = [{'role': 'user', 'content': user + '\n\n<retrieval_data>\n' + block + '\n</retrieval_data>'}]
                hinted = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
                hinted = [int(x) for x in (hinted if isinstance(hinted, list) else hinted['input_ids'])]
                facts['hints'] += count
                facts['hint_tokens_added'] += len(hinted) - len(ids)
                row['hint'] = {'base_prompt_sha256': f01_gate.prompt_digest(ids),      # how the gate pairs the row
                               'appended_tokens': len(hinted) - len(ids), 'hints': count, 'omitted': omitted,
                               'budget_before': row['budget']}
                row['prompt_ids'] = hinted
                row['budget'] = min(row['budget'], p01_budget.CONTEXT - len(hinted))
    if any(row['budget'] < 1 for row in prepared):
        raise RuntimeError('a row leaves no room to generate')
    torch.manual_seed(0)
    started = time.perf_counter()
    model = p01_hf.load(e02_memory.ARM)
    load_seconds = time.perf_counter() - started
    trained = None
    if arm == 'adapter':
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(Path(train_dir) / 'candidate')).eval()
        trained = {'path': str(train_dir), 'adapter': {f.name: common.sha256_file(f) for f in sorted((Path(train_dir) / 'candidate').iterdir()) if f.is_file()}}
    elif arm in ('memory', 'shuffled'):
        from e02_torch import Memoried
        address = common.read_json(Path(train_dir) / 'candidate' / 'address.json')
        if address['address_sha256'] != plan['index']['address']['sha256']:
            raise RuntimeError('the memory was trained over another address')
        memory = e02_memory.load_memory(Path(train_dir) / 'candidate' / 'memory.pt', address['keys'], address['hidden'], address['dim'])
        if arm == 'shuffled':
            memory = e02_memory.shuffled(memory)
        model = Memoried(model, memory)
        trained = {'path': str(train_dir), 'memory_sha256': common.sha256_file(Path(train_dir) / 'candidate' / 'memory.pt'),
                   'address': address, 'vectors': 'passed along among the keys' if arm == 'shuffled' else 'as trained'}
    inner = model.base if carries(model) else model
    facts_env = p01_hf.environment(e02_memory.ARM, inner)
    eos_ids = p01_hf.as_list(inner.generation_config.eos_token_id)
    pad = inner.generation_config.pad_token_id or tokenizer.pad_token_id or eos_ids[0]
    records = []
    with torch.inference_mode():
        for row in prepared:
            ids = torch.tensor([row['prompt_ids']], dtype=torch.long, device='cuda')
            timer, start = p01_hf.Timer(), time.perf_counter()
            extra = {'hits': [e02_memory.pairs(row)]} if carries(model) else {}
            output = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=row['budget'],
                                    do_sample=False, repetition_penalty=p01_hf.REPEAT_PENALTY, num_beams=1,
                                    pad_token_id=pad, streamer=timer, **extra)
            wall = time.perf_counter() - start
            new = [int(x) for x in output[0, ids.shape[1]:].tolist()]
            finish, end_token = p01_hf.finish_of(new, row['budget'], eos_ids)
            if timer.first is None:
                timer.first = timer.last = start
            record = dict(row, new_tokens=len(new), ids=new, finish=finish, end_token=end_token,
                          text=tokenizer.decode(new, skip_special_tokens=True),
                          prefill_s=timer.first - start, decode_s=max(0.0, timer.last - timer.first), wall_s=wall)
            record['hits'] = len(row.get('hits', ()))
            records.append(record)
            if len(records) % 16 == 0:
                print(json.dumps({'rows': len(records), 'of': len(prepared), 'at': common.now()}), flush=True)
    for record in records:
        p01_scores.score(record, record['text_reference'])
    facts_env.update(load_seconds=load_seconds, peak_allocated_mib=torch.cuda.max_memory_allocated() >> 20,
                     gpu_memory_used_mib_after=p01_hf.gpu_memory_used_mib())
    out.mkdir(mode=0o700, parents=True)
    records_bytes = common.canonical(records) + b'\n'
    with (out / 'records.json').open('xb') as handle:
        handle.write(records_bytes)
    receipt = {
        'node': NODE, 'part': 'engram_candidate', 'arm': e02_memory.ARM, 'meaning': p01_hf.ARMS[e02_memory.ARM]['meaning'],
        'variant': 'e02-%s' % arm, 'trained': trained, 'hits': facts,
        'adapter': trained['adapter'] if arm == 'adapter' else None,
        'status': 'RUN_COMPLETE', 'recorded_at': common.now(), 'operator': p01_budget.OPERATOR,
        'code_commit': code['code_commit'], 'code_sha256': code['code_sha256'],
        'host': common.host_facts(), 'environment': facts_env, 'quantization': None,
        'decoding': {'do_sample': False, 'num_beams': 1, 'repetition_penalty': p01_hf.REPEAT_PENALTY,
                     'end_token_ids': eos_ids, 'pad_token_id': pad,
                     'shipped_generation_config_not_used': 'do_sample true with temperature, top_k, top_p and a '
                                                            'repetition penalty of 1.05'},
        'budget': {'file': 'budget.json', 'sha256': budget_sha, 'rule': registered['rule'],
                   'slopes': registered['models'][model_name], 'registered_at': registered['recorded_at']},
        'panel': {'name': 'dev192', 'rows': len(records), 'panels_sha256': panel_sha, 'limit': limit,
                  'end_tokens_seen': {str(t): sum(r['end_token'] == t for r in records)
                                      for t in sorted(set(r['end_token'] for r in records if r['end_token'] is not None))}},
        'speed': {'load_seconds': load_seconds, 'wall_seconds': sum(r['wall_s'] for r in records),
                  'peak_allocated_mib': facts_env['peak_allocated_mib'],
                  'gpu_memory_used_mib_after': facts_env['gpu_memory_used_mib_after']},
        'tables': p01_scores.tables(records),
        'records': {'file': 'records.json', 'sha256': common.sha(records_bytes), 'rows': len(records),
                    'holds_text_and_token_ids': True, 'location': str(out)},
        'scope': 'R39_DENSE_R1_E02_ENGRAM_CANDIDATE_ON_AN_EXPOSED_DEVELOPMENT_PANEL_NOT_INDEPENDENT_QUALITY',
    }
    common.write_new(out / 'worker_receipt.json', receipt)
    if arm == 'hint':                     # no training: the receipt of the arm in the form the node reads
        common.write_new(out / 'train_receipt.json', {
            'node': NODE, 'part': 'engram_hint', 'arm': 'hint', 'status': 'NOT_TRAINED', 'plan': {
                'file': 'plan.json', 'sha256': common.sha256_file(common.RESULTS / NODE / 'plan.json')},
            'recipe': {'hint': plan['controls']['hint']}, 'modules_wrapped': 0, 'trainable_parameters': 0,
            'data': {'inputs': plan['data']['inputs'], 'rows': facts['rows'], 'hints': facts['hints']},
            'training_quality': None, 'cal_readings': [], 'selected': None, 'off': None, 'reload': None,
            'checks': {'no_training': True}, 'actual_training_updates': 0, 'actual_training_tokens': 0,
            'wall_seconds': receipt['speed']['wall_seconds'], 'environment': facts_env,
            'scope': 'R39_DENSE_R1_E02_ENGRAM_HINT_NOT_TRAINED'})
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--train', help='the training directory of the arm')
    parser.add_argument('--out', required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--data-root', default='/home/cc/.cache/mt-pruning/r39-r1-data')
    args = parser.parse_args()
    receipt = run(args.arm, args.out, args.train, args.limit, args.data_root)
    print(json.dumps({'node': NODE, 'arm': args.arm, 'status': receipt['status'], 'rows': receipt['panel']['rows'],
                      'hits': receipt['hits'], 'tables': receipt['tables']['all'], 'speed': receipt['speed']},
                     ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
