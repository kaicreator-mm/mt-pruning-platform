"""P01: one dense model from its HF weights, greedy, on dev192 under the registered budget.

GPU, under the #27 lease, with the venv of P02:

  python -I -B scripts/r39_specialization/p01_baseline/p01_hf.py --arm hf18-fp16 --out DIR [--limit N]

The prompt is the one R39-D01 froze: the Default Translation prompt of the model card, rendered
with the chat template of the model as token ids, nothing added around it; the tokenizing call and
the call on the rendered text must agree. Decoding is the native greedy protocol in the HF runtime:
do_sample false, no repetition penalty (the generation_config of both models ships sampling with a
penalty of 1.05, which is recorded and not used), the end tokens as the generation_config lists
them. The budget of a row is the registered one (budget.json); the file is read and bound by hash.

--limit N takes the first N/2 rows of each direction: a smoke run with its own output directory.
A full run writes records.json (with text and token ids, on the V100 only) and worker_receipt.json
(without text), each once. --loop DIR runs a saved Loop state of L01 (a candidate of a structural arm of
L02) on the same rows; --adapter and --loop are never given together.
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
SCRIPTS = NODES.parent
REPO = SCRIPTS.parent
for _p in (NODES, HERE, REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import p01_scores  # noqa: E402
import p01_budget  # noqa: E402
import common  # noqa: E402

NODE = 'P01'
ARMS = {
    'hf18-fp16': {'model': 'hy-mt3-1.8b', 'meaning': 'HUNYUAN_MT3_1_8B_HF_FLOAT16_GPU',
                  'quantization': None},
    'hf7-nf4': {'model': 'hy-mt3-7b', 'meaning': 'HUNYUAN_MT3_7B_HF_NF4_FLOAT16_COMPUTE_GPU',
                'quantization': {'load_in_4bit': True, 'bnb_4bit_quant_type': 'nf4',
                                 'bnb_4bit_compute_dtype': 'float16', 'bnb_4bit_use_double_quant': True}},
}
REPEAT_PENALTY = 1.0                 # the native protocol has none; the shipped generation_config has 1.05


class Timer:
    """A streamer that stamps the first and the last token."""

    def __init__(self):
        self.first = self.last = None

    def put(self, value):
        self.last = time.perf_counter()
        if self.first is None:
            self.first = self.last

    def end(self):
        return None


def as_list(eos):
    return list(eos) if isinstance(eos, (list, tuple)) else [eos]


def finish_of(new_tokens, limit, eos_ids):
    if new_tokens and new_tokens[-1] in eos_ids:
        return 'eos', new_tokens[-1]
    return ('budget', None) if len(new_tokens) >= limit else ('other', None)


def gpu_memory_used_mib():
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True)
    return int(out.stdout.split()[0]) if out.returncode == 0 and out.stdout.strip() else None


def prompts(tokenizer, rows, model_name):
    """Prompt ids, source tokens and the registered budget of every row; the budget file is bound by hash."""
    from mtpruning.corpus import build_prompt
    path = common.RESULTS / NODE / 'budget.json'
    registered = common.read_json(path)
    if registered['status'] != 'REGISTERED_BEFORE_GENERATION':
        raise RuntimeError('the budget is not registered')
    slopes = {m: {d: v['slope'] for d, v in e.items()} for m, e in registered['models'].items()}
    out = []
    for index, row in enumerate(rows):
        first, second = row['direction'].split('-')
        messages = [{'role': 'user', 'content': build_prompt(first, second, row['source'])[0]}]
        ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        ids = ids if isinstance(ids, list) else ids['input_ids']
        rendered = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        if [int(x) for x in ids] != [int(x) for x in tokenizer(rendered, add_special_tokens=False)['input_ids']]:
            raise RuntimeError('the tokenizing call and the text call disagree on dev192 row %d' % index)
        source = p01_budget.source_tokens(tokenizer, row['source'])
        out.append({'key': row['token_record_sha256'], 'index': index, 'direction': row['direction'],
                    'family': row['semantic_family'], 'screen': bool(row['screen']),
                    'prompt_ids': [int(x) for x in ids], 'prompt_tokens': len(ids), 'source_tokens': source,
                    'budget': min(p01_budget.budget(source, slopes[model_name][row['direction']]), p01_budget.CONTEXT - len(ids)),
                    'source_sha256': common.text_sha(row['source']), 'text_reference': row['reference']})
    return out, common.sha256_file(path), registered


def load(arm, adapter=None, loop=None):
    import torch
    from transformers import AutoModelForCausalLM
    kwargs = {'dtype': torch.float16, 'device_map': {'': 0}, 'trust_remote_code': False, 'local_files_only': True}
    quantization = ARMS[arm]['quantization']
    if quantization:
        from transformers import BitsAndBytesConfig
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type=quantization['bnb_4bit_quant_type'],
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=quantization['bnb_4bit_use_double_quant'])
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(p01_budget.HF[ARMS[arm]['model']], **kwargs).eval()
    if adapter:                                             # a candidate: the same base with saved adapters
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter)).eval()
    if loop:                                                 # a Loop candidate: the saved state of a window of L01 on the base
        sys.path.insert(0, str(NODES / 'l01_loop'))
        import l01_model
        l01_model.restore(model, loop)
    return model


def environment(arm, model):
    import torch
    import transformers
    facts = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
             'transformers': transformers.__version__, 'python': platform.python_version(),
             'device': torch.cuda.get_device_name(0), 'capability': list(torch.cuda.get_device_capability(0)),
             'total_memory_mib': torch.cuda.get_device_properties(0).total_memory >> 20,
             'attention': model.config._attn_implementation,
             'matmul_tf32': torch.backends.cuda.matmul.allow_tf32,
             'generation_config': json.loads(json.dumps(model.generation_config.to_dict(), default=str))}
    if ARMS[arm]['quantization']:
        import bitsandbytes
        facts['bitsandbytes'] = bitsandbytes.__version__
    return facts


def run(arm, out, limit=None, data_root='/home/cc/.cache/mt-pruning/r39-r1-data', adapter=None, loop=None):
    model_name = ARMS[arm]['model']
    import torch
    from transformers import AutoTokenizer
    out = Path(out)
    if out.exists():
        raise SystemExit('output directory exists; not repeated: %s' % out)
    code = {'code_commit': common.git('rev-parse', 'HEAD'),        # read before anything runs: what the receipt names is what ran
            'code_sha256': common.code_sha256(
                ['p01_baseline/p01_budget.py', 'p01_baseline/p01_scores.py', 'p01_baseline/p01_hf.py'])}
    rows, panel_sha = p01_budget.dev192(data_root)
    if limit:
        keep = {d: [r for r in rows if r['direction'] == d][:limit // 2] for d in common.DIRECTIONS}
        rows = [r for d in common.DIRECTIONS for r in keep[d]]
    tokenizer = AutoTokenizer.from_pretrained(p01_budget.HF[model_name])
    prepared, budget_sha, registered = prompts(tokenizer, rows, model_name)
    if any(row['budget'] < 1 for row in prepared):
        raise RuntimeError('a row leaves no room to generate')
    torch.manual_seed(0)
    started = time.perf_counter()
    model = load(arm, adapter, loop)
    load_seconds = time.perf_counter() - started
    facts = environment(arm, model)
    eos_ids = as_list(model.generation_config.eos_token_id)
    pad = model.generation_config.pad_token_id or tokenizer.pad_token_id or eos_ids[0]
    records = []
    with torch.inference_mode():
        for row in prepared:
            ids = torch.tensor([row['prompt_ids']], dtype=torch.long, device='cuda')
            timer, start = Timer(), time.perf_counter()
            output = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=row['budget'],
                                    do_sample=False, repetition_penalty=REPEAT_PENALTY, num_beams=1,
                                    pad_token_id=pad, streamer=timer)
            wall = time.perf_counter() - start
            new = [int(x) for x in output[0, ids.shape[1]:].tolist()]
            finish, end_token = finish_of(new, row['budget'], eos_ids)
            if timer.first is None:
                timer.first = timer.last = start
            records.append(dict(row, new_tokens=len(new), ids=new, finish=finish, end_token=end_token,
                                text=tokenizer.decode(new, skip_special_tokens=True),
                                prefill_s=timer.first - start, decode_s=max(0.0, timer.last - timer.first), wall_s=wall))
            if len(records) % 16 == 0:
                print(json.dumps({'rows': len(records), 'of': len(prepared), 'at': common.now()}), flush=True)
    for record in records:
        p01_scores.score(record, record['text_reference'])
    facts.update(load_seconds=load_seconds,
                 peak_allocated_mib=torch.cuda.max_memory_allocated() >> 20,
                 gpu_memory_used_mib_after=gpu_memory_used_mib())
    out.mkdir(mode=0o700, parents=True)
    records_bytes = common.canonical(records) + b'\n'
    with (out / 'records.json').open('xb') as handle:
        handle.write(records_bytes)
    receipt = {
        'node': NODE, 'part': 'hf_baseline', 'arm': arm, 'meaning': ARMS[arm]['meaning'],
        'variant': 'candidate' if (adapter or loop) else 'base',      # a run with a Loop state on is a candidate too
        'adapter': ({'path': str(adapter), 'files': {f.name: common.sha256_file(f) for f in sorted(Path(adapter).iterdir()) if f.is_file()}}
                    if adapter else None),
        'loop': ({'path': str(loop), 'files': {f.name: common.sha256_file(f) for f in sorted(Path(loop).iterdir()) if f.is_file()}}
                 if loop else None),
        'status': 'RUN_COMPLETE', 'recorded_at': common.now(), 'operator': p01_budget.OPERATOR,
        'code_commit': code['code_commit'], 'code_sha256': code['code_sha256'],
        'host': common.host_facts(), 'environment': facts, 'quantization': ARMS[arm]['quantization'],
        'decoding': {'do_sample': False, 'num_beams': 1, 'repetition_penalty': REPEAT_PENALTY,
                     'end_token_ids': eos_ids, 'pad_token_id': pad,
                     'shipped_generation_config_not_used': 'do_sample true with temperature, top_k, top_p and a '
                     'repetition penalty of 1.05'},
        'budget': {'file': 'budget.json', 'sha256': budget_sha, 'rule': registered['rule'],
                   'slopes': registered['models'][model_name], 'registered_at': registered['recorded_at']},
        'panel': {'name': 'dev192', 'rows': len(records), 'panels_sha256': panel_sha, 'limit': limit,
                  'end_tokens_seen': {str(t): sum(r['end_token'] == t for r in records) for t in sorted(set(r['end_token'] for r in records if r['end_token'] is not None))}},
        'speed': {'load_seconds': load_seconds, 'wall_seconds': sum(r['wall_s'] for r in records),
                  'peak_allocated_mib': facts['peak_allocated_mib'], 'gpu_memory_used_mib_after': facts['gpu_memory_used_mib_after']},
        'tables': p01_scores.tables(records),
        'records': {'file': 'records.json', 'sha256': common.sha(records_bytes), 'rows': len(records),
                    'holds_text_and_token_ids': True, 'location': str(out)},
        'scope': 'R39_DENSE_R1_P01_HF_BASELINE_ON_AN_EXPOSED_DEVELOPMENT_PANEL_NOT_A_GATE_NOT_INDEPENDENT_QUALITY',
    }
    common.write_new(out / 'worker_receipt.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=sorted(ARMS), required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--data-root', default='/home/cc/.cache/mt-pruning/r39-r1-data')
    parser.add_argument('--adapter', help='a saved adapter directory: the candidate of a fine-tuning node')
    parser.add_argument('--loop', help='a saved Loop state directory: the candidate of a structural arm of L02')
    args = parser.parse_args()
    if args.adapter and args.loop:
        parser.error('a candidate is either an adapter set or a Loop state')
    receipt = run(args.arm, args.out, args.limit, args.data_root, args.adapter, args.loop)
    print(json.dumps({'node': NODE, 'arm': args.arm, 'status': receipt['status'], 'rows': receipt['panel']['rows'],
                      'tables': receipt['tables']['all'], 'speed': receipt['speed']}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
