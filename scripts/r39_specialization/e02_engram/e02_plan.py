"""E02: the plan of the trainable memory of the 1.8B, fixed before any training. CPU, on the V100: it reads
the tokenizer of the 1.8B and the frozen tables of E01.

  python -I -B scripts/r39_specialization/e02_engram/e02_plan.py [--raw DIR]

Writes results/E02/plan.json once: the address (the keys of the index E01 verified, in counts and
hashes), the memory and its size, the controls, every number of the recipe (that of F01 with one epoch),
the steps, the rule that selects the checkpoint, the functional gates and the development gate, and the
rule that decides the node.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (HERE, NODES, NODES / 'p01_baseline', NODES / 'e01_memory', NODES / 'f01_sft', NODES / 'p02_smoke'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import e02_memory  # noqa: E402
import f01_plan  # noqa: E402
import f01_train  # noqa: E402
import p01_budget  # noqa: E402

NODE = 'E02'
CHANGES = {'epochs': 1}                 # the recipe of F01 with one epoch: 182 steps select among three cal readings
GATES = {
    'zero_injection': 'the base with the memory as it starts answers the base token for token: the output projection '
                      'starts at zero',
    'miss_equivalence': 'a request without a hit answers the base token for token, also after training',
    'future_isolation': 'every hit lies in the prompt, before the answer; the logits of the prompt do not change when '
                        'the answer after it is changed',
    'request_isolation': 'the hits of a request are used by that call alone: a request after one with hits, and a '
                         'request without hits, answer the base',
    'conflict_refusal': 'a key with a second supported sense writes no hit; the refused matches are counted',
    'learnable': 'the output projection has a gradient at the first step, the table and the gate at the second; the '
                 'loss of the last ten steps is under that of the first',
    'reload': 'the saved memory on a freshly loaded base reproduces the answers of the trained memory',
}
RULE = ('Candidate adoption also requires complete paired readings for all three controls, more net repairs '
        'than each, and no directional loss of correct count or increase in major count. '
        'The real memory must pass the seven functional gates and the development gate on dev192 '
        '(the mechanical step and the blind semantic step, the gate of F01) against the 1.8B base of P01. The '
        'controls are read beside it and do not lower the bar: the same memory with its vectors passed along among '
        'the keys says whether a gain needs the right key, the adapter of equal parameter count without memory says '
        'whether it needs the memory at all, and the prompt-side hints say what the index gives without training. '
        'A gain of the real memory that the shuffled memory and the adapter do not reach is the gain of the memory; '
        'every other outcome is written as it is.')


def build(data_root='/home/cc/.cache/mt-pruning/r39-r1-data', raw='/home/cc/.cache/mt-pruning/r39-r1-e01-raw'):
    fit = common.read_json(common.RESULTS / 'E01' / 'fit.json')
    receipt = common.read_json(common.RESULTS / 'E01' / 'receipt.json')
    keys, tables = e02_memory.address(fit, raw)
    rows, facts = f01_train.sft_rows(data_root, e02_memory.MODEL)
    base = common.read_json(common.RESULTS / 'P01' / (e02_memory.ARM + '.worker_receipt.json'))
    config = common.read_json(Path(p01_budget.HF[e02_memory.MODEL]) / 'config.json')
    recipe = dict(f01_train.RECIPE, loss_weighting='direction', precision='float16 base, float32 memory')
    recipe.update({k: f01_plan.number(str(v)) for k, v in CHANGES.items()})
    recipe['loss'] = ('the mean over the two directions of the token-mean cross-entropy of the direction over '
                      'the translation and the end token; every step holds both directions in equal numbers')
    per_epoch = min(sum(r['role'] == 'fit' and r['direction'] == d and r['length'] <= recipe['max_sequence'] for r in rows)
                    for d in common.DIRECTIONS) // recipe['rows_per_direction_per_step']
    total = per_epoch * recipe['epochs']
    memory = {'table': len(keys) * e02_memory.DIM, 'gate': e02_memory.HIDDEN + 1, 'out': e02_memory.DIM * e02_memory.HIDDEN}
    adapter = config['num_hidden_layers'] * 2 * config['hidden_size'] * e02_memory.ADAPTER['r']
    return {
        'node': NODE, 'part': 'engram_plan', 'status': 'REGISTERED_BEFORE_TRAINING',
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(['e02_engram/e02_memory.py', 'e02_engram/e02_torch.py', 'e02_engram/e02_plan.py',
                                           'e02_engram/e02_train.py', 'e02_engram/e02_candidate.py']),
        'host': common.host_facts(),
        'model': e02_memory.MODEL, 'runtime_arm': e02_memory.ARM,
        'base': {'arm': e02_memory.ARM, 'meaning': 'Hy-MT3-1.8B HF weights in float16, the baseline of P01',
                 'hf_directory': p01_budget.HF[e02_memory.MODEL],
                 'baseline_records': base['records']['location'] + '/records.json',
                 'baseline_records_sha256': base['records']['sha256'], 'baseline_budget_sha256': base['budget']['sha256']},
        'index': {'fit': {'file': 'results/E01/fit.json', 'sha256': common.sha256_file(common.RESULTS / 'E01' / 'fit.json')},
                  'coverage': {'file': 'results/E01/coverage.json',
                               'sha256': common.sha256_file(common.RESULTS / 'E01' / 'coverage.json')},
                  'receipt_sha256': common.sha256_file(common.RESULTS / 'E01' / 'receipt.json'),
                  'verified': receipt['verified'], 'raw_dir': raw, 'address': e02_memory.address_facts(keys)},
        'memory': dict(e02_memory.address_facts(keys), hidden=e02_memory.HIDDEN, dim=e02_memory.DIM,
                       parameters=memory, trainable_parameters=sum(memory.values()),
                       initialisation='the vector of a key starts as the mean input embedding of the tokens of the sense '
                                      'the index stored; the gate and the output projection start at zero',
                       gate='the sigmoid of a linear read of the hidden state at the hit, a scale a hit',
                       written_at='the output of the embedding, the input of the first of the %d layers, at the last '
                                  'prompt token of the matched key' % config['num_hidden_layers'],
                       refusal='keys with a second supported sense write no hit',
                       scale_not_registered='16M and 32M: the table holds one vector a verified key; a larger table '
                                            'needs a larger verified index, not empty rows'),
        'controls': {
            'off': 'the base of P01, the same runtime and budget',
            'hint': 'the base with the retrieval data of the matched keys (the form of R6.1, at most 8 hints and 2048 '
                    'bytes) appended to the user prompt; no training',
            'adapter': dict(e02_memory.ADAPTER, meaning='LoRA on the query projections of every layer: as many '
                                                      'parameters as the memory and no memory, the same steps',
                            layers=config['num_hidden_layers'], trainable_parameters=adapter,
                            within_percent=round(100 * (adapter - sum(memory.values())) / sum(memory.values()), 3)),
            'shuffled': 'the trained memory with its vectors passed along among the keys (a derangement, seed %d), '
                        'read on dev192' % e02_memory.SEED},
        'data': {'dataset': 'D03, pool SFT, as F01: the rows with the role fit are trained on, cal selects, dev_probe is '
                            'not read by this node; the hits of a row come from its prompt',
                 'inputs': facts,
                 'rows': {role: {d: sum(r['role'] == role and r['direction'] == d for r in rows) for d in common.DIRECTIONS}
                          for role in ('fit', 'cal', 'dev_probe')}},
        'recipe': recipe,
        'steps': {'per_epoch': per_epoch, 'total': total, 'warmup': max(1, int(recipe['warmup_share'] * total)),
                  'checkpoints': sorted({n for n in range(recipe['cal_every'], total + 1, recipe['cal_every'])} | {total})},
        'selection': ('the checkpoint with the lowest mean over the two directions of the token-mean cross-entropy '
                      'on the cal rows; ties go to the later step'),
        'functional_gates': GATES,
        'development_gate': f01_plan.GATE,
        'rule': RULE,
        'scope': 'R39_DENSE_R1_E02_ENGRAM_PLAN_REGISTERED_BEFORE_TRAINING',
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', default='/home/cc/.cache/mt-pruning/r39-r1-data')
    parser.add_argument('--raw', default='/home/cc/.cache/mt-pruning/r39-r1-e01-raw')
    args = parser.parse_args()
    value = build(args.data_root, args.raw)
    digest = common.write_new(common.RESULTS / NODE / 'plan.json', value)
    print(json.dumps({'node': NODE, 'keys': value['memory']['keys'], 'memory_parameters': value['memory']['trainable_parameters'],
                      'adapter_parameters': value['controls']['adapter']['trainable_parameters'], 'steps': value['steps'],
                      'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
