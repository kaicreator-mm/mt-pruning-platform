"""L01: what the window selection, the plan, the qualification and the receipt share. CPU, torch-free.

The window is chosen by one rule over one signal, both fixed here before the signal is read from the model:
  signal    the perturbation signal of a layer on the admitted loop fit rows: the KL divergence between the
            next-token distribution of the base and of the base whose stream after that layer carries Gaussian
            noise of a twentieth of its norm at every token, read at the target positions of the row and averaged
            over them, then over the rows of a direction, then over the directions;
  rule      of all windows of 2, 3 and 4 consecutive layers, the one with the highest mean signal; a window whose
            score lies within one percent of the best is preferred when it is smaller; among equals the earlier.
The state signal (how far a layer moves the stream) is recorded beside it and chooses nothing.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import admission  # noqa: E402
import common  # noqa: E402

NODE = 'L01'
MODEL = 'hy-mt3-1.8b'
ARM = 'hf18-fp16'
SIZES = (2, 3, 4)
NEAR = 0.99                         # a window within one percent of the best score counts as tied with it
EPSILON = 0.05                      # the norm of the perturbation, relative to the norm of the stream
SEED = 0
CODE = ['l01_loop/l01_common.py', 'l01_loop/l01_select.py', 'l01_loop/l01_plan.py', 'l01_loop/l01_model.py',
        'l01_loop/l01_qualify.py']
CHECKS = {
    'init_equals_the_base': 'each structural arm, before its first update, gives the logits of the base on the probe '
                            'rows exactly (no difference at all, the same choice at every position)',
    'kv_of_each_logical_visit': 'after a prefill of T tokens the cache holds the 32 layers plus one entry a layer of '
                                'the second pass (loop, equal_compute_nonloop), each of T keys; the entries of the first visit equal '
                                'those of the base; the entries of the second equal keys and values recomputed from '
                                'the stream of the second visit (difference at most 1e-3) and differ from the first '
                                'visit under a non-zero re-entry',
    'incremental_equals_full_prefix': 'fed token by token with the cache, an arm picks at every compared position the '
                                      'token a forward over the whole prefix picks, wherever the two best tokens of '
                                      'the full prefix are 0.5 apart or more; read under a test state with an identity '
                                      'output and under the trained state; near ties are counted and reported',
    'non_zero_learnable_state': 'the gradient of O is not zero at the first step, that of R from the second step on '
                                '(from the first in direct); after the steps O is not zero and moves the stream, and '
                                'the mean loss of the last ten steps is below the loss of the first',
    'reload_reproduces': 'the state saved and restored on a freshly loaded base gives the answers of the trained arm '
                         '(the same choice everywhere, logits within 0.01)',
    'cost_is_bounded': 'under the trained state: a decoded token of loop costs at most 1.35 times one of the base, '
                       'a prefill at most 1.35 times the base, and a training step of loop needs at most 1.5 times '
                       'the peak memory of direct; the analytic extra is the share of the window in the layers',
}
DECODER_COST, PREFILL_COST, MEMORY_COST = 1.35, 1.35, 1.5
RELOAD_TOLERANCE, KV_TOLERANCE, MARGIN = 0.01, 1e-3, 0.5
RECIPE = {'optimizer': 'AdamW', 'lr': 1e-4, 'weight_decay': 0.0, 'warmup_share': 0.05, 'steps': 60,
          'rows_per_direction_per_step': 8, 'microbatch_rows': 4, 'gradient_clip': 1.0, 'max_sequence': 1024,
          'loss_weighting': 'direction', 'gradient_checkpointing': True, 'seed': SEED, 'watch_at': (0, 20, 40, 60),
          'meaning': 'the steps repeat the admitted loop fit rows to read whether the state learns: a structural '
                     'reading, not a training recipe'}


def loop_rows(data_root):
    """The admitted loop fit rows with their tokens under the 1.8B, laid out as f01_train lays its rows."""
    receipt = common.read_json(common.RESULTS / 'D03' / 'receipt.json')
    names = ('rows.jsonl', 'tokens-%s.jsonl' % MODEL)
    facts = {}
    for name in names:
        digest = common.sha256_file(Path(data_root) / 'd03-v2' / name)
        if digest != receipt['snapshot'][name]['sha256']:
            raise RuntimeError('D03 output changed since its receipt: %s' % name)
        facts[name] = digest
    accepted, facts['loop_review_sha256'] = admission.admitted(data_root, 'loop')
    tokens = {row['id']: row for row in common.read_jsonl(Path(data_root) / 'd03-v2' / names[1])}
    rows = []
    for row in accepted:
        token = tokens.get(row['id'])
        if token is None or not token['prompt_ids'] or not token['response_ids']:
            raise RuntimeError('no tokens for the admitted row %s' % row['id'])
        prompt, response = token['prompt_ids'], token['response_ids']
        rows.append({'id': row['id'], 'track': row['track'], 'role': row['role'], 'direction': row['direction'],
                     'family': row['family'], 'group': row['group'],
                     'input_ids': prompt + response, 'labels': [-100] * len(prompt) + list(response),
                     'prompt': len(prompt), 'length': len(prompt) + len(response)})
    if {row['direction'] for row in rows} != set(common.DIRECTIONS):
        raise RuntimeError('both directions require admitted loop fit rows')
    return rows, facts


def windows(signal):
    """Every window of the sizes, with the mean of the signal over its layers."""
    out = []
    for size in SIZES:
        for start in range(0, len(signal) - size + 1):
            out.append({'start': start, 'size': size, 'score': sum(signal[start:start + size]) / size})
    return out


def choose(candidates):
    """The rule: the best score; within NEAR of it the smaller window; among equals the earlier."""
    if not candidates:
        raise ValueError('no window')
    best = max(candidate['score'] for candidate in candidates)
    near = [candidate for candidate in candidates if candidate['score'] >= NEAR * best]
    smallest = min(candidate['size'] for candidate in near)
    return max((candidate for candidate in near if candidate['size'] == smallest),
               key=lambda candidate: (candidate['score'], -candidate['start']))
