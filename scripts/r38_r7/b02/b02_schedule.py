"""R38-R7 B02: the registered budget, the arms and the data schedule.

Frozen on 2026-12-17 before any training: three matched adapter arms of 131,072 trainable
parameters on the frozen K64 (start S0), trained on the same 256 rows of the R7 Dataset
Factory in the same order with the same optimizer, 64 updates of four rows each, checkpoints
at 32 and 64 updates. Every row is used at most once; each update holds two capability
pools in both directions. Torch-free.
"""
import math
import random

WIDTH, LAYERS = 2048, (3, 8, 15, 31)
BUDGET = 131072
ARMS = {
    'F2': {'kind': 'attention', 'rank': 8, 'alpha': 16,
           'sites': 'attention output of blocks 3, 8, 15, 31', 'parameters': 4 * 2 * WIDTH * 8},
    'F3': {'kind': 'shared', 'rank': 8, 'alpha': 16,
           'sites': 'shared expert output of blocks 3, 8, 15, 31', 'parameters': 4 * 2 * WIDTH * 8},
    'F4': {'kind': 'routed', 'rank': 4, 'alpha': 8, 'experts_per_layer': 2,
           'sites': 'two routed experts of blocks 3, 8, 15 and 31 selected by routing mass '
                    'on the training rows', 'parameters': 4 * 2 * 2 * WIDTH * 4}}
UPDATES, ACCUM, WARMUP = 64, 4, 6
CHECKPOINTS = (32, 64)
LR, WEIGHT_DECAY, CLIP, SEED, DATA_SEED = 1e-4, 0.01, 1.0, 42, 20261217
POOLS = ('rare_word_loanword', 'entity_poi', 'number_time_unit', 'negation_roles',
         'long_sentence', 'general_retention')
DIRECTIONS = ('my-zh', 'zh-my')
CONTROLS = ('S0', 'F0')            # S0: A03 torch baseline; F0: zero adapter on the B02 runtime
SCREEN_STEPS = (32, 64)


def config(arm):
    if arm not in ARMS:
        raise ValueError('unknown arm: %s' % arm)
    spec = ARMS[arm]
    return {'arm': arm, 'kind': spec['kind'], 'rank': spec['rank'], 'alpha': spec['alpha'],
            'layers': list(LAYERS), 'sites': spec['sites'], 'trainable_parameters': spec['parameters'],
            'initialization': 'down_random_up_zero', 'scale': spec['alpha'] / spec['rank'],
            'optimizer': {'name': 'AdamW', 'learning_rate': LR, 'weight_decay': WEIGHT_DECAY,
                          'gradient_clip': CLIP, 'rows_per_update': ACCUM, 'warmup_updates': WARMUP,
                          'scheduler': 'cosine', 'updates': UPDATES, 'seed': SEED},
            'loss': 'response-token cross entropy; every row weighted equally',
            'checkpoints': list(CHECKPOINTS)}


def plan(rows):
    """The 256 training rows in their fixed order. Twelve buckets (pool x direction) are
    shuffled with the data seed and drawn round-robin, so four consecutive rows are four
    different buckets and every update holds two pools in both directions."""
    buckets = {}
    keys = [(pool, direction) for pool in POOLS for direction in DIRECTIONS]
    for index, key in enumerate(keys):
        members = [r for r in rows if (r['capability'], r['direction']) == key]
        if len(members) < UPDATES * ACCUM // len(keys) + 1:
            raise ValueError('a pool bucket is too small: %s' % (key,))
        random.Random(DATA_SEED + index).shuffle(members)
        buckets[key] = members
    order = []
    for _ in range(UPDATES * ACCUM // len(buckets) + 1):
        for key in keys:
            if buckets[key]:
                order.append(buckets[key].pop())
    chosen = order[:UPDATES * ACCUM]
    # A dataset pair yields two directional rows that share a sample id; the token record
    # is the identity of a row.
    if len({row_key(r) for r in chosen}) != UPDATES * ACCUM:
        raise ValueError('a row is scheduled twice')
    return chosen


def row_key(row):
    return row.get('token_record_sha256') or row['sample_id']


def updates(order):
    return [order[i:i + ACCUM] for i in range(0, len(order), ACCUM)]


def learning_rate(step, base=LR):
    """Warmup over the first updates, then cosine (the R38-R5 schedule)."""
    if step <= WARMUP:
        return base * step / WARMUP
    progress = (step - 1 - WARMUP) / (UPDATES - WARMUP)
    return base * 0.5 * (1 + math.cos(math.pi * progress))


def select_experts(mass, per_layer=ARMS['F4']['experts_per_layer']):
    """The routed experts of each selected layer by summed routing mass; ties by expert id."""
    return {str(layer): [int(e) for e in sorted(mass[str(layer)],
                                        key=lambda e: (-mass[str(layer)][e], int(e)))[:per_layer]]
            for layer in LAYERS}
