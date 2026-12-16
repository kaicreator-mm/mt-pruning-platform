"""R38-R6 B03: the preference panel and the schedule of each arm.

The panel holds the reference rows of the frozen stage panel as the chosen translations and,
for each, its corrupted twin (contrast_rows.py). The development rows are those of the R5
panel, unchanged, and are never read here.

Three arms, 128 updates each, on the same pairs and with the same number of forward and
backward passes (512), under the schedule of the B01 stage:
  ce      the response cross-entropy of four chosen rows per update
  margin  the cross-entropy of two chosen rows per update plus the contrastive margin of the
          R5 task between each chosen row and its twin
  dpo     the DPO loss of two pairs per update, with the start model as the reference
An update holds its samples half per direction; every pair is drawn about equally often.
"""
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import contrast_rows
import stage_rows

ARMS = ('ce', 'margin', 'dpo')
CODE = {'ce': 'c1', 'margin': 'm2', 'dpo': 'p3'}
# Samples of one direction per update: plain cross-entropy on four rows, or two pairs.
PER_DIRECTION = {'ce': 2, 'margin': 1, 'dpo': 1}
REFERENCE_ORIGIN, REJECTED_ORIGIN = contrast_rows.REFERENCE_ORIGIN, contrast_rows.REJECTED_ORIGIN
DIRECTIONS = stage_rows.DIRECTIONS


def build(stage_panel, stage_panel_sha256, r5_panel, pairs, rejected, summary, lexicon_hash):
    """The B03 panel: the chosen rows in stage-panel order, and their twins by the record of
    the chosen row."""
    chosen = {pair['chosen'] for pair in pairs}
    rows = [row for row in stage_panel['rows']['train']
            if row['origin'] == REFERENCE_ORIGIN and row['token_record_sha256'] in chosen]
    if len(rows) != len(pairs) or sorted(rejected) != sorted(chosen):
        raise ValueError('the pairs are not one per chosen row')
    return {'rows': {'train': rows, 'rejected': {key: rejected[key] for key in sorted(rejected)},
                     'probe': r5_panel['rows']['probe'], 'generation': r5_panel['rows']['generation']},
            'pairs': pairs, 'layers': r5_panel['layers'],
            'b03': dict(summary, lexicon_sha256=lexicon_hash, stage_panel_sha256=stage_panel_sha256)}


def validate_panel(panel):
    """One pair per chosen training row; the twin shares the source's prompt and differs in
    its target tokens; no development row is among the training prompts."""
    rows, pairs = panel['rows'], panel['pairs']
    if set(rows) != {'train', 'rejected', 'probe', 'generation'}:
        raise ValueError('fixed roles required')
    rejected = rows['rejected']
    by_hash = {row['token_record_sha256']: row for row in rows['train']}
    if len(by_hash) != len(rows['train']):
        raise ValueError('a chosen row is listed twice')
    if sorted(rejected) != sorted(by_hash) or sorted(pair['chosen'] for pair in pairs) != sorted(by_hash):
        raise ValueError('every chosen row has one twin and one pair')
    for pair in pairs:
        chosen, twin = by_hash[pair['chosen']], rejected[pair['chosen']]
        for row in (chosen, twin):
            ids, start = row['ids'], row['start']
            if (not isinstance(ids, list) or len(ids) > contrast_rows.MAX_SEQUENCE
                    or not 1 <= start < len(ids) or row['direction'] not in DIRECTIONS
                    or any(type(t) is not int or t < 0 for t in ids)):
                raise ValueError('row geometry')
        if (chosen['ids'][:chosen['start']] != twin['ids'][:twin['start']]
                or chosen['direction'] != twin['direction'] or chosen['direction'] != pair['direction']
                or chosen['ids'][chosen['start']:] == twin['ids'][twin['start']:]
                or twin['origin'] != REJECTED_ORIGIN or chosen['origin'] != REFERENCE_ORIGIN
                or twin['source_record_sha256'] != pair['chosen']
                or twin['token_record_sha256'] != pair['rejected']
                or twin['token_record_sha256'] != stage_rows.digest_ids(twin['ids'])
                or chosen['token_record_sha256'] != stage_rows.digest_ids(chosen['ids'])
                or twin['pair']['semantic_difference'] != pair['semantic_difference']
                or twin['pair']['error_severity'] != pair['error_severity']
                or pair['error_severity'] != contrast_rows.SEVERITY[pair['semantic_difference']]
                or pair['chosen_tokens'] != len(chosen['ids']) - chosen['start']
                or pair['rejected_tokens'] != len(twin['ids']) - twin['start']):
            raise ValueError('a pair is not a chosen row with its twin')
    prompts = {tuple(row['ids'][:row['start']]) for row in rows['train']} | {
        tuple(row['ids'][:row['start']]) for row in rejected.values()}
    if any(tuple(row['ids'][:row['start']]) in prompts
           for role in ('probe', 'generation') for row in rows[role]):
        raise ValueError('a development row is among the training prompts')


def schedule(panel, arm, *, steps=128, seed=42):
    """The samples of one arm: `steps` updates, half of its samples per direction, every
    pair about equally often. A sample is (chosen row, twin or None for `ce`, pair)."""
    if arm not in ARMS:
        raise ValueError('unknown arm: %s' % arm)
    per = PER_DIRECTION[arm]
    rng = random.Random(seed)
    queues = {}
    for direction in DIRECTIONS:
        pairs = [pair for pair in panel['pairs'] if pair['direction'] == direction]
        if not pairs:
            raise ValueError('no pair in ' + direction)
        base, extra = divmod(steps * per, len(pairs))
        drawn = set(id(pair) for pair in rng.sample(pairs, extra))
        queue = [pair for pair in pairs for _ in range(base + (id(pair) in drawn))]
        rng.shuffle(queue)
        queues[direction] = queue
    by_hash = {row['token_record_sha256']: row for row in panel['rows']['train']}
    twins = panel['rows']['rejected']
    updates = []
    for step in range(steps):
        samples = []
        for direction in DIRECTIONS:
            for index in range(per):
                pair = queues[direction][per * step + index]
                samples.append((by_hash[pair['chosen']], None if arm == 'ce' else twins[pair['chosen']],
                                pair))
        rng.shuffle(samples)
        updates.append(samples)
    return updates


def schedule_summary(updates):
    """Counts of the samples of a schedule: passes, pairs, categories, directions."""
    samples = [sample for update in updates for sample in update]
    counts = Counter(pair['chosen'] for _, _, pair in samples)
    return {
        'updates': len(updates), 'samples': len(samples),
        'passes': sum(1 + (twin is not None) for _, twin, _ in samples),
        'max_pair_repeats': max(counts.values()) if counts else 0,
        'categories': dict(sorted(Counter(pair['semantic_difference'] for _, _, pair in samples).items())),
        'directions': dict(sorted(Counter(chosen['direction'] for chosen, _, _ in samples).items()))}


def validate_schedule(updates, panel, arm, config):
    """`initial_optimizer_steps` updates with the sample count of the arm, half per direction;
    every sample is a chosen training row with its own twin."""
    steps = config['initial_optimizer_steps']
    if arm not in ARMS or len(updates) != steps:
        raise ValueError('the schedule must hold the updates of the arm')
    per = PER_DIRECTION[arm]
    if per * 2 != (config['gradient_accumulation'] if arm == 'ce' else config['gradient_accumulation'] // 2):
        raise ValueError('the samples of an update do not match the budget')
    by_hash = {row['token_record_sha256']: row for row in panel['rows']['train']}
    twins = panel['rows']['rejected']
    for update in updates:
        if len(update) != per * len(DIRECTIONS):
            raise ValueError('every update holds the same number of samples')
        directions = dict.fromkeys(DIRECTIONS, 0)
        for chosen, twin, pair in update:
            if by_hash.get(pair['chosen']) is not chosen or chosen['direction'] != pair['direction']:
                raise ValueError('a sample is not the chosen row of its pair')
            if arm == 'ce':
                if twin is not None:
                    raise ValueError('the ce arm carries no twin')
            elif twin is not twins.get(pair['chosen']) or twin['token_record_sha256'] != pair['rejected']:
                raise ValueError('a sample does not carry the twin of its pair')
            directions[chosen['direction']] += 1
        if any(directions[d] != per for d in DIRECTIONS):
            raise ValueError('every update holds half of its samples per direction')
