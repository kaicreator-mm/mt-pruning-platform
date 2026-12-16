"""R38-R6.1 memory addressing and source-aware gates (torch-free).

The historical NGRAM module always hashes a causal suffix. This module reuses the R4 key
and tag functions verbatim, adds explicit SYSTEM/SOURCE/TARGET segments, and computes
retrieval features from the source span only. A gate can only disable memory; it never
changes the frozen weights or selects an output token itself.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / 'r38_r4' / 'm01',):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import hierarchical_coverage as coverage

SEED = 20261211
ORDERS = (2, 2, 3, 3)
SIZES = coverage.SIZES
OFFSETS = (0, SIZES[0], SIZES[0] + SIZES[1], SIZES[0] + SIZES[1] + SIZES[2])
ARMS = ('prompt', 'source', 'direction', 'confidence')
SEGMENTS = {'system': 0, 'source': 1, 'target': 2}
# Fixed before any R6.1 memory run. A low-confidence source falls back exactly to memory OFF.
MIN_COVERAGE = 0.20
MIN_CONFIDENCE = 0.20
MIN_LONGEST_MATCH = 3
MIN_SOURCE_TOKENS = 3
MIN_SUPPORT2_POSITIONS = 2
MAX_AMBIGUITY = 0.05


def addresses(ids, segments, history=((), None), *, seed=SEED):
    """Addresses for each observed token, with an explicit per-request history."""
    if len(ids) != len(segments):
        raise ValueError('sequence geometry')
    sequence, new_history = coverage.keys(ids, segments, history, orders=ORDERS)
    result = []
    for keys in sequence:
        result.append([offset + coverage.tag(key, head, seed) % size
                       for head, (key, offset, size) in enumerate(zip(keys, OFFSETS, SIZES))])
    return result, new_history


def prompt_addresses(ids, continuation=(), *, seed=SEED):
    """The historical behaviour: one segment over wrapper, source and continuation."""
    sequence = list(ids) + list(continuation)
    return addresses(sequence, [SEGMENTS['system']] * len(sequence), seed=seed)


def source_addresses(ids, span, continuation=(), *, seed=SEED):
    """Addresses with wrapper, source and target as separate causal segments.

    `span` is a half-open token range inside the prompt. The continuation is segment 2, so
    the first target token never retrieves through the public wrapper or source suffix.
    """
    first, last = span
    if not 0 <= first < last <= len(ids):
        raise ValueError('source span outside prompt')
    segments = [SEGMENTS['system']] * len(ids)
    for index in range(first, last):
        segments[index] = SEGMENTS['source']
    sequence = list(ids) + list(continuation)
    segments += [SEGMENTS['target']] * len(continuation)
    return addresses(sequence, segments, seed=seed)


def prompt_mask(ids, span=None):
    """Historical prompt memory affects every position; source memory only the source span."""
    if span is None:
        return [True] * len(ids)
    first, last = span
    if not 0 <= first < last <= len(ids):
        raise ValueError('source span outside prompt')
    return [first <= index < last for index in range(len(ids))]


def source_features(ids, span, slots, *, seed=SEED):
    """Collision-safe N-gram retrieval features from source tokens only.

    `slots` is the historical fit-time tag/count index. Occupied or collided slots are not
    evidence of an exact match. No prompt-wrapper token enters these features.
    """
    first, last = span
    if not 0 <= first < last <= len(ids):
        raise ValueError('source span outside prompt')
    sequence, _ = coverage.keys(list(ids[first:last]), [SEGMENTS['source']] * (last - first),
                                orders=ORDERS)
    safe_orders, collisions, supports = [], [], []
    for keys in sequence:
        matched, collided, support = [], False, []
        for head, key in enumerate(keys):
            tag = coverage.tag(key, head, seed)
            record = slots[head].get(tag % SIZES[head], {})
            collided = collided or len(record) > 1
            if coverage.lookup(key, head, slots, seed, min_support=1):
                matched.append(ORDERS[head])
                support.append(record.get(tag, 0))
        safe_orders.append(matched)
        collisions.append(collided)
        supports.append(max(support, default=0))
    hits = [bool(orders) for orders in safe_orders]
    longest_run = run = 0
    for hit in hits:
        run = run + 1 if hit else 0
        longest_run = max(longest_run, run)
    count = len(sequence)
    safe = sum(hits)
    confidence = sum((max(orders, default=0) / 3.0) for orders in safe_orders) / count
    return {
        'source_tokens': count,
        'safe_positions': safe,
        'source_ngram_coverage': safe / count,
        'longest_match': max((max(orders, default=0) for orders in safe_orders), default=0),
        'matched_span_length': longest_run,
        'retrieval_confidence': confidence,
        'ambiguity': sum(collisions) / count,
        'collision_positions': sum(collisions),
        'support_ge2_positions': sum(value >= 2 for value in supports),
        'max_support': max(supports, default=0),
    }


def confidence_passes(features):
    """The pre-registered source retrieval gate."""
    return bool(features['source_tokens'] >= MIN_SOURCE_TOKENS
                and features['source_ngram_coverage'] >= MIN_COVERAGE
                and features['retrieval_confidence'] >= MIN_CONFIDENCE
                and features['longest_match'] >= MIN_LONGEST_MATCH
                and features['support_ge2_positions'] >= MIN_SUPPORT2_POSITIONS
                and features['ambiguity'] <= MAX_AMBIGUITY)


def decide(arm, direction, features=None):
    """Whether one memory arm is active for one row, with a serializable reason."""
    if arm not in ARMS:
        raise ValueError('unknown memory arm: %s' % arm)
    if direction not in ('my-zh', 'zh-my'):
        raise ValueError('unknown direction: %s' % direction)
    if arm == 'prompt':
        return {'enabled': True, 'reason': 'historical_prompt_memory', 'features': None}
    if features is None:
        raise ValueError('source memory needs source features')
    if arm == 'source':
        enabled, reason = True, 'source_span_memory'
    elif arm == 'direction':
        enabled = direction == 'zh-my'
        reason = 'direction_gate_zh_my' if enabled else 'direction_gate_my_zh_research_off'
    else:
        direction_on = direction == 'zh-my'
        confident = confidence_passes(features)
        enabled = direction_on and confident
        reason = ('confidence_gate_pass' if enabled else
                  'direction_gate_my_zh_research_off' if not direction_on else 'confidence_gate_fallback')
    return {'enabled': bool(enabled), 'reason': reason, 'features': features}


def config(arm, direction, features=None):
    """The runtime configuration of one row; OFF contains no source span or memory state."""
    decision = decide(arm, direction, features)
    return {'arm': arm, 'direction': direction, 'enabled': decision['enabled'],
            'reason': decision['reason'], 'source_features': decision['features'],
            'mode': 'prompt' if arm == 'prompt' else 'source'}
