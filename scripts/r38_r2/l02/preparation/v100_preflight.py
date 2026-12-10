"""L02 preparation: validate a proposed experiment envelope, never dispatch.
Only rank/depth primitives are prepared here. A separately authenticated L01
positive receipt, JIT/Claim and independent review are still required.
"""
import hashlib
import json
import re
from pathlib import Path

RANKS = (4, 16, 32, 64)
DEPTHS = (2, 3, 4)
WINDOWS = ((3, 3), (15, 18))
CAPS = {'arms': 6, 'updates': 1800, 'requests': 768}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate(receipt_bytes, expected_receipt_sha, plan):
    """Validate an envelope against caller-authenticated receipt bytes.

    The receipt schema is a proposed handoff, not a substitute for the actual
    authoritative L01 terminal/reviewer receipt. This function cannot authenticate
    a reviewer or create a task claim. A successful result never authorizes work.
    """
    require(digest(receipt_bytes) == expected_receipt_sha, 'L01 receipt hash')
    receipt = json.loads(receipt_bytes)
    require(receipt.get('schema') == 'l02-preparation-input/v1', 'receipt schema')
    require(receipt.get('disposition') == 'POSITIVE_L01' and receipt.get('requests_reconciled') == 192,
            'L01 positive complete disposition required')
    require(receipt.get('semantic_review') == 'PASS' and receipt.get('both_directions') is True,
            'L01 semantic and bidirectional qualification required')
    base = receipt['baseline']
    require(base['arm'] in ('L3_LOOP', 'L15_18_LOOP'), 'no qualified recurrent baseline')
    window = tuple(base['window'])
    require(window == ((3, 3) if base['arm'] == 'L3_LOOP' else (15, 18)), 'baseline window')
    require(base['rank'] == 4 and base['visits'] == 2, 'L01 baseline shape')
    for name in ('checkpoint_sha256', 'fit_sha256', 'eval_sha256'):
        require(isinstance(base.get(name), str) and re.fullmatch('[0-9a-f]{64}', base[name]), 'baseline digest')
    require(plan.get('schema') == 'l02-preparation-plan/v1', 'plan schema')
    require(plan.get('receipt_sha256') == expected_receipt_sha, 'plan receipt binding')
    require(plan.get('checkpoint_sha256') == base['checkpoint_sha256'], 'checkpoint binding')
    require(plan.get('fit_sha256') == base['fit_sha256'] and plan.get('eval_sha256') == base['eval_sha256'], 'role binding')
    require(tuple(plan.get('window', ())) == window, 'window drift')
    candidates = plan.get('candidates')
    require(isinstance(candidates, list) and 1 <= len(candidates) <= 3, 'candidate cap')
    seen = set()
    for c in candidates:
        require(type(c['rank']) is int and type(c['visits']) is int and c['rank'] in RANKS and c['visits'] in DEPTHS, 'candidate shape')
        require((c['rank'] != 4) + (c['visits'] != 2) == 1, 'single-axis candidate required')
        axis = 'rank' if c['rank'] != 4 else 'depth'
        require(c.get('axis') == axis, 'axis mismatch')
        key = (c['rank'], c['visits'])
        require(key not in seen, 'duplicate candidate')
        seen.add(key)
    # Explicit matched arms; each candidate has exactly one independent control.
    # Reuse is not assumed: conservative pair accounting until JIT review.
    arms = 2 * len(candidates)
    updates, requests = plan.get('updates_per_arm'), plan.get('requests_per_arm')
    require(type(updates) is int and updates > 0 and type(requests) is int and requests > 0, 'matched budget')
    totals = {'arms': arms, 'updates': arms * updates, 'requests': arms * requests}
    require(all(totals[k] <= CAPS[k] for k in CAPS), 'outer cap exceeded')
    return {'status': 'PREPARATION_ONLY_NOT_AUTHORIZED', 'receipt_sha256': expected_receipt_sha,
            'baseline': base['arm'], 'candidate_count': len(candidates), 'totals': totals,
            'required_before_dispatch': ['authoritative L01 terminal and independent acceptance',
                                         'current exact L02 JIT and Claim', 'actual checkpoint/role byte pins',
                                         'matched control design and actual native preflight', 'resource and quality gates']}


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('receipt', type=Path)
    p.add_argument('expected_receipt_sha')
    p.add_argument('plan', type=Path)
    a = p.parse_args()
    print(json.dumps(validate(a.receipt.read_bytes(), a.expected_receipt_sha, json.loads(a.plan.read_text())), indent=2))


if __name__ == '__main__':
    main()
