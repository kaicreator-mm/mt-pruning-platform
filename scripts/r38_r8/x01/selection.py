"""R38-R8 X01: the single-candidate choice and the combination ablation. CPU, standard library only.

X01 passes one valid candidate on, or compares the best single candidate with one complementary
combination by direction; L01 and L02 share a source and one of them is chosen. A candidate
enters X01 only when its node hands one over: a candidate with a hash that passed the
development gate R7-GATE-v1 with a matched ablation of its mechanism (the gate of R00).

This script reads the four upstream records. When none hands over a candidate, X01 is skipped
by condition, with the disposition of each upstream node: that is not a negative result. When
one does, the script stops before the comparison: the combination ablation is work of its own.

  python -I -B scripts/r38_r8/x01/selection.py [--results DIR] [--output DIR] [--code-commit SHA]
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parents[0]) not in sys.path:
    sys.path.insert(0, str(HERE.parents[0]))

import r8_common  # noqa: E402

NODE = 'X01'
UPSTREAM = ('D04', 'N02', 'L01', 'L02')
GATE = 'R7-GATE-v1'
SKIPPED, PASSED, NEEDED = 'X01_SKIPPED_NO_QUALIFIED_CANDIDATE', 'X01_CANDIDATE_PASSED_ON', 'X01_COMBINATION_NEEDED'
EXPERIMENT = 'r38-r8-x01-selection-20261219'
RULE = ('one valid candidate is passed on; several are compared first as the best single candidate and one '
        'complementary combination, by direction; L01 and L02 share a source and one is chosen; the simplest '
        'qualified model is kept by the registered rule, a failed combination keeps the qualified single, and '
        'nothing qualified skips the node (task-dag X01)')
GATE_RULE = ('a candidate must pass the full gate against S0 and carry a matched ablation of its mechanism; '
             'one candidate passes through, several: one complementary combination at most (R00)')
# how each upstream ended when it hands over nothing: a valid experiment that negated its
# hypothesis, a condition that failed, or a measurement that stopped before the gate
DISPOSITION = {
    'D04_NOT_ADMITTED_NO_PASSING_D_SCHEME': ('COMPLETE_NEGATIVE', 'no offline scheme of D01 to D03 generalizes, '
                                              'so no compensation was trained'),
    'N02_NOT_RELEASED_NO_RETRIEVAL_GAIN': ('SKIPPED_CONDITION', 'N01 verified no retrieval gain, so no new memory '
                                               'was trained'),
    'L02_SKIPPED_NO_LAYER_SIGNAL': ('SKIPPED_CONDITION', 'B02 passed no cell, so the window has no layer signal'),
    'L01_MODULES_CARRY_ON': ('MEASURED_NOT_GATED', 'modules lower the cal loss, but the development gate was not run'),
    'L01_MODULES_TO_SEMANTIC_REVIEW': ('MEASURED_NOT_GATED', 'modules change tokens and pass the mechanical step '
                                       'of SCREEN-64, but the authored semantic review is not bound'),
    'L01_SCREEN_OFF_PAIRING_FAILED': ('TECHNICAL_FAILURE', 'the OFF pairing of an arm did not reproduce the base '
                                      'generation: the screens are not read'),
    'L01_NO_MODULE_CHANGES_GENERATION': ('COMPLETE_NEGATIVE', 'every module generates the tokens of the base on '
                                         'SCREEN-64: the gain of the cal loss does not reach the generation'),
    'L01_NO_MODULE_PASSES_SCREEN_MECHANICAL': ('COMPLETE_NEGATIVE', 'every module that changes tokens loses chrF++ '
                                                'in a direction of SCREEN-64'),
    'L01_NO_MODULE_IMPROVES_CAL': ('COMPLETE_NEGATIVE', 'no module lowers the cal loss with an interval below zero')}
# the record of a node is its concluding artifact: the last one present of its list
CONCLUDING = {'D04': ('candidate.json',), 'N02': ('candidate.json',), 'L01': ('candidate.json', 'screen.json'),
              'L02': ('candidate.json',)}


def concluding(results, node):
    """The record of a node: its concluding artifact, the last one present of its list."""
    present = [name for name in CONCLUDING[node] if (results / node / name).is_file()]
    if not present:
        raise SystemExit('%s is not terminal: %s is missing' % (node, results / node / CONCLUDING[node][0]))
    return results / node / present[-1]


def handoff(record):
    """What an upstream record hands to X01, or None. A handover without its gate is refused."""
    item = record.get('handoff')
    if not item:
        return None
    if item.get('gate') != GATE or item.get('status') != 'PASS' or not item.get('candidate_sha256'):
        raise ValueError('a handover needs the gate %s passed and the hash of the candidate' % GATE)
    return item


def disposition(node, record):
    status = record.get('status')
    if status not in DISPOSITION:
        raise ValueError('%s ended as %s: no disposition is registered for it' % (node, status))
    kind, reason = DISPOSITION[status]
    return {'status': status, 'kind': kind, 'reason': reason, 'candidate': record.get('candidate'),
            'next_action': record.get('next_action'), 'code_commit': record.get('code_commit')}


def select(records):
    """`records`: every upstream node with its terminal record."""
    missing = [node for node in UPSTREAM if node not in records]
    if missing:
        raise RuntimeError('upstream nodes are not terminal: %s' % missing)
    nodes = {node: disposition(node, records[node]) for node in UPSTREAM}
    handed = {node: handoff(records[node]) for node in UPSTREAM}
    candidates = {node: item for node, item in handed.items() if item}
    base = {'schema': 'R38-R8-X01-SELECTION-v1', 'node': NODE, 'rule': RULE, 'gate': GATE_RULE,
            'upstream': nodes, 'candidates': candidates, 'promotion_eligible': False}
    if not candidates:
        return dict(base, status=SKIPPED, selected=None,
                    reason='no upstream node hands over a candidate that passed the development gate: there is '
                           'nothing to pass on or to combine',
                    negative=[],
                    technical_failures=[node for node, item in nodes.items() if item['kind'] == 'TECHNICAL_FAILURE'],
                    missing_evidence=[{'node': node, 'what': item['reason']} for node, item in nodes.items()
                                      if item['kind'] == 'MEASURED_NOT_GATED'],
                    not_negative=[node for node, item in nodes.items() if item['kind'] != 'COMPLETE_NEGATIVE'])
    if len(candidates) == 1:
        node, item = next(iter(candidates.items()))
        return dict(base, status=PASSED, selected={'node': node, **item},
                    reason='one candidate passed the development gate and is passed on to Q01')
    return dict(base, status=NEEDED, selected=None,
                reason='several candidates passed the gate: the comparison of the best single candidate with one '
                       'complementary combination is not written; nothing is selected by this script')


def experience_record(result, code_commit):
    skipped = result['status'] == SKIPPED
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': 'at least one mechanism of the round hands over a candidate that passed the development gate',
        'historical_basis': RULE,
        'code_commit': code_commit,
        'model_identity': 'none loaded; X01 reads the records of %s' % ', '.join(UPSTREAM),
        'data_identity': 'no row read; the records of the round under docs/research/r38-r8/results',
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': 'none',
        'actual_generation': 'none',
        'positive_findings': ['the rule was applied to four terminal records: %s'
                              % '; '.join('%s %s' % (node, item['status']) for node, item in result['upstream'].items())],
        'negative_findings': [
            'no candidate to pass on or to combine: the selection is skipped by condition, not negated']
            + (['measured but not gated: %s' % ', '.join(item['node'] for item in result['missing_evidence'])]
               if result.get('missing_evidence') else [])
            + (['upstream technical failure, not a negative result: %s' % ', '.join(result['technical_failures'])]
               if result.get('technical_failures') else []),
        'root_cause': result['reason'] if skipped else 'not a failure',
        'remaining_uncertainty': (
            'a node that stopped before the gate (%s) may still hold a candidate: its record names the next '
            'action; a skip here says nothing about its quality' % ', '.join(
                item['node'] for item in result['missing_evidence'])
            if result.get('missing_evidence') else
            'no upstream node stopped before the gate: each ends as a negative result or a conditional skip, and '
            'what a later round finds is not bounded by this record'),
        'resource_usage': 'CPU only, standard library, under a second; no GPU, no lease',
        'reuse_value': 'the disposition of every upstream node with the registered rule of the selection',
        'next_action': ('a later round that runs the missing gate of a measured node starts from its record; a round '
                        'with several gated candidates writes the combination ablation before calling this script'
                        if skipped else 'Q01 locks the candidate and its hash'),
        'scope': 'R38_R8_CONDITIONAL_SKIP_NOT_A_NEGATIVE_RESULT' if skipped else 'R38_R8_SELECTION'}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--results', default=str(r8_common.RESULTS))
    parser.add_argument('--output', default=None)
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    results = Path(args.results)
    records = {node: json.loads(concluding(results, node).read_bytes()) for node in UPSTREAM}
    result = select(records)
    result.update(written_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                  code_commit=args.code_commit,
                  records_sha256={node: r8_common.sha256_file(concluding(results, node)) for node in UPSTREAM})
    out = Path(args.output or results / NODE)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'selection.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(result, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    r8_common.write_experience(out / 'experience' / (EXPERIMENT + '.yaml'), experience_record(result, args.code_commit))
    print(json.dumps({'status': result['status'], 'candidates': sorted(result['candidates'])}, indent=1))
    return 0 if result['status'] != NEEDED else 2


if __name__ == '__main__':
    raise SystemExit(main())
