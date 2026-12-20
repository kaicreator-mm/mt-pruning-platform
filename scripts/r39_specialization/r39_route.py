"""The nodes the Task DAG routes: X01 selects among the candidates that passed the development gate; Q01, Q02,
K02, K03 and L02 run only on routes this round opened or closed. CPU, torch-free.

  python -I -B scripts/r39_specialization/r39_route.py NODE

A node is skipped by its route when its condition does not hold, and the receipt says which dependency
the condition failed on. X01 keeps the bases when no new candidate passed the full development gate and
closes the later qualification; nothing is promoted on a cross-entropy or a proxy. Q01 never reads the
holdout: without an admitted independent set it is blocked.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import p01_budget  # noqa: E402

CODE = ['r39_route.py']
CANDIDATES = ('F01', 'F02', 'E02', 'K02', 'K03', 'L02')      # the nodes X01 selects among, in the order of the DAG


def dag():
    value = common.read_json(common.RESULTS.parent / 'task-dag.json')
    return value['conditions'], {node['id']: node for node in value['nodes']}


def receipt(node):
    path = common.RESULTS / node / 'receipt.json'
    if not path.is_file():
        return None, None
    value = common.read_json(path)
    if value.get('node') != node:
        raise RuntimeError('receipt node mismatch: ' + node)
    return value, common.sha256_file(path)


def head(node):
    routes, nodes = dag()
    return {
        'node': node, 'title': common.node(node)['title'], 'recorded_at': common.now(), 'operator': p01_budget.OPERATOR,
        'code_commit': common.git('rev-parse', 'HEAD'), 'code_sha256': common.code_sha256(CODE), 'host': common.host_facts(),
        'run_if': nodes[node]['run_if'], 'condition': routes[nodes[node]['run_if']], 'after_terminal': nodes[node]['after_terminal'],
        'work': nodes[node]['work'], 'acceptance': nodes[node]['acceptance'],
    }


def dependencies(names):
    out = {}
    for name in names:
        value, digest = receipt(name)
        out[name] = {'status': value['status'] if value else 'NOT_RUN', 'receipt_sha256': digest,
                     'new_candidate': value.get('new_candidate') if value else None}
    return out


def skipped(node, failed, detail):
    """The receipt of a node whose route did not open."""
    value = dict(head(node), status='SKIPPED_CONDITION', dependencies=dependencies(dag()[1][node]['after_terminal']),
                 failed_on=failed,
                 detail=detail, run=False,
                 scope='R39_DENSE_R1_%s_SKIPPED_BY_ROUTE_NOT_A_QUALITY_RESULT' % node)
    return value, common.write_new(common.RESULTS / node / 'receipt.json', value)


def select():
    """X01: the 7B and the 1.8B apart; a new candidate only when one passed the full development gate."""
    _, nodes = dag()
    found = dependencies(CANDIDATES)
    passed = [name for name in CANDIDATES if found[name]['status'] == 'PASS' and found[name]['new_candidate']]
    eighteen, _ = receipt('F01')
    seven, _ = receipt('F02')
    value = dict(head('X01'), status='PASS' if passed else 'COMPLETE_NEGATIVE',
                 candidates=found, passed=passed,
                 selection=('one qualified item: it passes straight through' if len(passed) == 1 else
                            '%d qualified items: the most valuable complementary combination would be verified on one base, '
                            'with the memory, LoRA and Loop interactions read' % len(passed) if passed else
                            'no new candidate passed the full development gate: the bases stay and the later qualification is closed'),
                 usable_start={'hy-mt3-1.8b': (eighteen or {}).get('usable_start'), 'hy-mt3-7b': (seven or {}).get('usable_start')},
                 new_qualification_closed=not passed, promoted_on_cross_entropy_or_proxy=False,
                 scope='R39_DENSE_R1_X01_SELECTION_NOT_AN_INDEPENDENT_QUALIFICATION')
    return value, common.write_new(common.RESULTS / 'X01' / 'receipt.json', value)


def pending(node, state, detail):
    # Scheduling decisions are never written as terminal receipts.
    return {'node': node, 'status': state, 'detail': detail, 'run': False}, None


def build(node):
    parents = dag()[1][node]['after_terminal']
    deps = {name: receipt(name)[0] for name in parents}
    waiting = [name for name, rec in deps.items() if not rec or rec.get('status') not in common.TERMINAL]
    if waiting:
        return pending(node, 'WAITING', 'nonterminal dependencies: ' + ','.join(waiting))
    if node == 'X01':
        # A historical skip caused by a missing dependency must not close a new round.
        for name in ('L02', 'K02', 'K03'):
            for parent, bound in deps[name].get('dependencies', {}).items():
                current, digest = receipt(parent)
                if not current or current.get('status') not in common.TERMINAL or digest != bound.get('receipt_sha256'):
                    return pending(node, 'WAITING', 'stale route: ' + name)
        return select()
    if node in ('K02', 'K03'):
        model, flag = ('F01', 'usable18') if node == 'K02' else ('F02', 'usable7')
        if deps['K01']['status'] != 'PASS':
            return skipped(node, 'K01', 'no admitted teacher set')
        if deps[model].get(flag) is not True:
            return skipped(node, model, 'no usable model')
        return pending(node, 'READY', 'matched-source distillation and reference control')
    if node == 'L01':
        if deps['F01'].get('usable18') is not True:
            return skipped(node, 'F01', 'no usable 1.8B start')
        if deps['D03']['status'] != 'PASS':
            return skipped(node, 'D03', 'no D03 structure')
        import admission
        try:
            rows, pin = admission.admitted(admission.ROOT, 'loop')
        except (RuntimeError, OSError, KeyError, ValueError) as error:
            return pending(node, 'WAITING', str(error))
        return pending(node, 'READY', {'pairs': len(rows) // 2, 'review_sha256': pin})
    if node == 'L02':
        if deps['L01']['status'] != 'PASS':
            return skipped(node, 'L01', 'structure did not qualify')
        return pending(node, 'READY', 'matched teacher' if deps['K01']['status'] == 'PASS' else 'CE_ONLY')
    x01, _ = receipt('X01')
    if node == 'Q01':
        if x01 and x01['status'] == 'PASS':
            value = dict(head('Q01'), status='BLOCKED', dependencies=dependencies(['X01']), run=False,
                         missing_condition='an admitted independent two-way research set that was never exposed',
                         holdout_read=False,
                         detail='there is no independent set: the holdout is not read (the acceptance of the node)',
                         scope='R39_DENSE_R1_Q01_INDEPENDENT_EVALUATION_BLOCKED_HOLDOUT_NOT_READ')
            return value, common.write_new(common.RESULTS / node / 'receipt.json', value)
        return skipped(node, 'X01', 'X01 is not PASS: there is no candidate to evaluate independently')
    if node == 'Q02':
        if deps['Q01']['status'] == 'PASS':
            return pending(node, 'READY', 'native qualification')
        return skipped(node, 'Q01', 'Q01 did not pass: no candidate was frozen for a native export')
    raise SystemExit('%s is not routed by this module' % node)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('node', choices=('X01', 'Q01', 'Q02', 'K02', 'K03', 'L01', 'L02'))
    args = parser.parse_args()
    value, digest = build(args.node)
    print(json.dumps({'node': args.node, 'status': value['status'], 'failed_on': value.get('failed_on'),
                      'detail': value.get('detail'), 'passed': value.get('passed'), 'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
