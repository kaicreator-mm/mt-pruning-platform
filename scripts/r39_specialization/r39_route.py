"""The nodes the Task DAG routes: X01 selects among the candidates that passed the development gate; Q01, Q02,
K02, K03 and L02 run only on routes this round opened or closed; the nodes of a registered increment
(docs/research/r39-specialization/task-dag-increments.json) on theirs. CPU, torch-free.

  python -I -B scripts/r39_specialization/r39_route.py NODE

A node is skipped by its route when its condition does not hold, and the receipt says which dependency
the condition failed on. X01 keeps the bases when no new candidate passed the full development gate and
closes the later qualification; nothing is promoted on a cross-entropy or a proxy. A skip counts at X01 only
while it binds every dependency of its node and each of them still counts: a skip that binds none is a stale
route, not a closed one. D03 is a data entry as long as its structure passed, the receipt being PASS or the
build of a structure that passed with admission pending: the qualified subset is the review admission.py
pins. Q01 never reads the holdout: without an admitted independent set it is blocked.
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
ROUTED = ('X01', 'Q01', 'Q02', 'K02', 'K03', 'L01', 'L02')        # the nodes of version 1.0 this module routes
INCREMENT = ('K01A', 'K01B', 'K01C', 'K01D', 'K01E', 'K02A', 'K02B', 'K02C', 'K02D', 'K02E', 'L02B')
READY = {
    'K01A': 'the source pack over the admitted teacher_source rows: 64 a direction for the pilot, then the pool',
    'K01B': 'the shards as the Drive holds them: hashes, lineage, two readers, admission, the format for the 1.8B',
    'K01C': 'the K128 teacher on the sources of the pack, under the lease: identity read first, 64 a direction first',
    'K01D': 'the 7B control teacher sets as they were admitted; no further generation',
    'K01E': 'the teachers on their common sources; the selection rule registered before any reading',
    'K02A': 'the 1.8B on the admitted Gemini translations, beside its reference control on the same sources',
    'K02B': 'the 1.8B on the admitted 30B translations, beside its reference control on the same sources',
    'K02C': 'the 1.8B on the translations the registered rule selected, beside its reference control on the same sources',
    'K02D': 'the 1.8B on the verified references of the common sources',
    'K02E': 'the 1.8B on the admitted 7B translations, beside its reference control on the same sources',
    'L02B': 'the Loop on the data of the best teacher, beside the plain 1.8B on the same data and the CE-only Loop',
}


def dag():
    """Version 1.0 of the Task DAG and its registered increments, as common.load_plan() reads them."""
    value = common.load_plan()
    return value['conditions'], {node['id']: node for node in value['nodes']}


def receipt(node):
    """The receipt of a node that counts: the one recorded last. A rerun writes another name and leaves what
    came before as it is, so a historical skip does not close a route that opened since."""
    value, _, digest = common.current_receipt(node)
    return value, digest


def head(node):
    routes, nodes = dag()
    return {
        'node': node, 'title': nodes[node]['title'], 'recorded_at': common.now(), 'operator': p01_budget.OPERATOR,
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


def skipped(node, failed, detail, write=True):
    """The receipt of a node whose route did not open; with write=False the decision only."""
    value = dict(head(node), status='SKIPPED_CONDITION', dependencies=dependencies(dag()[1][node]['after_terminal']),
                 failed_on=failed,
                 detail=detail, run=False,
                 scope='R39_DENSE_R1_%s_SKIPPED_BY_ROUTE_NOT_A_QUALITY_RESULT' % node)
    return (value, common.write_receipt(node, value, 'route')) if write else (value, None)


def structure(receipt_value):
    """D03 as a data entry: PASS, or the receipt of a build whose structure passed while admission was pending
    (D02 and D03 write BLOCKED until the reviews are bound). The rows a node may use are the admitted ones."""
    return bool(receipt_value) and (receipt_value['status'] == 'PASS' or receipt_value.get('structure_passed') is True)


def admitted(purpose):
    """(rows, pin) of a track admission.py binds, or ([], why) when nothing is bound."""
    import admission
    try:
        return admission.admitted(admission.ROOT, purpose)
    except (RuntimeError, OSError, KeyError, ValueError) as error:
        return [], str(error)


def select(write=True):
    """X01: the 7B and the 1.8B apart; a new candidate only when one passed the full development gate."""
    names = common.candidates()
    found = dependencies(names)
    passed = [name for name in names if found[name]['status'] == 'PASS' and found[name]['new_candidate']]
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
    return (value, common.write_receipt('X01', value, 'selection')) if write else (value, None)


def pending(node, state, detail):
    # Scheduling decisions are never written as terminal receipts.
    return {'node': node, 'status': state, 'detail': detail, 'run': False}, None


def increment(node, deps):
    """The condition of a node of an increment, read from the receipts of its dependencies: None when it holds,
    else the dependency it failed on and why. The facts of common.FACT_KEYS are read where a receipt keeps them
    (usable18 on F01, teacher30b_ready on K01A, multi_teacher_rule on K01E) or in the review admission.py pins."""
    rec = dict(deps)
    for name in ('F01', 'K01A', 'K01B', 'K01C', 'K01D', 'K01E'):      # a condition may read a node the node does not wait on
        if name not in rec:
            rec[name] = receipt(name)[0]
    deps = {k: v for k, v in rec.items() if v}                          # a receipt that does not exist is no dependency
    passed = {k: v['status'] == 'PASS' for k, v in deps.items()}
    if node == 'K01A':
        if not structure(deps['D03']):
            return 'D03', 'no D03 structure'
        rows, pin = admitted('teacher_source')
        return None if rows else ('D03', 'no admitted teacher_source review: the pack has no rows to draw from')
    if node in ('K01B', 'K01D'):
        return None
    if node == 'K01C':
        return None if deps['K01A'].get('teacher30b_ready') is True else (
            'K01A', 'the 30B-A3B model and its inference chain are not verified')
    if node == 'K01E':
        return None if any(passed[k] for k in ('K01B', 'K01C', 'K01D')) else (
            'K01B', 'no teacher has admitted translations: there is nothing to compare')
    if node in ('K02A', 'K02B', 'K02C') and not passed['K01E']:
        return 'K01E', 'no teacher comparison with a registered selection rule'
    if node == 'K02A' and not passed['K01B']:
        return 'K01B', 'no admitted Gemini teacher set'
    if node == 'K02B' and not passed['K01C']:
        return 'K01C', 'no admitted 30B teacher set'
    if node == 'K02C' and deps['K01E'].get('multi_teacher_rule') is not True:
        return 'K01E', 'no registered selection rule'
    if node == 'K02D' and not passed['K01A']:
        return 'K01A', 'no teacher source pack'
    if node == 'K02E' and not passed['K01D']:
        return 'K01D', 'no admitted 7B control teacher set'
    if node == 'L02B':
        for name, why in (('L01', 'the Loop structure did not qualify'), ('L02', 'the CE-only Loop is not trained and read'),
                          ('K01E', 'no best teacher is named')):
            if not passed[name]:
                return name, why
    if node.startswith('K02') and deps['F01'].get('usable18') is not True:
        return 'F01', 'no usable 1.8B start'
    return None


def build(node, write=True):
    """The decision of the route for a node over the receipts as they are, and the receipt it writes when that
    decision is terminal. With write=False nothing is written: the closing of Z01 reads what the route would say
    now about a receipt the route wrote before."""
    nodes = dag()[1]
    deps = {name: receipt(name)[0] for name in nodes[node]['after_terminal']}
    waiting = [name for name, rec in deps.items() if not rec or rec.get('status') not in common.TERMINAL]
    if waiting:
        return pending(node, 'WAITING', 'nonterminal dependencies: ' + ','.join(waiting))
    if node == 'X01':
        # A historical skip caused by a missing dependency must not close a new round: a skip counts while it
        # binds every dependency of its node and each of them still counts as it did.
        for name in common.candidates():
            rec = deps.get(name)
            if rec and rec['status'] == 'SKIPPED_CONDITION':
                bound = rec.get('dependencies') or {}
                if any(parent not in bound for parent in nodes[name]['after_terminal']):
                    return pending(node, 'WAITING', 'stale route: %s was skipped without its dependencies' % name)
            for parent, bound in (rec or {}).get('dependencies', {}).items():
                current, digest = receipt(parent)
                if not current or current.get('status') not in common.TERMINAL or digest != bound.get('receipt_sha256'):
                    return pending(node, 'WAITING', 'stale route: ' + name)
        return select(write)
    if node in ('K02', 'K03'):
        model, flag = ('F01', 'usable18') if node == 'K02' else ('F02', 'usable7')
        if deps['K01']['status'] != 'PASS':
            return skipped(node, 'K01', 'no admitted teacher set', write=write)
        if deps[model].get(flag) is not True:
            return skipped(node, model, 'no usable model', write=write)
        return pending(node, 'READY', 'matched-source distillation and reference control')
    if node == 'L01':
        if deps['F01'].get('usable18') is not True:
            return skipped(node, 'F01', 'no usable 1.8B start', write=write)
        if not structure(deps['D03']):
            return skipped(node, 'D03', 'no D03 structure', write=write)
        rows, pin = admitted('loop')
        if not rows:
            return pending(node, 'WAITING', pin)
        return pending(node, 'READY', {'pairs': len(rows) // 2, 'review_sha256': pin})
    if node == 'L02':
        if deps['L01']['status'] != 'PASS':
            return skipped(node, 'L01', 'structure did not qualify', write=write)
        return pending(node, 'READY', 'matched teacher' if deps['K01']['status'] == 'PASS' else 'CE_ONLY')
    if node in INCREMENT:
        failed = increment(node, deps)
        if failed:
            return skipped(node, *failed, write=write)
        if node == 'K01A':
            rows, pin = admitted('teacher_source')
            return pending(node, 'READY', {'teacher_source_rows': len(rows), 'review_sha256': pin})
        return pending(node, 'READY', READY[node])
    x01, _ = receipt('X01')
    if node == 'Q01':
        if x01 and x01['status'] == 'PASS':
            value = dict(head('Q01'), status='BLOCKED', dependencies=dependencies(['X01']), run=False,
                         missing_condition='an admitted independent two-way research set that was never exposed',
                         holdout_read=False,
                         detail='there is no independent set: the holdout is not read (the acceptance of the node)',
                         scope='R39_DENSE_R1_Q01_INDEPENDENT_EVALUATION_BLOCKED_HOLDOUT_NOT_READ')
            return (value, common.write_receipt(node, value, 'route')) if write else (value, None)
        return skipped(node, 'X01', 'X01 is not PASS: there is no candidate to evaluate independently', write=write)
    if node == 'Q02':
        if deps['Q01']['status'] == 'PASS':
            return pending(node, 'READY', 'native qualification')
        return skipped(node, 'Q01', 'Q01 did not pass: no candidate was frozen for a native export', write=write)
    raise SystemExit('%s is not routed by this module' % node)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('node', choices=ROUTED + INCREMENT)
    args = parser.parse_args()
    value, digest = build(args.node)
    print(json.dumps({'node': args.node, 'status': value['status'], 'failed_on': value.get('failed_on'),
                      'detail': value.get('detail'), 'passed': value.get('passed'), 'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
