"""Z01: the closing receipt of the round over every node, its experiments, its negative results and its
resources. CPU, torch-free.

  python -I -B scripts/r39_specialization/z01_close/z01_node.py --lease-history FILE --lease-status FILE

Every node of the Task DAG in its order: the state it ended in, the hash of its receipt, its attempts
and its experience records; the experiments and their negative results as the receipts hold them;
the route of every node it routes, read again over the receipts as they are (a skip or a selection the route
wrote counts while the route reads it again the same: a node whose route opened since waits on it, and the
closing is BLOCKED while one does); the
model and data identities; the resources under the #27 lease (the history the lease keeps on the V100,
brought over as a file) and whether the lease is released; what the next round would do, read from the
experience records of the nodes. A node that was not reached is listed as such with its resume point;
it is not counted as passed, skipped or failed. The read-back on GitHub of what is published is made
after the push and is reported in the issue: a receipt cannot hold the hash of the commit it is in.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (HERE, NODES, NODES / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import p01_budget  # noqa: E402
import r39_experience  # noqa: E402
import r39_route  # noqa: E402

NODE = 'Z01'
CODE = ['z01_close/z01_node.py']
EMPTY_MS = 5000                      # a batch released under this ran nothing that could write a receipt
# A batch belongs to the node its name begins with; the longer prefixes come first (r39-r1-k02a before r39-r1-k02).
OWNERS = (('r39-r1-p01', 'P01'), ('r39-r1-p02', 'P02'), ('r39-r1-f01', 'F01'), ('r39-r1-f02', 'F02'),
          ('r39-r1-e02', 'E02'), ('r39-r1-l01', 'L01'), ('r39-r1-l02b', 'L02B'), ('r39-r1-l02', 'L02'),
          ('r39-r1-k01c', 'K01C'), ('r39-r1-k01', 'K01'), ('r39-r1-k02a', 'K02A'), ('r39-r1-k02b', 'K02B'),
          ('r39-r1-k02c', 'K02C'), ('r39-r1-k02d', 'K02D'), ('r39-r1-k02e', 'K02E'), ('r39-r1-k02', 'K02'))
NOT_REACHED = {                      # what a node that was not reached needs, by node
    'L01': 'the structure qualification of a looped window of the 1.8B on the GPU: a window chosen on fit rows by '
           'perturbation, a zero-output re-entry, the first-pass equivalence, the logical visit of the KV, gradients, '
           'reload and the extra compute, under the lease after F02 and E02',
    'K01A': 'the source pack over the admitted teacher_source rows (k01_pack.py): the pilot of 64 a direction and the '
            'pool, with the manifest and its hashes, uploaded to the Drive for Gemini; CPU',
    'K01B': 'the shards of the Gemini delivery as the Drive holds them: the hash and the lineage of every shard read, two '
            'readers and the adjudication on the same-source rows, the admitted rows in the format of the 1.8B; CPU',
    'K01C': 'the K128 teacher on the V100 under the lease: the identity, the quantization and the hash of the model read, '
            'then the translations of the pack, 64 a direction first, resumable',
    'K01D': 'the 7B control teacher sets as they were admitted (K01 of the resume, K01L-01), registered in a receipt; CPU',
    'K01E': 'the teachers on their common sources with the selection rule registered first; CPU',
    'K02A': 'the 1.8B on the admitted Gemini translations beside its reference control on the same sources, under the lease',
    'K02B': 'the 1.8B on the admitted 30B translations beside its reference control on the same sources, under the lease',
    'K02C': 'the 1.8B on the translations the registered rule selected, beside its reference control, under the lease',
    'K02D': 'the 1.8B on the verified references of the common sources, beside its controls, under the lease',
    'K02E': 'the 1.8B on the admitted 7B translations beside its reference control on the same sources, under the lease',
    'L02B': 'the Loop on the data of the best teacher under the lease, beside the plain 1.8B on the same data and the '
            'CE-only Loop of L02',
}
NOT_REACHED = {                      # what a node that was not reached needs, by node
    'L01': 'the structure qualification of a looped window of the 1.8B on the GPU: a window chosen on fit rows by '
           'perturbation, a zero-output re-entry, the first-pass equivalence, the logical visit of the KV, gradients, '
           'reload and the extra compute, under the lease after F02 and E02',
}


def owner(batch):
    return next((node for prefix, node in OWNERS if batch.lower().startswith(prefix)), 'other')


def lease_resources(history):
    """The lease history of the V100 as counts and hours, by node of this round."""
    batches, refused, total = [], 0, 0
    for line in Path(history).read_text(encoding='utf-8', errors='replace').splitlines():
        line = line.strip()
        if not line.startswith('{'):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get('event') == 'acquire_refused' and 'r39-r1' in str(event.get('batch', '')):
            refused += 1
        if event.get('event') == 'release' and 'r39-r1' in str(event.get('batch', '')):
            batches.append(event)
    by_node = {}
    for event in batches:
        node = owner(event['batch'])
        entry = by_node.setdefault(node, {'batches': 0, 'wall_ms': 0, 'not_zero': 0})
        entry['batches'] += 1
        entry['wall_ms'] += int(event.get('wall_ms') or 0)
        entry['not_zero'] += int(event.get('rc') or 0) != 0
        total += int(event.get('wall_ms') or 0)
    short = [e for e in batches if int(e.get('wall_ms') or 0) < EMPTY_MS]
    return {'file': Path(history).name, 'sha256': common.sha256_file(history), 'batches': [
        {'batch': e['batch'], 'node': owner(e['batch']), 'acquired_utc': e.get('time'), 'rc': e.get('rc'),
         'wall_ms': e.get('wall_ms'), 'memory_peak_bytes': e.get('memory_peak_bytes')} for e in batches],
        'by_node': by_node, 'hours_under_the_lease': round(total / 3600000, 2), 'acquire_refused': refused,
        'under_five_seconds': {
            'count': len(short), 'batches': [e['batch'] for e in short],
            'note': 'a unit that did not start is released at once with rc 0: the lease history does not tell it from a short '
                    'run; the receipts of the nodes say which batches ran'}}


def facts(node, value):
    """Few facts of a node receipt, by node."""
    if node in ('F01', 'F02'):
        return {'candidates': [{'name': c['name'], 'status': c['status']} for c in value['candidates']],
                'usable_start': value['usable_start'].get('candidate')}
    if node == 'E02':
        return {'candidates': [{'arm': c['arm'], 'name': c['name'], 'status': c['status']} for c in value['candidates']],
                'functional_qualified': value['functional_qualified'], 'gain_attributed_to_the_memory': value['gain_attributed_to_the_memory']}
    if node == 'E01':
        return {'verified': value['verified']}
    if node == 'P01':
        return {'qualified_models': value['qualified_models']}
    if node == 'K01':
        # the receipt of the first round names the condition that was missing; the one of the resume names what opened
        return {k: value[k] for k in ('missing_condition', 'distillation_line') if k in value}
    if node == 'X01':
        return {'passed': value['passed'], 'new_qualification_closed': value['new_qualification_closed']}
    for key in ('failed_on', 'missing_condition', 'new_candidate', 'model18_ready', 'model7_ready', 'usable18', 'usable7',
                'qualified_data', 'paired_fit', 'teacher_available'):
        if key in value:
            return {key: value[key]}
    return {}


ROUTE_WRITTEN = ('X01', 'Q01', 'Q02')      # the nodes whose counting receipt is always one the route wrote
REOPENED = ('WAITING', 'READY')             # what the route reads for a node it would run and did not


def route(node):
    """What the route reads for a node it routes, over the receipts as they are now; nothing is written."""
    if node not in r39_route.ROUTED + r39_route.INCREMENT:
        return None
    value, _ = r39_route.build(node, write=False)
    return {'status': value['status'], 'detail': value.get('detail'), 'failed_on': value.get('failed_on')}


def reopened(node, value, read):
    """Why a receipt the route wrote no longer counts, or None while it does: the route, read again, is not
    terminal (its route opened since: a teacher set was admitted, a model became usable) or would write another
    decision than the one recorded. A receipt a node script wrote counts whatever the route reads: the route only
    opens a node."""
    if value is None or read is None:
        return None
    if node not in ROUTE_WRITTEN and value['status'] != 'SKIPPED_CONDITION':
        return None
    if read['status'] not in common.TERMINAL:
        return 'the route reads %s now: %s' % (read['status'], read['detail'])
    if (read['status'], read['failed_on']) != (value['status'], value.get('failed_on')):
        return 'the route would write %s on %s now' % (read['status'], read['failed_on'])
    return None


def build(history=None, status=None):
    nodes, missing, next_round = {}, [], {}
    for node in common.order():
        folder = common.RESULTS / node
        value, path, digest = (None, None, None) if node == NODE else common.current_receipt(node)   # this receipt closes the round
        entry = {'status': 'NOT_RUN', 'receipt_sha256': None, 'experience': [], 'attempts': []}
        if value is not None:
            entry.update(status=value['status'], receipt_sha256=digest, receipt_file=path.name,
                         recorded_at=value.get('recorded_at'), code_commit=(value.get('code_commit') or '')[:8],
                         facts=facts(node, value))
            experience = folder / 'experience'
            entry['experience'] = sorted(p.name for p in experience.glob('*.yaml')) if experience.is_dir() else []
            if value['status'] in common.TERMINAL and not entry['experience']:
                missing.append(node)
            if node in r39_experience.RECORDS:
                next_round[node] = r39_experience.RECORDS[node](value, [p.name for p in sorted(folder.glob('attempt-*.json'))])['next_action']
        else:
            entry['status'] = 'CLOSING' if node == NODE else 'NOT_RUN'      # this receipt closes the round over the others
            if node == NODE:
                entry['meaning'] = 'the closing receipt itself, written after this table was read; its hash is in the issue and the commit'
            else:
                entry['resume_point'] = NOT_REACHED.get(node, 'not reached in this round')
        read = route(node)
        if read is not None:
            entry['route'] = read
            why = reopened(node, value, read)
            if why:                      # the receipt of the route no longer counts: the node waits on its route
                entry['receipt_status'], entry['status'], entry['meaning'] = entry['status'], read['status'], why
        entry['attempts'] = sorted(p.name for p in folder.glob('attempt-*.json')) if folder.is_dir() else []
        nodes[node] = entry
    p01 = common.read_json(common.RESULTS / 'P01' / 'receipt.json')
    identity = common.read_json(common.RESULTS / 'P01' / 'identity.json')
    d03 = common.read_json(common.RESULTS / 'D03' / 'receipt.json')
    passed = [n for n, e in nodes.items() if e['status'] == 'PASS']
    negative = [n for n, e in nodes.items() if e['status'] == 'COMPLETE_NEGATIVE']
    blocked = [n for n, e in nodes.items() if e['status'] == 'BLOCKED']
    skipped = [n for n, e in nodes.items() if e['status'] == 'SKIPPED_CONDITION']
    failed = [n for n, e in nodes.items() if e['status'] == 'FAILED_TECHNICAL']
    not_run = [n for n, e in nodes.items() if e['status'] == 'NOT_RUN']
    waiting = [n for n, e in nodes.items() if e['status'] in REOPENED]
    unresolved = [n for n, e in nodes.items() if n != NODE and e['status'] not in common.TERMINAL]
    lease = lease_resources(history) if history else None
    held = common.read_json(status) if status else None
    released = bool(held) and held.get('lease') is None
    return {
        'node': NODE, 'title': common.node(NODE)['title'],
        'status': 'FAILED_TECHNICAL' if missing else 'BLOCKED' if unresolved else 'PASS',
        'unresolved': unresolved, 'all_terminal': not unresolved,
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(CODE), 'host': common.host_facts(),
        'nodes': nodes,
        'counts': {'nodes': len(nodes), 'pass': passed, 'complete_negative': negative, 'blocked': blocked,
                   'skipped_by_route': skipped, 'failed_technical': failed, 'not_run': not_run,
                   'waiting_on_route': waiting,
                   'blocked_not_counted_as_passed': True},
        'experiments': {n: nodes[n]['facts'] for n in ('F01', 'F02', 'E02') if nodes[n]['receipt_sha256']},
        'negative_results': {n: nodes[n]['facts'] for n in negative + blocked + failed if nodes[n]['receipt_sha256']},
        'models': {'p01_receipt_sha256': nodes['P01']['receipt_sha256'],
                   'identity_sha256': common.sha256_file(common.RESULTS / 'P01' / 'identity.json'),
                   'qualified': p01['qualified_models'],
                   'weights': {name: {k: v for k, v in report.get('identity', {}).items()
                                      if k in ('weights_status', 'weights_bytes', 'weights_sha256', 'files')}
                               for name, report in p01['models'].items()},
                   'identity_status': identity.get('status') if isinstance(identity, dict) else None},
        'data': {'d03_receipt_sha256': nodes['D03']['receipt_sha256'], 'snapshot': d03['snapshot'],
                 'summary': {pool: rows['rows'] for pool, rows in d03['summary'].items()}},
        'resources': {'lease': lease, 'lease_27_released': released, 'lease_status_at_close': held,
                      'on_the_v100': {'hy-mt3-7b_hf_nf4_bytes': 15009178048, 'venv': '/home/cc/venvs/mt-r39-dense-r1',
                                      'cache': '/home/cc/.cache/mt-pruning (r39-r1-*), raw text, token ids and outputs stay there'}},
        'attempts_without_experience': missing,
        'reopened_routes': {n: nodes[n]['meaning'] for n in waiting},
        'next_round': next_round,
        'not_reached': not_run,
        'publication': {'branch': 'task/mt-pruning-platform-i152-zcode', 'target': 'research/r39-dense-specialization',
                        'read_back': 'made after the push and reported in the issue (the closing comment)'},
        'not_proven': ['anything as an independent qualification: no node read an independent set and Q01 did not run',
                       'anything of the nodes whose route opened since the receipt the route wrote and that did not run: %s'
                       % (', '.join(waiting) or 'none'),
                       'anything of the nodes that were not reached: %s' % ', '.join(not_run)],
        'scope': 'R39_DENSE_R1_Z01_CLOSING_NOT_A_QUALIFICATION',
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lease-history', help='the history of the #27 lease on the V100 (v100_lease.sh history)')
    parser.add_argument('--lease-status', help='the status of the #27 lease at the close (v100_lease.sh status)')
    parser.add_argument('--out', default='receipt.json')
    args = parser.parse_args()
    value = build(args.lease_history, args.lease_status)
    digest = common.write_new(common.RESULTS / NODE / args.out, value)
    print(json.dumps({'node': NODE, 'status': value['status'], 'counts': value['counts'],
                      'hours_under_the_lease': (value['resources']['lease'] or {}).get('hours_under_the_lease'),
                      'lease_27_released': value['resources']['lease_27_released'], 'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
