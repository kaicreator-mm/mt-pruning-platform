"""R38-R8 Z01: the closing of the round. CPU, standard library only; it runs on the host.

Every node and every attempt of the round with its disposition. Negative results, conditional
skips, technical failures and missing evidence are listed apart: a node that is blocked or lacks
evidence is never written as negative or as passed. The lease, the storage of the round and the
retained model are read from the host. The round may close without a candidate.

  python -I -B scripts/r38_r8/z01/final.py [--results DIR] [--output DIR] [--code-commit SHA] [--root DIR]

`--root` is the cache directory of the host (/home/cc/.cache/mt-pruning); without it the host
is not read and the record says so.
"""
import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parents[0]) not in sys.path:
    sys.path.insert(0, str(HERE.parents[0]))

import r8_common  # noqa: E402

NODE = 'Z01'
EXPERIMENT = 'r38-r8-z01-final-20261219'
STATUS = 'R38_R8_CLOSED_NO_CANDIDATE'
RULE = ('after every path is terminal, collect every node and every attempt, including negative results, '
        'conditional skips and technical failures; check the #27 lease, the storage list and the retained model. '
        'Every node has a traceable disposition; closing without a candidate is allowed. Technical blocks and '
        'missing evidence are listed apart and are never written as negative or as passed (task-dag Z01)')
ARTIFACTS = {
    'R00': ('baseline.json',), 'A01': ('capture.json',), 'A02': ('splits.json',), 'A03': ('evaluation.json',),
    'P01': ('runtime.json',), 'B01': ('layer-map.json',), 'B02': ('selection.json', 'interventions.json'),
    'D01': ('fit.json', 'proxy.json'), 'D02': ('fit.json', 'proxy.json'), 'D03': ('fit.json', 'proxy.json'),
    'D04': ('candidate.json',), 'N01': ('fit.json', 'coverage.json'), 'N02': ('candidate.json',),
    'L01': ('candidate.json', 'screen.json'), 'L02': ('candidate.json',), 'P02': ('compatibility.json',),
    'X01': ('selection.json',), 'Q01': ('independent.json',), 'Q02': ('native.json',)}
# a node that stops before a later artifact of its list writes no such record
OPTIONAL = {'L01': ('screen.json',)}
KINDS = {
    'R00_BASELINE_LOCKED': 'COMPLETE',
    'R38_R8_A01_CAPTURE_AUDIT_PASS': 'PASS',
    'R38_R8_A02_SPLIT_AND_DIRECTION_WEIGHTS_FIXED': 'COMPLETE',
    'R38_R8_A03_EVALUATION_PROTOCOL_FROZEN': 'PASS',
    'P01_INTERFACE_VERIFIED': 'PASS', 'P01_CHECKS_FAILED': 'FAILED_TECHNICAL',
    'B01_LAYER_MAP_COMPLETE': 'COMPLETE', 'B02_NO_DOWNSTREAM_GAIN': 'COMPLETE_NEGATIVE',
    'R38_R8_D01_SHARED_LOW_RANK_MAP_READ': 'COMPLETE_NEGATIVE',
    'R38_R8_D02_ROUTING_CONDITIONED_MAP_READ': 'COMPLETE_NEGATIVE',
    'R38_R8_D03_EXPERT_COEFFICIENT_MAP_READ': 'COMPLETE_NEGATIVE',
    'D04_NOT_ADMITTED_NO_PASSING_D_SCHEME': 'COMPLETE_NEGATIVE',
    'N01_NO_RETRIEVAL_GAIN': 'COMPLETE_NEGATIVE', 'N02_NOT_RELEASED_NO_RETRIEVAL_GAIN': 'SKIPPED_CONDITION',
    # L01 trained and measured its modules; its development gate (the OFF paired generation) did not run
    'L01_MODULES_CARRY_ON': 'MISSING_EVIDENCE', 'L01_NO_MODULE_IMPROVES_CAL': 'COMPLETE_NEGATIVE',
    # L01 screened its modules on SCREEN-64
    'L01_NO_MODULE_CHANGES_GENERATION': 'COMPLETE_NEGATIVE',
    'L01_NO_MODULE_PASSES_SCREEN_MECHANICAL': 'COMPLETE_NEGATIVE',
    'L01_SCREEN_OFF_PAIRING_FAILED': 'FAILED_TECHNICAL',
    'L01_MODULES_TO_SEMANTIC_REVIEW': 'MISSING_EVIDENCE',
    'L02_SKIPPED_NO_LAYER_SIGNAL': 'SKIPPED_CONDITION',
    'P02_INTERFACE_MEASURED_NO_CANDIDATE_QUALIFIED': 'COMPLETE', 'P02_BLOCKED_BY_P01': 'BLOCKED',
    'X01_SKIPPED_NO_QUALIFIED_CANDIDATE': 'SKIPPED_CONDITION',
    'Q01_BLOCKED': 'BLOCKED', 'Q02_SKIPPED_NO_CANDIDATE': 'SKIPPED_CONDITION'}
GROUPS = ('PASS', 'COMPLETE', 'COMPLETE_NEGATIVE', 'SKIPPED_CONDITION', 'BLOCKED', 'FAILED_TECHNICAL',
          'MISSING_EVIDENCE')
RETAINED = 'K64 with the R5 attention adapter B01@128 stays the frozen best model; R8 does not re-decide that'
LEASE = '/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh'


def kind(status, artifact, concluding):
    """The disposition of an artifact from its status. A registration, a fit, or a step before the
    concluding artifact of its node carries no status and counts as complete; the concluding
    artifact must name a registered status."""
    if status is None and (not concluding or artifact.startswith('fit')):
        return 'COMPLETE'
    if status not in KINDS:
        raise ValueError('%s ended as %r: no disposition is registered for it' % (artifact, status))
    return KINDS[status]


def read_nodes(results):
    """Every node with its artifacts: hash, status and disposition. The last artifact present is
    the concluding one."""
    nodes = {}
    for node, names in ARTIFACTS.items():
        present = []
        for name in names:
            path = results / node / name
            if not path.is_file() and name in OPTIONAL.get(node, ()):
                continue
            if not path.is_file():
                raise RuntimeError('%s is not terminal: %s is missing' % (node, name))
            present.append(name)
        items = []
        for name in present:
            path = results / node / name
            record = json.loads(path.read_bytes())
            items.append({'artifact': name, 'sha256': r8_common.sha256_file(path), 'status': record.get('status'),
                          'kind': kind(record.get('status'), name, name == present[-1]),
                          'code_commit': record.get('code_commit')})
        last = json.loads((results / node / present[-1]).read_bytes())
        nodes[node] = {'artifacts': items, 'kind': items[-1]['kind'],
                       'next_action': last.get('next_action'),
                       'not_proven': last.get('remaining_uncertainty', last.get('not_proven'))}
    return nodes


def read_experiences(results):
    """Every experience record of the round: its id and its scope."""
    out = []
    for path in sorted(results.glob('*/experience/*.yaml')):
        fields = {}
        for line in path.read_text(encoding='utf-8').splitlines():
            if ':' in line and not line.startswith(' '):
                key, value = line.split(':', 1)
                fields[key.strip()] = value.strip().strip('"')
        out.append({'node': path.parents[1].name, 'experiment_id': fields.get('experiment_id', path.stem),
                    'scope': fields.get('scope'), 'path': str(path.relative_to(results)),
                    'sha256': r8_common.sha256_file(path)})
    return out


def read_attempts(root):
    """Every batch identity of the round on the host with its chain status."""
    out = []
    for path in sorted(Path(root).glob('r38-r8-*.chain_receipt.json')):
        receipt = json.loads(path.read_bytes())
        out.append({'batch': receipt.get('batch'), 'status': receipt.get('status'),
                    'source_commit': receipt.get('source_commit'), 'return_code': receipt.get('return_code'),
                    'worker_receipt_sha256': receipt.get('worker_receipt_sha256'),
                    'released': (receipt.get('release') or {}).get('event') == 'release',
                    'seconds': round((receipt.get('release') or {}).get('wall_ms', 0) / 1000.0)})
    return out


def read_storage(root):
    """The bytes every directory of the round holds on the host."""
    out = {}
    for path in sorted(Path(root).glob('r38-r8-*')):
        if path.is_dir():
            done = subprocess.run(['du', '-sb', str(path)], capture_output=True, text=True, timeout=600)
            out[path.name] = int(done.stdout.split()[0]) if done.returncode == 0 else None
    return out


def read_lease():
    done = subprocess.run([LEASE, 'status'], capture_output=True, text=True, timeout=120)
    state = json.loads(done.stdout)
    return {'time': state.get('time'), 'lease': state.get('lease'), 'locks_all_free': state.get('locks_all_free'),
            'gpu_used_mib': state.get('gpu_used_mib'), 'mt_active_units': state.get('mt_active_units')}


def read_retained(baseline):
    """The retained model against the hashes R00 locked."""
    expected = {name: item['expected'] for name, item in baseline['inputs'].items()
                if name in ('S0_K64', 'S1_K64_with_B01_at_128')}
    paths = {name: item['observed']['path'] for name, item in baseline['inputs'].items()
             if name in ('S0_K64', 'S1_K64_with_B01_at_128')}
    out = {}
    for name, want in expected.items():
        actual = r8_common.sha256_file(paths[name])
        key = 'model_sha256' if 'model_sha256' in want else 'checkpoint_sha256'
        out[name] = {'path': paths[name], 'locked': want[key], 'now': actual, 'unchanged': actual == want[key]}
    return out


def close(nodes, attempts, experiences, lease, storage, retained):
    """The final record from what was read; nothing is judged here beyond the registered kinds."""
    by_kind = {group: sorted(node for node, item in nodes.items() if item['kind'] == group) for group in GROUPS}
    attempts_by_status = {}
    for attempt in attempts:
        attempts_by_status.setdefault(attempt['status'], []).append(attempt['batch'])
    scopes = [item for item in experiences if item['scope']]
    # an attempt that did not end as a terminal chain: failed without replay, or cut before its
    # chain receipt was written (a power loss leaves CONTROLLER_RESERVED)
    unfinished = sorted(batch for status, names in attempts_by_status.items()
                        if status != 'CHAIN_TERMINAL' for batch in names)
    # the lease is shared with another project: what this round must show is that no batch of
    # its own holds it; another round's batch may hold it when the round closes
    holder = ((lease or {}).get('lease') or {}).get('batch')
    ours = {attempt['batch'] for attempt in attempts}
    return {
        'schema': 'R38-R8-Z01-FINAL-v1', 'node': NODE, 'status': STATUS, 'rule': RULE,
        'nodes': nodes, 'by_disposition': by_kind,
        'best_candidate': None,
        'candidate_statement': 'no candidate of the round passed the development gate, so none reaches X01, Q01 or Q02',
        'negative_results': by_kind['COMPLETE_NEGATIVE'],
        'conditional_skips': by_kind['SKIPPED_CONDITION'],
        # the failed batch identities once, and the records that hold what each failure showed
        'technical_failures': unfinished,
        'failure_records': [item['experiment_id'] for item in scopes if 'TECHNICAL_FAILURE' in item['scope']],
        'technical_blocks': by_kind['BLOCKED'] + [item['experiment_id'] for item in scopes
                                                  if item['scope'].startswith('R38_R8_BLOCKED')],
        'missing_evidence': by_kind['MISSING_EVIDENCE'],
        'attempts': attempts, 'attempts_by_status': attempts_by_status,
        'experiences': experiences,
        'resume_points': {node: item['next_action'] for node, item in nodes.items() if item['next_action']},
        'not_proven': {node: item['not_proven'] for node, item in nodes.items() if item['not_proven']},
        'lease': lease, 'storage_bytes': storage, 'retained_model': {'statement': RETAINED, 'files': retained},
        'retained_unchanged': all(item['unchanged'] for item in retained.values()) if retained else None,
        'lease_released': (holder is None or holder not in ours) if lease else None,
        'lease_holder_now': holder if lease else None,
        'lease_free_now': (holder is None and lease.get('locks_all_free') == 1) if lease else None,
        'promotion_eligible': False}


def lease_text(result):
    """Where the shared lease stands: not read, free, or held by a batch of this round or of another."""
    if result['lease_released'] is None:
        return 'the lease was not read from the host'
    if result['lease_free_now']:
        return 'the shared lease is free now'
    return 'the shared lease is held now by %s, %s batch of this round' % (
        result['lease_holder_now'], 'a' if not result['lease_released'] else 'not a')


def experience_record(result, code_commit):
    groups = result['by_disposition']
    line = lambda names: ', '.join(names) if names else 'none'  # noqa: E731
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': 'every path of the round is terminal and every node has a traceable disposition',
        'historical_basis': RULE,
        'code_commit': code_commit,
        'model_identity': ('the retained model %s unchanged' % ('is' if result['retained_unchanged'] else 'IS NOT')
                           if result['retained_unchanged'] is not None else 'not read from the host'),
        'data_identity': 'no row read; the artifacts of the round under docs/research/r38-r8/results',
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': 'none written; the retained checkpoint stays as it was',
        'actual_generation': 'none in Z01; the attempts of the round are %d batch identities'
                             % len(result['attempts']),
        'positive_findings': [
            'negative results: %s' % line(groups['COMPLETE_NEGATIVE']),
            'conditional skips: %s' % line(groups['SKIPPED_CONDITION']),
            'completed work: %s' % line(groups['COMPLETE']),
            'failure records, one for every failed batch identity: %s' % line(result['failure_records'])]
            + (['passed: %s' % line(groups['PASS'])] if groups['PASS'] else []),
        'negative_findings': [
            'no candidate: %s' % result['candidate_statement'],
            'technical failures (batch identities): %s' % line(result['technical_failures']),
            'technical blocks: %s' % line(result['technical_blocks']),
            'missing evidence: %s' % line(result['missing_evidence'])]
            + ([] if result['lease_released'] in (None, True)
               else ['the lease is held by a batch of this round: %s' % result['lease_holder_now']]),
        'root_cause': 'the mechanisms of the round that reached a measurement did not generalize, or were not '
                      'admitted to a gate; the independent set was never sealed',
        'remaining_uncertainty': '; '.join('%s: %s' % (node, text) for node, text in result['not_proven'].items())
                                or 'no node record names a remaining uncertainty',
        'resource_usage': '%d batch identities, %.1f lease minutes in total; the directories of the round hold %.2f '
                          'GiB on the host; %s' % (len(result['attempts']),
                                                   sum(item['seconds'] for item in result['attempts']) / 60.0,
                                                   sum(item or 0 for item in result['storage_bytes'].values()) / (1 << 30),
                                                   lease_text(result)),
        'reuse_value': 'the dispositions, the hashes of every artifact and the resume points of the round',
        'next_action': 'the resume points name the first missing step of each open path; none is started here',
        'scope': 'R38_R8_CLOSING_RECORD_NO_CANDIDATE'}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--results', default=str(r8_common.RESULTS))
    parser.add_argument('--output', default=None)
    parser.add_argument('--code-commit', required=True)
    parser.add_argument('--root', default=None, help='the cache directory of the host')
    args = parser.parse_args()
    results = Path(args.results)
    nodes = read_nodes(results)
    experiences = read_experiences(results)
    root = Path(args.root) if args.root else None
    attempts = read_attempts(root) if root else []
    lease = read_lease() if root else None
    storage = read_storage(root) if root else {}
    retained = read_retained(json.loads((results / 'R00' / 'baseline.json').read_bytes())) if root else {}
    result = close(nodes, attempts, experiences, lease, storage, retained)
    result.update(written_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                  code_commit=args.code_commit, host_read=bool(root))
    out = Path(args.output or results / NODE)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'final.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(result, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    r8_common.write_experience(out / 'experience' / (EXPERIMENT + '.yaml'), experience_record(result, args.code_commit))
    print(json.dumps({'status': result['status'], 'by_disposition': {k: len(v) for k, v in result['by_disposition'].items()},
                      'lease_released': result['lease_released'], 'retained_unchanged': result['retained_unchanged']},
                     indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
