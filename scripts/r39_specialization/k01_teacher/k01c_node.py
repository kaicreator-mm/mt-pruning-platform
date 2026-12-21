"""K01C: the receipt of the node: the identity of the K128 teacher (the original Hy-MT3-30B-A3B, K128 at Q4_K_M),
the generation of its translations for the pack, the reading of the candidates and the seven readings the pilot was
run for. CPU, torch-free.

  python -I -B scripts/r39_specialization/k01_teacher/k01c_node.py --set SET.json --run DIR [--identity FILE]
                                    [--batch NAME=MINUTES ..] [--note TEXT ..] --out TAG

SET is what k01_review.py bind wrote over the candidates of the plan in the generation directory --run (the V100
holds it: plan.json, one candidate file a row, batches/, failed/). --identity is the file k01c_identity.py wrote;
the newest beside --run is read by default. Writes results/K01C/receipt-<tag>.json once. The node passes when the
set is bound (no dispute, nothing undecided) and holds an accepted candidate: those are admitted for the selection
of K01E, no further. This node generates new teacher translations: it is not the pruning research of the 30B, and
it reads none of the frozen teacher data of #95. Raw text stays on the V100: the receipt holds counts and hashes.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', HERE):            # HERE: under python -I the directory of the script is not on the path
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import review  # noqa: E402
import k01c_generate  # noqa: E402
import k01e_node  # noqa: E402
import p01_budget  # noqa: E402

NODE = 'K01C'
CODE = ['k01_teacher/k01c_node.py', 'k01_teacher/k01c_generate.py', 'k01_teacher/k01c_identity.py', 'k01_teacher/k01_review.py']
CHECKS = ('meaning', 'completeness', 'naturalness', 'numbers_units', 'polarity_roles', 'entities')


def mean(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return round(sum(values) / len(values), 4) if values else None


def votes_of(bound):
    votes = {}
    for path in bound['verdict_files']:
        for key, value in review.verdicts(path).items():
            votes.setdefault(key, []).append(value)
    if bound.get('adjudication_file'):
        for key, value in review.verdicts(bound['adjudication_file']).items():
            votes.setdefault(key, []).append(value)
    return votes


def rates(entries):
    out = {}
    for direction in common.DIRECTIONS:
        part = [entry for entry in entries if entry['direction'] == direction]
        good = [entry for entry in part if entry['decision'] == 'ACCEPT']
        out[direction] = {'candidates': len(part), 'accepted': len(good), 'rejected': sum(e['decision'] == 'REJECT' for e in part),
                          'undecided': sum(e['decision'] is None for e in part),
                          'acceptance_rate': round(len(good) / len(part), 4) if part else None,
                          'mean_chrfpp_against_reference': mean(e.get('chrfpp_against_reference') for e in part),
                          'mean_chrfpp_accepted': mean(e.get('chrfpp_against_reference') for e in good)}
    return out


def readings(bound, plan, batches, failed_rows):
    """The seven readings of the pilot, each over the pilot rows and over every row of the pack."""
    rows, votes = bound['rows'], votes_of(bound)
    pilot = set(plan.get('pilot', []))
    done = {item['id']: item for batch in batches for item in batch['rows_done']}
    out = {}
    for name, chosen in (('pilot', [r for r in rows if r['id'] in pilot]), ('pack', rows)):
        by_id = {r['id']: r for r in chosen}
        severe, natural, standing, capped = {}, {}, {}, {}
        for direction in common.DIRECTIONS:
            part = [r for r in chosen if r['direction'] == direction]
            rejected = [r for r in part if r['decision'] == 'REJECT']
            failed = Counter(check for r in rejected for check in CHECKS
                             if any(v['checks'].get(check) is not True for v in votes.get(r['key'], [])))
            severe[direction] = {
                'rejected': len(rejected),
                'mechanical': sum(any(not x.startswith('semantic') for x in r['reasons']) for r in rejected),
                'by_failed_check_among_the_rejected': dict(sorted(failed.items())),
                'meaning_failed': failed.get('meaning', 0), 'entities_failed': failed.get('entities', 0),
                'numbers_units_failed': failed.get('numbers_units', 0), 'polarity_roles_failed': failed.get('polarity_roles', 0),
                'rejection_reasons': dict(sorted(Counter(reason for r in rejected for reason in r['reasons']).items()))}
            natural[direction] = {'naturalness_failed_among_the_rejected': failed.get('naturalness', 0)}
            standing[direction] = dict(Counter(k01e_node.standing_of(votes.get(r['key'], []), r['decision']) for r in part))
            capped[direction] = {'candidates_cut_at_the_budget': sum(done.get(r['id'], {}).get('finish') != 'eos' for r in part if r['id'] in done),
                                 'accepted_among_them': sum(r['decision'] == 'ACCEPT' for r in part if done.get(r['id'], {}).get('finish') != 'eos')}
        out[name] = {
            'rows': len(chosen), 'by_direction': rates(chosen), 'severe_errors': severe, 'naturalness': natural,
            'standing_against_the_reference': standing, 'unfinished': capped,
            'seconds_a_row': {d: mean(item['wall_seconds'] for item in (done[r['id']] for r in chosen if r['id'] in done and r['direction'] == d))
                              for d in common.DIRECTIONS},
        }
    difference = {}
    for name in ('pilot', 'pack'):
        first, second = (out[name]['by_direction'][d]['acceptance_rate'] for d in common.DIRECTIONS)
        if out[name]['rows'] and first is not None and second is not None:
            difference[name] = round(first - second, 4)
    out['direction_difference'] = {
        'acceptance_zh-my_less_my-zh': difference,
        'meaning': 'zh-my is the Chinese-to-Burmese direction, where the Burmese output runs long and the names are '
                   'rendered anew; my-zh is Burmese-to-Chinese'}
    out['time'] = {'seconds': sum(b['seconds'] for b in batches), 'rows': sum(len(b['rows_done']) for b in batches),
                   'seconds_a_row': round(sum(b['seconds'] for b in batches) / max(1, sum(len(b['rows_done']) for b in batches)), 2),
                   'startup_seconds': [b['startup_seconds'] for b in batches]}
    out['vram'] = {'gpu_memory_peak_mib': max((b.get('gpu_memory_peak_mib') or 0) for b in batches) if batches else None,
                   'gpu_memory_readings': sum(b.get('gpu_memory_readings', 0) for b in batches)}
    out['resumability'] = {'batches': len(batches), 'rows_failed': len(failed_rows),
                           'meaning': 'a batch writes its own receipt and the evidence of every request; a row with its file is not '
                                      'generated again and a row that failed is not tried again unless asked'}
    return out


def against_the_7b(bound):
    """The control teacher on the rows the K128 translated: its acceptance where both have a candidate. The size of a
    teacher is no evidence; this is a reading of two sets of candidates on the same sources."""
    receipt, path, digest = common.current_receipt('K01D')
    if not receipt or receipt['status'] != 'PASS':
        return {'read': False, 'reason': 'K01D has no receipt that passed'}
    ids = {r['id'] for r in bound['rows']}
    seven, missing = {}, []
    for item in receipt['sets']:
        file = item.get('file')
        if not file or not Path(file).is_file():
            missing.append(item.get('name', str(file)))
            continue
        for row in common.read_json(file)['rows']:
            if row['id'] in ids:
                seven[row['id']] = row
    if not seven:
        return {'read': False, 'reason': 'the sets of the 7B are not on this host: %s' % ', '.join(missing)}
    both = [r for r in bound['rows'] if r['id'] in seven]
    entries = [{'id': r['id'], 'direction': r['direction'], 'decision': seven[r['id']]['decision']} for r in both]
    return {'read': True, 'k01d_receipt': {'file': path.name, 'sha256': digest}, 'rows_both_translated': len(both),
            'k128': rates(both), 'hy-mt3-7b': rates(entries),
            'both_accepted': sum(seven[r['id']]['decision'] == 'ACCEPT' and r['decision'] == 'ACCEPT' for r in both)}


def build(set_file, run, identity=None, batches=(), notes=(), out_tag='receipt'):
    bound = common.read_json(set_file)
    if bound.get('node') != 'K01' or bound.get('part') != 'teacher_set':
        raise RuntimeError('not a bound teacher set')
    run = Path(run)
    plan = common.read_json(run / 'plan.json')
    if plan.get('node') != NODE or plan['pack']['manifest_sha256'] != common.read_json(common.RESULTS / 'K01A' / 'receipt.json')['manifest_sha256']:
        raise RuntimeError('the generation is not the plan of K01C over the pack of K01A')
    if bound['plan_sha256'] != common.sha256_file(run / 'plan.json'):
        raise RuntimeError('the set was bound over another plan')
    identity = Path(identity) if identity else sorted(run.parent.glob('identity-*.json'))[-1]
    facts = common.read_json(identity)
    if not facts.get('verified'):
        raise RuntimeError('the identity of the teacher is not verified')
    receipts = sorted((run / 'batches').glob('batch-*.json'))            # the receipt of a batch; props-*.json holds the route check
    batches_read = [common.read_json(p) for p in receipts]
    failed_rows = [item for batch in batches_read for item in batch['rows_failed']]
    if sum(len(b['rows_done']) for b in batches_read) < bound['units']:
        raise RuntimeError('the batch receipts name fewer rows than the set holds')
    bound_ok = bound['status'] == 'BOUND' and not bound['disputes_left'] and not bound['undecided']
    accepted = bound['accepted']
    status = 'PASS' if bound_ok and accepted else ('BLOCKED' if not bound_ok else 'COMPLETE_NEGATIVE')
    node = common.node(NODE)
    value = {
        'node': NODE, 'title': node['title'], 'work': node['work'], 'acceptance': node['acceptance'], 'status': status,
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(CODE), 'host': common.host_facts(), 'run': True,
        'teacher': {'model': 'the original Hy-MT3-30B-A3B, K128, Q4_K_M (the weights R38 verified; not pruned here)',
                    'identity': {'file': identity.name, 'sha256': common.sha256_file(identity),
                                 'model': {k: facts['model'][k] for k in ('path', 'bytes', 'sha256', 'matches')},
                                 'binary': {k: facts['binary'][k] for k in ('path', 'sha256', 'matches')},
                                 'protocol': {k: facts['protocol'][k] for k in ('path', 'sha256', 'matches')},
                                 'architecture': (facts.get('gguf') or {}).get('metadata', {}).get('general.architecture'),
                                 'quantization_version': (facts.get('gguf') or {}).get('metadata', {}).get('general.quantization_version'),
                                 'tensor_types': (facts.get('gguf') or {}).get('tensor_types'), 'gpu': facts.get('gpu')},
                    'server_command': plan['teacher']['server_command'], 'prompt': plan['prompt'], 'greedy': plan['greedy'],
                    'cap_rule': plan['cap_rule'], 'cap': plan['cap'],
                    'sees': 'the source of a row and nothing else: no reference, no translation of another teacher, no '
                            'student output, no dev192 and no holdout row'},
        'plan': {'file': str(run / 'plan.json'), 'sha256': bound['plan_sha256'], 'pack_manifest_sha256': plan['pack']['manifest_sha256'],
                 'rows': bound['units'], 'pilot': len(plan['pilot']), 'review_sha256': plan['review_sha256']},
        'teacher_set': {'file': str(set_file), 'sha256': common.sha256_file(set_file), 'status': bound['status'],
                        'verdict_files': bound['verdict_files'], 'adjudication_file': bound['adjudication_file']},
        'training_admitted': bool(bound_ok and accepted), 'accepted': accepted, 'rejected': bound['rejected'], 'undecided': bound['undecided'],
        'disputes_left': bound['disputes_left'], 'by_direction': bound['by_direction'],
        'readings': readings(bound, plan, batches_read, failed_rows), 'against_the_7b': against_the_7b(bound),
        'generation': [{'file': str(p), 'sha256': common.sha256_file(p), 'lease': b['lease'], 'started_at': b['started_at'], 'finished_at': b['finished_at'],
                        'rows': len(b['rows_done']), 'failed': len(b['rows_failed']), 'seconds': b['seconds'], 'gpu_memory_peak_mib': b.get('gpu_memory_peak_mib'),
                        'route_check': b.get('route_check'), 'server_log_sha256': b.get('server_log_sha256')}
                       for p, b in zip(receipts, batches_read)],
        'new_candidate': False,
        'resources': {'lease_batches': [{'batch': name, 'max_minutes': minutes} for name, minutes in batches]},
        'failures_and_resume_points': list(notes),
        'not_proven': [
            'that the 30B translates better than the 7B or than the reference: the acceptance rates and the standing here are '
            'two readers over these sources, and the selection of K01E reads them with the others',
            'that the candidates the readers accepted are correct: the reading is strict and is not a qualification',
            'that the generation would be the same on another host, another build of the server or another quantization',
            'anything about pruning the 30B: its weights were only read here',
        ],
        'scope': 'R39_DENSE_R1_K01C_NEW_TEACHER_TRANSLATIONS_NOT_PRUNING_NOT_A_TRAINING_ADMISSION',
    }
    return value, common.write_receipt(NODE, value, out_tag)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('--set', type=Path, required=True)
    cli.add_argument('--run', type=Path, required=True)
    cli.add_argument('--identity', type=Path)
    cli.add_argument('--batch', action='append', default=[], metavar='NAME=MINUTES')
    cli.add_argument('--note', action='append', default=[])
    cli.add_argument('--out', default='receipt')
    args = cli.parse_args()
    batches = [(item.split('=', 1)[0], int(item.split('=', 1)[1])) for item in args.batch]
    value, digest = build(args.set, args.run, args.identity, batches, args.note, args.out)
    print(json.dumps({'node': NODE, 'status': value['status'], 'training_admitted': value['training_admitted'],
                      'accepted': value['accepted'], 'by_direction': {d: (v['candidates'], v['accepted']) for d, v in value['by_direction'].items()},
                      'against_the_7b': value['against_the_7b'].get('hy-mt3-7b', {}).get('zh-my', {}).get('acceptance_rate'),
                      'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
