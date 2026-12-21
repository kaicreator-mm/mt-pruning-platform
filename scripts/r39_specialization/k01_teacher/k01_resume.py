"""K01, resumed: the teacher set of this round, read from the sets the readers bound. CPU, torch-free.

  python -I -B scripts/r39_specialization/k01_teacher/k01_resume.py --set FILE [--set FILE ..] --review MANIFEST
                                                  --name NAME [--batch NAME=MINUTES ..] [--after-f02 RECEIPT]

Writes results/K01/receipt-<name>.json once. A set is what k01_review.py bound over one generation plan; the
manifest is the reviewed teacher_source manifest the plans were generated under, from which the acceptance rate of
the references comes, wave by wave. The rule is QUALIFICATION of k01_review.py, fixed before the first candidate of
the round was read: a direction with at least 16 accepted candidates has a usable teacher set; the teacher stands
against the reference by the acceptance rate of its candidates against that of the references; a direction keeps
being generated while its rate is at least two thirds of that of the references. K01 passes, and the distillation
line opens, when at least one direction has a usable set. Nothing here reads a text: ids, counts and hashes.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import k01_review  # noqa: E402
import p01_budget  # noqa: E402
import p01_hf  # noqa: E402

NODE = 'K01'
CODE = ['k01_teacher/k01_review.py', 'k01_teacher/k01_resume.py']


def references(manifest):
    """The acceptance rate of the references by direction, over the units the manifest holds."""
    value = common.read_json(manifest)
    if value.get('purpose') != 'teacher_source':
        raise RuntimeError('not a teacher_source manifest: %s' % manifest)
    out = {}
    for direction in common.DIRECTIONS:
        units = [item for item in value['reviews'] if item['unit']['members'][0]['direction'] == direction]
        good = sum(item['decision'] == 'ACCEPT' for item in units)
        out[direction] = {'units': len(units), 'accepted': good, 'rate': round(good / len(units), 4) if units else None}
    return value, out


def standing(verdict_files):
    """How the readers stood the teacher against the reference, over every verdict written."""
    counts = Counter()
    for path in verdict_files:
        if Path(path).is_file():
            for item in k01_review.review.verdicts(path).values():
                counts[item.get('standing', 'not_given')] += 1
    return dict(counts)


def build(sets, manifest, batches=(), f02=None):
    identity = common.read_json(common.RESULTS / 'P01' / 'identity.json')['models']['hy-mt3-7b']
    p01 = common.read_json(common.RESULTS / 'P01' / 'receipt.json')
    if p01['status'] != 'PASS' or 'hy-mt3-7b' not in p01['qualified_models']:
        raise RuntimeError('the 7B is not the model P01 qualified')
    review, reference_rate = references(manifest)
    found, verdict_files, reasons = [], [], Counter()
    for path in sets:
        value = common.read_json(path)
        if value.get('node') != NODE or value.get('part') != 'teacher_set':
            raise RuntimeError('not a teacher set: %s' % path)
        digest = common.sha256_file(path)
        if value['disputes_left'] or value['undecided']:
            raise RuntimeError('%s still holds %d disputes and %d undecided rows' % (path, len(value['disputes_left']), value['undecided']))
        plan = common.read_json(value['plan_file'])
        verdict_files += value['verdict_files']
        for row in value['rows']:
            reasons[('accepted' if row['decision'] == 'ACCEPT' else 'rejected:' + ','.join(row['reasons']))] += 1
        found.append({'file': str(path), 'sha256': digest, 'plan': {'file': value['plan_file'], 'sha256': value['plan_sha256'],
                                                                     'units': len(plan['units']), 'review_sha256': value['review_sha256']},
                      'candidates_directory': value['candidates_directory'],
                      'units': value['units'], 'accepted': value['accepted'], 'rejected': value['rejected'],
                      'by_direction': value['by_direction'], 'adjudicated': sum(row['adjudicated'] for row in value['rows'])})
    by_direction, ids = {}, {direction: [] for direction in common.DIRECTIONS}
    for direction in common.DIRECTIONS:
        candidates = sum(item['by_direction'][direction]['candidates'] for item in found)
        accepted = sum(item['by_direction'][direction]['accepted'] for item in found)
        rate = round(accepted / candidates, 4) if candidates else None
        reference = reference_rate[direction]['rate']
        ids[direction] = sorted(row['id'] for path in sets for row in common.read_json(path)['rows']
                                if row['direction'] == direction and row['decision'] == 'ACCEPT')
        by_direction[direction] = {
            'candidates': candidates, 'accepted': accepted, 'rejected': candidates - accepted, 'acceptance_rate': rate,
            'reference': reference_rate[direction],
            'usable': accepted >= k01_review.MINIMUM,
            'standing': (None if rate is None or reference is None else
                         'not_weaker_than_reference' if rate >= reference else 'weaker_than_reference'),
            'keeps_generating': rate is not None and reference is not None and rate >= k01_review.SHARE * reference,
            'mean_chrfpp_against_reference': round(sum(item['by_direction'][direction]['mean_chrfpp_against_reference']
                                                       * item['by_direction'][direction]['candidates'] for item in found) / candidates, 4)
            if candidates else None,
            'rejection_reasons': dict(sum((Counter(item['by_direction'][direction]['rejection_reasons']) for item in found), Counter()))}
    usable = [direction for direction, facts in by_direction.items() if facts['usable']]
    return {
        'node': NODE, 'title': common.node(NODE)['title'], 'status': 'PASS' if usable else 'BLOCKED',
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(CODE), 'host': common.host_facts(),
        'work': common.node(NODE)['work'], 'acceptance': common.node(NODE)['acceptance'],
        'teacher': {'model': 'Hy-MT3-7B', 'runtime_arm': 'hf7-nf4', 'meaning': p01_hf.ARMS['hf7-nf4']['meaning'], 'revision': identity['revision'],
                    'weights': {name: info['sha256'] for name, info in identity['weights'].items()},
                    'generation': 'greedy, the budget P01 registered, a source-only prompt (rerun.py K01); the teacher never saw '
                                  'a reference or an evaluation row',
                    'the_failed_f02_adapter': 'not used: the teacher is the original 7B'},
        'source_sentences': {'units': sum(item['plan']['units'] for item in found),
                             'rows': 'the admitted teacher_source fit rows of the manifests the plans name; ids are in usable_training_set',
                             'review_manifest': {'file': str(manifest), 'sha256': common.sha256_file(manifest),
                                                 'snapshot_sha256': review['snapshot_sha256']}},
        'sets': found,
        'per_direction': by_direction,
        'readers_standing': standing(verdict_files),
        'filtering': dict(k01_review.RULE, qualification=k01_review.QUALIFICATION, outcomes=dict(reasons)),
        'usable_training_set': {'rows': sum(len(values) for values in ids.values()),
                                'by_direction': {direction: len(values) for direction, values in ids.items()}, 'ids': ids,
                                'sets': [item['file'] for item in found], 'admitted_for': 'K02: sequence distillation of the 1.8B on the '
                                'accepted candidates, the references of the same rows as the control at the same number of updates'},
        'training_admitted': bool(usable),
        'same_source_control': 'K02 trains the 1.8B on the references of exactly these source rows for exactly the number of updates '
                               'the distillation arm takes; both read through the frozen development gate',
        'distillation_line': 'open' if usable else 'closed',
        'resources': {'lease_batches': [{'batch': name, 'max_minutes': minutes} for name, minutes in batches],
                      'throughput': '7B NF4 greedy on the V100: about 14 minutes for 58 to 62 candidates'},
        'after_f02': f02 or ({'receipt_sha256': common.sha256_file(common.RESULTS / 'F02' / 'receipt.json'),
                              'status': common.read_json(common.RESULTS / 'F02' / 'receipt.json')['status']}
                             if (common.RESULTS / 'F02' / 'receipt.json').is_file() else {'receipt_sha256': None, 'status': 'NOT_RUN'}),
        'route': {'K02': 'READY: matched-source distillation and reference control' if usable else 'not run: K01 did not pass',
                  'K03': 'deferred by the handoff unless a stronger teacher or a new valid hypothesis appears'},
        'failures_and_resume_points': [
            'the first lease batch of wave01 failed before any generation: the transient unit of the lease does not inherit '
            'the environment of the shell, so the review manifest was missing; the batch is run through r39-env.sh since',
            'next entry: another review wave, another generation batch, another bound set; then K02 on the union of the sets'],
        'not_proven': ['that the 7B translates better than the references on average: the standing is read direction by direction '
                       'from the acceptance rates and is named as it comes',
                       'that training on the accepted candidates helps the 1.8B: K02 asks that against the same-source control'],
        'historical': {'receipt.json': 'the receipt of the first round: BLOCKED by the choice of that batch, kept as it is',
                       'sha256': common.sha256_file(common.RESULTS / 'K01' / 'receipt.json')},
        'scope': 'R39_DENSE_R1_K01_TEACHER_SET_FILTERED_BY_READING_NOT_A_TRAINING_QUALITY_RESULT',
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('--set', action='append', required=True, type=Path)
    cli.add_argument('--review', required=True, type=Path)
    cli.add_argument('--name', required=True)
    cli.add_argument('--batch', action='append', default=[], help='NAME=MINUTES of a lease batch the generation took')
    cli.add_argument('--after-f02', type=Path)
    args = cli.parse_args()
    batches = [(item.split('=', 1)[0], int(item.split('=', 1)[1])) for item in args.batch]
    value = build(args.set, args.review, batches, args.after_f02)
    digest = common.write_new(common.RESULTS / NODE / ('receipt-%s.json' % args.name), value)
    print(json.dumps({'node': value['node'], 'status': value['status'], 'usable': [d for d, f in value['per_direction'].items() if f['usable']],
                      'by_direction': {d: {k: f[k] for k in ('candidates', 'accepted', 'acceptance_rate', 'standing', 'keeps_generating')}
                                       for d, f in value['per_direction'].items()},
                      'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
