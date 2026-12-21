"""K01B: the receipt of the node over the Gemini delivery: what the Drive held, what was imported and what the
readers accepted. CPU, torch-free.

  python -I -B scripts/r39_specialization/k01_teacher/k01b_node.py --set SET.json --run DIR
                                        [--note TEXT ..] --out TAG

SET is what k01_review.py bind wrote over the candidates k01b_import.py wrote into the generation directory --run
(the V100 holds it: plan.json, one candidate file a row, imports/). Writes results/K01B/receipt-<tag>.json once.
The teacher never ran here: its provider, its model names and the lineage of every shard are read from the ledger,
and its own self-checks are counted as claims beside the decisions of the readers, never as admissions. The node
passes when the set is bound and holds an accepted candidate: those are admitted for the selection of K01E, no
further. Raw text stays on the V100: the receipt holds counts and hashes.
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
import k01c_node  # noqa: E402
import p01_budget  # noqa: E402

NODE = 'K01B'
CODE = ['k01_teacher/k01b_node.py', 'k01_teacher/k01b_import.py', 'k01_teacher/k01_review.py']
TEACHER = 'gemini'


def delivery(run, ids):
    """What the ledger holds: every shard with its hash and lineage, the models the candidates name, the claims of
    the self-check beside the decisions of the readers."""
    imports = [common.read_json(path) for path in sorted((Path(run) / 'imports').glob('import-*.json'))]
    shards, models, claims = [], Counter(), Counter()
    for entry in imports:
        for shard in entry['shards']:
            shards.append({k: shard.get(k) for k in ('path', 'track', 'batch_id', 'sha256', 'same_source', 'lineage', 'rows', 'imported',
                                                     'skipped_same', 'conflicts', 'issues')}
                          | {'import': entry['import'], 'at': entry['at'], 'manifest_sha256': entry['manifest_sha256']})
    for row_id in ids:
        path = Path(run) / (common.sha(row_id) + '.json')
        if not path.is_file():
            continue
        value = common.read_json(path)
        models[value.get('evidence', {}).get('model') or 'not named'] += 1
    return {'imports': len(imports), 'manifests': sorted({e['manifest_sha256'] for e in imports}),
            'manifest_teachers': sorted({str(e.get('teacher_model')) for e in imports}),
            'batches': sorted({str(e.get('batch_id')) for e in imports}),
            'shards': shards,
            'imported': sum(s['imported'] or 0 for s in shards), 'skipped_same': sum(s['skipped_same'] or 0 for s in shards),
            'conflicts': sum(len(s['conflicts'] or []) for s in shards),
            'same_source_shards': sum(bool(s['same_source']) for s in shards), 'other_tracks_listed': sum(not s['same_source'] for s in shards),
            'shards_with_issues': sum(bool(s['issues']) for s in shards),
            'models_the_candidates_name': dict(sorted(models.items()))}


def self_claims(bound, run):
    """The teacher's own completeness claim against the decision of the readers, row by row of the bound set."""
    out = Counter()
    for row in bound['rows']:
        path = Path(run) / (common.sha(row['id']) + '.json')
        if not path.is_file():
            continue
        claim = common.read_json(path).get('evidence', {}).get('self_check', {})
        out['claim_complete_%s__%s' % (str(claim.get('complete')).lower(), str(row['decision']).lower())] += 1
    return {'rows': dict(sorted(out.items())),
            'meaning': 'claim_complete_<the claim>__<the decision of the readers>: a self-check is a claim and no admission'}


def build(set_file, run, notes=(), out_tag='receipt'):
    bound = common.read_json(set_file)
    if bound.get('node') != 'K01' or bound.get('part') != 'teacher_set':
        raise RuntimeError('not a bound teacher set')
    run = Path(run)
    plan = common.read_json(run / 'plan.json')
    if plan.get('node') != NODE or plan['original_model'] != TEACHER:
        raise RuntimeError('not a generation directory of K01B')
    if plan['pack']['manifest_sha256'] != common.read_json(common.RESULTS / 'K01A' / 'receipt.json')['manifest_sha256']:
        raise RuntimeError('the generation is not the plan of K01B over the pack of K01A')
    if bound['plan_sha256'] != common.sha256_file(run / 'plan.json'):
        raise RuntimeError('the set was bound over another plan')
    bound_ok = bound['status'] == 'BOUND' and not bound['disputes_left'] and not bound['undecided']
    accepted = bound['accepted']
    status = 'PASS' if bound_ok and accepted else ('BLOCKED' if not bound_ok else 'COMPLETE_NEGATIVE')
    ids = [row['id'] for row in bound['rows']]
    read = k01c_node.readings(bound, plan, [], [])
    for key in ('time', 'vram'):
        read.pop(key, None)
    read['resumability'] = {'meaning': 'nothing ran here: the import is incremental (a record delivered again with the same '
                                       'text is skipped, one with another text is a conflict), a shard under another hash is listed '
                                       'and not imported, every run appends to the ledger'}
    node = common.node(NODE)
    facts = delivery(run, ids)
    value = {
        'node': NODE, 'title': node['title'], 'work': node['work'], 'acceptance': node['acceptance'], 'status': status,
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(CODE), 'host': common.host_facts(), 'run': True,
        'teacher': {'provider': 'Gemini, arranged by the Owner (R39-WAVE03-GEMINI-TEACHER-DISTILLATION); no paid API of this repository',
                    'models_the_candidates_name': facts['models_the_candidates_name'],
                    'sees': 'the source pack of K01A: source, family, direction, domain, phenomena; no reference, no translation '
                            'of another teacher, no student output, no dev192 and no holdout row'},
        'plan': {'file': str(run / 'plan.json'), 'sha256': bound['plan_sha256'], 'pack_manifest_sha256': plan['pack']['manifest_sha256'],
                 'rows': bound['units'], 'pilot': len(plan['pilot']), 'review_sha256': plan['review_sha256'], 'rule': plan['rule']},
        'delivery': facts, 'self_claims': self_claims(bound, run),
        'teacher_set': {'file': str(set_file), 'sha256': common.sha256_file(set_file), 'status': bound['status'],
                        'verdict_files': bound['verdict_files'], 'adjudication_file': bound['adjudication_file']},
        'training_admitted': bool(bound_ok and accepted), 'accepted': accepted, 'rejected': bound['rejected'], 'undecided': bound['undecided'],
        'disputes_left': bound['disputes_left'], 'by_direction': bound['by_direction'], 'readings': read,
        'new_candidate': False,
        'resources': {'lease_batches': [], 'gpu': 'none: the teacher ran at its provider; the import and the reading are CPU'},
        'failures_and_resume_points': list(notes),
        'not_proven': [
            'that a Gemini self-check holds: its claims are counted beside the decisions of the readers and admit nothing',
            'that the model the delivery names is the model that wrote a record: the provider is read from the delivery',
            'that Gemini translates better than the 7B, the K128 or the reference: the acceptance rates and the standing here are '
            'two readers over these sources, and the selection of K01E reads them with the others',
            'that the records of the other tracks (sources the teacher wrote itself) are anything but listed and hashed',
        ],
        'scope': 'R39_DENSE_R1_K01B_GEMINI_CANDIDATES_FILTERED_NOT_A_TRAINING_ADMISSION',
    }
    return value, common.write_receipt(NODE, value, out_tag)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('--set', type=Path, required=True)
    cli.add_argument('--run', type=Path, required=True)
    cli.add_argument('--note', action='append', default=[])
    cli.add_argument('--out', default='receipt')
    args = cli.parse_args()
    value, digest = build(args.set, args.run, args.note, args.out)
    print(json.dumps({'node': NODE, 'status': value['status'], 'training_admitted': value['training_admitted'],
                      'accepted': value['accepted'], 'by_direction': {d: (v['candidates'], v['accepted']) for d, v in value['by_direction'].items()},
                      'models': value['teacher']['models_the_candidates_name'], 'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
