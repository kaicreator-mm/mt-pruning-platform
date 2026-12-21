"""K01B: the Gemini delivery imported as candidates over the rows of the pack. CPU, torch-free.

  python -I -B scripts/r39_specialization/k01_teacher/k01b_import.py plan     --delivery DIR --pack DIR --out DIR
  python -I -B scripts/r39_specialization/k01_teacher/k01b_import.py import   --delivery DIR --dir DIR
  python -I -B scripts/r39_specialization/k01_teacher/k01b_import.py status   --dir DIR

The delivery is mirrored from the Drive by rclone before this runs (gdrive:R39/Wave03_Gemini_Teacher to DIR);
nothing here talks to the Drive. For every shard the manifest lists: the file is the one its sha256 names, it
holds the records the manifest counts in the directions it counts, and a same-source record (T01, T02) names a
row of the pack with the same source hash, direction and family. A record of another track (T03 to T06: sources
the teacher wrote itself) is listed and hashed and is not a same-source candidate. A record the delivery names no
model for is imported with the gap written on it (lineage_notes) and counted on its shard: the model is a fact of the
lineage the provider did not give, and the admission of a candidate rests on the readers, not on a name. What passes is one candidate
file in the layout the review reads (k01_review.py sheet and bind) with the teacher, the model, the batch and the
shard beside it; a Gemini self-check is copied as a claim and is no admission.

Incremental and written once: a record delivered again with the same text is skipped, one delivered with another
text is a conflict and is not imported; a shard whose hash differs from the one the ledger holds is listed and
not imported. Every run appends an import record to the ledger.
"""
import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
REPO = NODES.parents[1]
for _p in (NODES, NODES / 'p01_baseline', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import p01_budget  # noqa: E402
import admission  # noqa: E402
import k01_pack  # noqa: E402
import k01c_generate  # noqa: E402

NODE = 'K01B'
TEACHER = 'gemini'
CODE = ['k01_teacher/k01b_import.py']
SAME_SOURCE = ('T01', 'T02')
SCOPE = 'R39_DENSE_R1_K01B_GEMINI_CANDIDATES_NOT_A_TRAINING_ADMISSION'


def read_manifest(delivery):
    path = Path(delivery) / 'manifest.json'
    manifest = common.read_json(path)
    shards = manifest.get('shards')
    if not isinstance(shards, list) or not shards or manifest.get('total_shards') != len(shards):
        raise RuntimeError('the manifest does not list its shards')
    return manifest, common.sha256_file(path)


def verify_shard(delivery, shard):
    """(records, issues): the file is where the manifest says and is what it hashed, with the rows it counts."""
    delivery = Path(delivery).resolve()
    path = (delivery / shard['path']).resolve()
    issues = []
    if delivery not in path.parents:
        return [], ['outside the delivery: %s' % shard['path']]
    if not path.is_file():
        return [], ['missing: %s' % shard['path']]
    data = path.read_bytes()
    if common.sha(data) != shard.get('sha256'):
        issues.append('sha256 is not the one the manifest names')
    if shard.get('byte_size') not in (None, len(data)):
        issues.append('byte_size is %s, the file holds %d' % (shard.get('byte_size'), len(data)))
    records = [json.loads(line) for line in data.decode('utf-8').splitlines() if line.strip()]
    if len(records) != shard.get('record_count'):
        issues.append('record_count is %s, the file holds %d' % (shard.get('record_count'), len(records)))
    directions = dict(Counter(r.get('direction') for r in records))
    if shard.get('direction_counts') not in (None, directions):
        issues.append('direction_counts is %s, the file holds %s' % (shard.get('direction_counts'), directions))
    if shard.get('family_count') not in (None, len({r.get('family_id') for r in records})):
        issues.append('family_count is %s, the file holds %d' % (shard.get('family_count'), len({r.get('family_id') for r in records})))
    return records, issues


def text_of(value):
    for key in ('teacher_target', 'translation'):
        if isinstance(value.get(key), str) and value[key].strip():
            return value[key].strip()
    return ''


def model_of(value):
    model = value.get('teacher_model') or (value.get('teacher') or {}).get('model')
    return str(model).strip() if model else ''


def self_check(value):
    """The teacher's own claims as delivered, under either field name; never an admission."""
    checks = value.get('quality_checks') or value.get('self_check') or {}
    complete = checks.get('completeness', checks.get('complete'))
    uncertain = checks.get('uncertain', value.get('uncertain'))
    return {'complete': complete, 'uncertain': uncertain, 'claims': checks}


def normalized(value, pack_records):
    """(record or None, issues, notes): a same-source record against its row of the pack. An issue stops the record; a
    note is a gap of the lineage that is recorded and does not stop it."""
    issues, notes = [], []
    source_id = value.get('source_id')
    row = pack_records.get(source_id)
    if row is None:
        return None, ['source_id %r is not a row of the pack' % source_id], []
    if value.get('source_sha256') not in (None, row['source_sha256']):
        issues.append('source_sha256 is not the one of its row')
    if isinstance(value.get('source'), str) and value['source'].strip() != row['source']:
        issues.append('the source it carries is not the source of its row')
    if value.get('direction') != row['direction']:
        issues.append('direction %r is not %s' % (value.get('direction'), row['direction']))
    if value.get('family_id') not in (None, row['family_id']):
        issues.append('family_id is not the one of its row')
    text = text_of(value)
    if not text:
        issues.append('no translation')
    model = model_of(value)
    if not model or model.lower() == 'unknown':
        notes.append('the model is not named: the delivery writes unknown')
    if value.get('admission_status') not in (None, 'PENDING') or value.get('self_review_status') not in (None, 'CANDIDATE_ACCEPT', 'CANDIDATE'):
        issues.append('the delivery claims %r / %r: a self-check is no admission' % (value.get('admission_status'), value.get('self_review_status')))
    return {'source_id': source_id, 'text': text, 'model': model, 'teacher': value.get('teacher_provider') or (value.get('teacher') or {}).get('provider') or 'Gemini',
            'check': self_check(value), 'model': model or 'unknown'}, issues, notes


def plan(delivery, pack, out, data_root):
    """The generation the Gemini candidates belong to: the rows of the pack as units, the delivery it reads."""
    delivery, pack = Path(delivery), Path(pack)
    manifest, manifest_sha256 = read_manifest(delivery)
    records, pack_sha256 = k01c_generate.pack_rows(pack)
    rows, pin = admission.admitted(data_root, 'teacher_source')
    _, digest = admission.snapshot(data_root)
    by_id = {row['id']: row for row in rows}
    snapshot = common.read_json(common.RESULTS / 'D03' / 'receipt.json')['snapshot']
    if snapshot['rows.jsonl']['sha256'] != digest:
        raise RuntimeError('the snapshot the pack was built on is not the one D03 pinned')
    value = {
        'node': NODE, 'role': 'fit', 'purpose': 'teacher_source', 'original_model': TEACHER,
        'teacher': {'provider': 'Gemini', 'delivery': str(delivery.resolve()), 'manifest_sha256_at_plan': manifest_sha256,
                    'wave': manifest.get('wave'), 'schema_version': manifest.get('schema_version')},
        'pack': {'name': k01_pack.PACK, 'dir': str(pack.resolve()), 'manifest_sha256': pack_sha256, 'rows': len(records)},
        'inputs': snapshot, 'review_sha256': pin, 'training_admitted': False,
        'units': [admission.identity([by_id[record['source_id']]], 'teacher_source') for record in records],
        'pilot': [record['source_id'] for record in records if record['pilot']],
        'rule': 'a Gemini self-check is copied as a claim and is no admission: two readers and the adjudication of this '
                'repository decide every candidate (k01_review.py); a record whose source_id, source hash, direction or '
                'family does not match its row of the pack is not imported',
        'source_commit': common.git('rev-parse', 'HEAD'), 'code': common.code_sha256(CODE), 'scope': SCOPE,
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    return value, common.write_new(out / 'plan.json', value)


def ledger(directory):
    """What was imported before: shard path -> sha256, and the text every imported candidate holds."""
    hashes, texts = {}, {}
    for path in sorted((Path(directory) / 'imports').glob('import-*.json')):
        for shard in common.read_json(path)['shards']:
            hashes[shard['path']] = shard['sha256']
            for source_id, text_sha in (shard.get('text_sha256') or {}).items():
                texts[source_id] = text_sha
    return hashes, texts


def import_delivery(delivery, directory):
    """Every shard of the manifest the ledger does not hold yet: verified, its same-source records written once."""
    directory = Path(directory).resolve()
    plan_value = common.read_json(directory / 'plan.json')
    plan_sha256 = common.sha256_file(directory / 'plan.json')
    if plan_value['node'] != NODE:
        raise RuntimeError('not a K01B generation directory')
    records, pack_sha256 = k01c_generate.pack_rows(plan_value['pack']['dir'])
    if pack_sha256 != plan_value['pack']['manifest_sha256']:
        raise RuntimeError('the pack changed since the plan was registered')
    pack_records = {record['source_id']: record for record in records}
    manifest, manifest_sha256 = read_manifest(delivery)
    known, texts = ledger(directory)
    number = len(list((directory / 'imports').glob('import-*.json'))) + 1
    (directory / 'imports').mkdir(exist_ok=True)
    entry = {'import': number, 'at': common.now(), 'manifest_sha256': manifest_sha256, 'wave': manifest.get('wave'),
             'batch_id': manifest.get('batch_id'), 'teacher_model': manifest.get('teacher_model'), 'shards': []}
    for shard in manifest['shards']:
        item = {'path': shard['path'], 'track': shard.get('track'), 'batch_id': shard.get('batch_id'), 'sha256': shard.get('sha256'),
                'same_source': shard.get('track') in SAME_SOURCE or (shard.get('source_lineage') or {}).get('same_source_pack_used') is True,
                'lineage': shard.get('source_lineage'), 'imported': 0, 'skipped_same': 0, 'conflicts': [], 'issues': [], 'notes': [],
                'model_unnamed': 0, 'text_sha256': {}}
        if known.get(shard['path']) not in (None, shard.get('sha256')):
            item['issues'].append('published under another hash than the ledger holds (%s): not imported' % known[shard['path']][:12])
            entry['shards'].append(item)
            continue
        values, issues = verify_shard(delivery, shard)
        item['rows'] = len(values)
        item['issues'] += issues
        if not item['same_source']:
            entry['shards'].append(item)                          # listed and hashed; no same-source candidate
            continue
        for index, value in enumerate(values):
            candidate, problems, notes = normalized(value, pack_records)
            if candidate is None or problems:
                item['issues'].append('record %d (%s): %s' % (index, value.get('source_id'), '; '.join(problems or ['not a row of the pack'])))
                continue
            if issues:
                continue                                          # a shard that is not what its manifest says imports nothing
            prior = texts.get(candidate['source_id'])
            if prior:
                if prior == common.text_sha(candidate['text']):
                    item['skipped_same'] += 1
                else:
                    item['conflicts'].append(candidate['source_id'])
                continue
            data = {'id': candidate['source_id'], 'plan_sha256': plan_sha256, 'text': candidate['text'],
                    'text_sha256': common.text_sha(candidate['text']),
                    'finish': 'eos' if candidate['check']['complete'] is True else 'unfinished',
                    'tokens': None, 'cap': None, 'status': 'CANDIDATE_ONLY', 'teacher': TEACHER,
                    'evidence': {'provider': candidate['teacher'], 'model': candidate['model'], 'shard': shard['path'],
                                 'shard_sha256': shard.get('sha256'), 'record': index, 'batch_id': shard.get('batch_id') or value.get('batch_id'),
                                 'self_check': candidate['check'], 'delivery_id': value.get('id'), 'lineage_notes': notes}}
            with tempfile.TemporaryDirectory(dir=directory) as temp:
                staged = Path(temp) / 'new'
                common.write_new(staged, data)
                os.link(staged, directory / (common.sha(candidate['source_id']) + '.json'))
            item['text_sha256'][candidate['source_id']] = data['text_sha256']
            item['imported'] += 1
            if notes:
                item['notes'] = sorted(set(item['notes']) | set(notes))
                item['model_unnamed'] += int(any('model is not named' in note for note in notes))
        entry['shards'].append(item)
    entry['imported'] = sum(s['imported'] for s in entry['shards'])
    entry['conflicts'] = sum(len(s['conflicts']) for s in entry['shards'])
    return entry, common.write_new(directory / 'imports' / ('import-%03d.json' % number), entry)


def status(directory):
    directory = Path(directory)
    plan_value = common.read_json(directory / 'plan.json')
    members = {member['id']: member for unit in plan_value['units'] for member in unit['members']}
    pilot = set(plan_value['pilot'])
    done = [key for key in members if (directory / (common.sha(key) + '.json')).is_file()]
    by_direction = {d: {'rows': sum(m['direction'] == d for m in members.values()), 'imported': sum(members[k]['direction'] == d for k in done)}
                    for d in common.DIRECTIONS}
    imports = sorted(common.read_json(p) for p in (directory / 'imports').glob('import-*.json'))
    return {'node': NODE, 'plan_sha256': common.sha256_file(directory / 'plan.json'), 'rows': len(members), 'imported': len(done),
            'pilot_imported': sum(key in pilot for key in done), 'by_direction': by_direction,
            'imports': [{'import': e['import'], 'at': e['at'], 'imported': e['imported'], 'conflicts': e['conflicts'],
                         'shards': [(s['path'], s['imported'], len(s['issues'])) for s in e['shards']]} for e in imports]}


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = cli.add_subparsers(dest='step', required=True)
    p = action.add_parser('plan')
    p.add_argument('--delivery', type=Path, required=True)
    p.add_argument('--pack', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data-root', type=Path, default=admission.ROOT)
    p = action.add_parser('import')
    p.add_argument('--delivery', type=Path, required=True)
    p.add_argument('--dir', type=Path, required=True)
    p = action.add_parser('status')
    p.add_argument('--dir', type=Path, required=True)
    args = cli.parse_args()
    if args.step == 'plan':
        value, digest = plan(args.delivery, args.pack, args.out, args.data_root)
        print(json.dumps({'node': NODE, 'plan_sha256': digest, 'rows': len(value['units']), 'pilot': len(value['pilot'])}))
        return 0
    if args.step == 'import':
        entry, digest = import_delivery(args.delivery, args.dir)
        print(json.dumps({'node': NODE, 'import': entry['import'], 'manifest_sha256': entry['manifest_sha256'], 'imported': entry['imported'],
                          'conflicts': entry['conflicts'], 'shards': [(s['path'], s['same_source'], s.get('rows'), s['imported'], s['issues'][:3])
                                                                        for s in entry['shards']], 'sha256': digest}, ensure_ascii=False))
        return 0
    print(json.dumps(status(args.dir)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
