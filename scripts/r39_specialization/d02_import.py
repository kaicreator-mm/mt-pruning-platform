"""D02: import the first Wave01 supplement snapshot. CPU, standard library and rclone.

  python3 -I -B scripts/r39_specialization/d02_import.py --data-root DIR [--out NAME] [--snapshot NAME]

The snapshot (docs/research/r39-specialization/wave01-snapshot.json, frozen at the planning commit)
names 14 shards by file id with the sha256, the bytes and the row count their manifests declared.
Each shard is identified by that hash (and the Drive id of the file of that name is compared with
the id the snapshot lists), then validated row by row: the keys of its track, the id format, ids
unique over the whole snapshot, the direction, the relation inside a family (three senses of one
surface form, one ACCEPT, one REJECT and one ABSTAIN per gating family, two variants of one
minimal pair), the spans (every aligned, affected or visible span occurs in its text) and the
labels. The mechanical checks of common.py run on every pair.

Structural checks do not confer semantic admission. A structurally eligible
record is a candidate for review. Gemini kept generating
after the snapshot; the later files are listed as what they are and are not part of this snapshot,
which is never rewritten.

Raw text stays in DATA_ROOT; the receipt holds hashes and counts. Only the supplement folder is read.
"""
import argparse
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common  # noqa: E402
import d01_recover as d01  # noqa: E402

NODE = 'D02'
OPERATOR = {'actor_role': 'builder', 'operator_kind': 'other', 'operator_id': 'zcode:builder-i152',
            'session_ref': 'zcode-local-sess-f8835396-20261220', 'transport_actor': 'kaicreator-mm', 'task': '#152'}
SNAPSHOT_BLOB = 'f705a842962283e7750b1c4f5105e1324f4ca58f'
FOLDER = '1X7cbyZfMiZ-k7kTjcnLszbitOD_NPayX'
COMMON = ('id', 'family_id', 'track', 'direction', 'source', 'capabilities', 'register', 'domain', 'origin',
          'role', 'self_check', 'uncertainty_note')
TRACK_KEYS = {
    'B1': ('target', 'alignments'),
    'B2': ('target',),
    'B3': ('target', 'sense_id', 'sense_candidates', 'context_evidence', 'alignments'),
    'B4': ('visible_source_prefix', 'full_source', 'candidate_sense_id', 'expected_action', 'evidence_visible', 'target'),
    'B5': ('target', 'variant_id', 'changed_fact', 'affected_spans', 'expected_relation'),
    'B6': ('target', 'entity_id', 'name_status', 'source_evidence', 'alignments'),
}
ID_FORMAT = re.compile(r'^R39-W01-(B[1-6])-(\d{6})$')
PER_FAMILY = {'B3': 3, 'B4': 3, 'B5': 2}
ACTIONS = ('ACCEPT', 'REJECT', 'ABSTAIN')
SHARD = re.compile(r'^B([1-6])-part(\d{3})\.jsonl$')


def validate_row(track, row):
    """The keys, the id, the direction and the labels of one row."""
    problems = []
    missing = [k for k in COMMON + TRACK_KEYS[track] if k not in row]
    if missing:
        return ['missing ' + ','.join(missing)]
    match = ID_FORMAT.match(str(row['id']))
    if not match or match.group(1) != track:
        problems.append('id_not_of_the_track')
    if row['track'] != track:
        problems.append('track_field_differs')
    if row['direction'] not in common.DIRECTIONS:
        problems.append('direction_not_zh_my_or_my_zh')
    if row['self_check'] not in ('PASS', 'UNCERTAIN'):
        problems.append('self_check_not_pass_or_uncertain')
    if row['self_check'] == 'UNCERTAIN' and not (row.get('uncertainty_note') or '').strip():
        problems.append('uncertain_without_a_note')
    if row['role'] != 'training_candidate':
        problems.append('role_not_training_candidate')
    if not (row['source'] or '').strip():
        problems.append('empty_source')
    if track != 'B4' and not (row.get('target') or '').strip():
        problems.append('empty_target')
    if track == 'B4':
        if row['expected_action'] not in ACTIONS:
            problems.append('expected_action_not_accept_reject_abstain')
        if not row['full_source'].startswith(row['visible_source_prefix']):
            problems.append('visible_prefix_not_a_prefix_of_the_full_source')
        if row['source'] != row['visible_source_prefix']:
            problems.append('source_is_not_the_visible_prefix')
        if row['expected_action'] == 'ACCEPT' and not (row.get('target') or '').strip():
            problems.append('accept_case_without_a_target')
    if track == 'B3' and row['sense_id'] not in (row.get('sense_candidates') or []):
        problems.append('sense_id_not_among_the_candidates')
    return problems


def span_problems(track, row):
    """Every aligned, affected or visible span must occur in the text it is said to be a span of."""
    problems = []
    for alignment in row.get('alignments') or []:
        for side, text in (('source_span', row.get('source')), ('target_span', row.get('target'))):
            span = alignment.get(side) if isinstance(alignment, dict) else None
            if not span or not text or span not in text:
                problems.append(side + '_not_in_its_text')
    if track == 'B5':
        problems += ['affected_span_not_in_the_target'] * sum(1 for s in row.get('affected_spans') or []
                                                              if not s or s not in (row.get('target') or ''))
    return problems


def family_problems(track, members):
    """What the rows of one family owe each other."""
    if track not in PER_FAMILY:
        return ['family_has_more_than_one_record'] if len(members) > 1 else []
    problems = ['family_has_%d_records_not_%d' % (len(members), PER_FAMILY[track])] if len(members) != PER_FAMILY[track] else []
    if len({m['direction'] for m in members}) != 1:
        problems.append('direction_differs_inside_the_family')
    if track == 'B4' and sorted(m['expected_action'] for m in members) != sorted(ACTIONS):
        problems.append('family_is_not_one_accept_one_reject_one_abstain')
    if track == 'B5' and sorted(m['variant_id'] for m in members) != ['A', 'B']:
        problems.append('family_is_not_variants_A_and_B')
    return problems


def classify(track, row):
    """One state per row; B4 is gating data and is never a training pair here."""
    if track == 'B4':
        return 'GATING_CASE', [], []
    fails, flags = common.pair_checks(row.get('source') or '', row.get('target') or '', row['direction'])
    if fails:
        return 'FAILED', fails, flags
    if row['self_check'] != 'PASS':
        return 'ISOLATED_UNCERTAIN', fails, flags
    other_script = 'han_on_myanmar_side' if row['direction'] == 'zh-my' else 'myanmar_letters_on_zh_side'
    if 'digit_multiset_differs' in flags or other_script in flags:
        return 'ISOLATED_MECHANICAL_REVIEW', fails, flags
    return 'QUALIFIED_CANDIDATE', fails, flags


def folder_listing():
    """Name, id and size of every file of the supplement folder on the Drive; None when it cannot be read."""
    run = subprocess.run(['rclone', 'lsjson', 'gdrive,root_folder_id=%s:' % FOLDER, '--files-only', '--no-mimetype'],
                         capture_output=True, text=True, encoding='utf-8', timeout=300)
    if run.returncode != 0:
        return None, run.stderr.strip()[-200:]
    entries = json.loads(run.stdout)
    return {e['Name']: {'id': e['ID'], 'bytes': e['Size']} for e in entries}, None


def run(data_root, out_name, snapshot_name, with_drive=True):
    root, out = Path(data_root), Path(data_root) / snapshot_name
    local = root / 'supplement'
    snapshot = common.read_json(common.WAVE01)
    hashed = d01.hash_directory(local)
    drive, drive_error = folder_listing() if with_drive else (None, 'not requested')
    shards, listed = {}, []
    for track, facts in sorted(snapshot['tracks'].items()):
        for file in facts['files']:
            name, key = file['name'], '%s/%s' % (track, file['name'])
            row = hashed.get(name)
            found = row if row and row['sha256'] == file['declared_sha256'] else \
                next((h for n, h in sorted(hashed.items()) if h['sha256'] == file['declared_sha256']), None)
            facts_row = {'track': track, 'name': name, 'sha256': file['declared_sha256'],
                         'expected_bytes': file['expected_bytes'], 'declared_rows': file['declared_rows'],
                         'snapshot_drive_id': file['drive_matches'][0]['id']}
            if found:
                actual_name = name if row is found else next(n for n, h in hashed.items() if h is found)
                facts_row.update(status='VERIFIED' if row is found else 'VERIFIED_UNDER_ANOTHER_NAME',
                                 actual_name=actual_name, bytes=found['bytes'],
                                 bytes_agree=found['bytes'] == file['expected_bytes'])
                rows, errors = d01.read_rows(local / actual_name)
                facts_row.update(rows=len(rows), rows_agree=len(rows) == file['declared_rows'], parse_errors=errors)
                if drive:
                    on_drive = drive.get(actual_name)
                    facts_row['drive_id'] = on_drive['id'] if on_drive else None
                    facts_row['snapshot_id_names_this_file'] = bool(on_drive) and on_drive['id'] == facts_row['snapshot_drive_id']
                    facts_row['drive_bytes_agree'] = bool(on_drive) and on_drive['bytes'] == file['expected_bytes']
            else:
                facts_row.update(status='MISMATCH' if row else 'MISSING')
            listed.append(facts_row)
            if found:
                shards[key] = (track, local / actual_name)
    not_ok = sorted('%s/%s' % (r['track'], r['name']) for r in listed
                    if r['status'] != 'VERIFIED' or not r.get('bytes_agree') or not r.get('rows_agree'))

    items, problems = defaultdict(list), Counter()
    ids = Counter()
    for key, (track, path) in sorted(shards.items()):
        for row in d01.read_rows(path)[0]:
            row['_shard'] = key.split('/')[1]
            found = validate_row(track, row) + span_problems(track, row)
            problems.update(found)
            if not found:
                ids[row['id']] += 1
                items[track].append(row)
    # a row with a broken id or direction cannot be placed in its family; families are checked over the rest
    inside_families = Counter()
    for track, rows in items.items():
        families = defaultdict(list)
        for row in rows:
            families[row['family_id']].append(row)
        for members in families.values():
            inside_families.update(family_problems(track, members))
    duplicated = sorted(k for k, v in ids.items() if v > 1)
    states, flags, candidates = {}, {}, {}
    for track in sorted(TRACK_KEYS):
        rows = items[track]
        by_state = defaultdict(Counter)
        flag_count = Counter()
        for row in rows:
            row['state'], row['fails'], row['flags'] = classify(track, row)
            by_state[row['state']][row['direction']] += 1
            flag_count.update(f for f in row['flags'])
        states[track] = {s: dict(by_state[s]) for s in ('QUALIFIED_CANDIDATE', 'ISOLATED_UNCERTAIN',
                                                        'ISOLATED_MECHANICAL_REVIEW', 'GATING_CASE', 'FAILED') if by_state[s]}
        flags[track] = dict(sorted(flag_count.items()))
        candidates[track] = {'candidates': len(rows), 'families': len({r['family_id'] for r in rows}),
                             'structural_pairs': sum(by_state['QUALIFIED_CANDIDATE'].values()), 'trainable_pairs': 0,
                             'gating_cases': sum(by_state['GATING_CASE'].values()),
                             'uncertain': sum(r['self_check'] == 'UNCERTAIN' for r in rows),
                             'directions': dict(Counter(r['direction'] for r in rows))}
    declared = {t: {'records': f['records'], 'families': f['families'], 'uncertain': f['uncertain'],
                    'direction_counts': f['direction_counts']} for t, f in snapshot['tracks'].items()}
    agrees = {t: {'records': candidates[t]['candidates'] == d['records'],
                  'families': candidates[t]['families'] == d['families'],
                  'uncertain': candidates[t]['uncertain'] == d['uncertain'],
                  'directions': candidates[t]['directions'] == d['direction_counts']} for t, d in declared.items()}
    later = []
    for name, row in sorted(hashed.items()):
        if SHARD.match(name) and not any(r['name'] == name for r in listed):
            rows, errors = d01.read_rows(local / name)
            later.append({'name': name, 'sha256': row['sha256'], 'bytes': row['bytes'], 'rows': len(rows),
                          'parse_errors': errors, 'drive_id': (drive or {}).get(name, {}).get('id')})

    outputs = {}
    for track in sorted(TRACK_KEYS):
        digest, count = d01.write_jsonl_new(out / ('items-%s.jsonl' % track), items[track])
        outputs['items-%s.jsonl' % track] = {'sha256': digest, 'rows': count}
    structural = sum(c['structural_pairs'] for c in candidates.values())
    passed = (not not_ok and not problems and not inside_families and not duplicated and structural > 0
              and all(all(v.values()) for v in agrees.values()))
    receipt = {
        'node': NODE, 'title': common.node(NODE)['title'], 'status': 'BLOCKED' if passed else 'FAILED_TECHNICAL',
        'structure_passed': passed, 'semantic_review': 'PENDING',
        'resume_point': 'publish a snapshot-bound semantic subset through admission.py',
        'recorded_at': common.now(), 'operator': OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(['common.py', 'd01_recover.py', 'd02_import.py']), 'host': common.host_facts(),
        'data_root': str(data_root),
        'snapshot': {'path': 'docs/research/r39-specialization/wave01-snapshot.json', 'blob': SNAPSHOT_BLOB,
                     'sha256': common.sha256_file(common.WAVE01), 'checked_at': snapshot['checked_at'],
                     'status_as_declared': snapshot['status'], 'folder': FOLDER,
                     'declared_records': snapshot['progress']['total_completed_records'],
                     'declared_uncertain': snapshot['progress']['total_uncertain_records']},
        'drive_listing': 'READ' if drive else 'NOT_RUN: ' + str(drive_error),
        'shards': listed,
        'identity': {'files': dict(Counter(r['status'] for r in listed)), 'not_established_or_disagreeing': not_ok,
                     'snapshot_id_names_another_file': sorted('%s/%s' % (r['track'], r['name']) for r in listed
                                                              if r.get('snapshot_id_names_this_file') is False),
                     'parse_errors': sum(r.get('parse_errors') or 0 for r in listed)},
        'row_problems': dict(sorted(problems.items())), 'family_problems': dict(sorted(inside_families.items())),
        'duplicate_ids': duplicated,
        'tracks': {t: {'declared': declared[t], 'actual': candidates[t], 'declared_agrees': agrees[t],
                       'states': states[t], 'flags': flags[t]} for t in sorted(TRACK_KEYS)},
        'totals': {'candidates': sum(c['candidates'] for c in candidates.values()),
                   'structural_pairs': structural, 'trainable_pairs': 0, 'gating_cases': sum(c['gating_cases'] for c in candidates.values()),
                   'uncertain': sum(c['uncertain'] for c in candidates.values())},
        'later_files_not_in_this_snapshot': later,
        'snapshot_output': outputs,
        'meaning': {
            'candidate': 'a valid row of the snapshot',
            'structural_pair': 'a pair with self_check PASS and no mechanical fail; fidelity not reviewed',
            'GATING_CASE': 'a B4 row: gating data with its label; never a training pair in this batch',
            'later_files': 'files generated after the snapshot: a later snapshot would have to be frozen '
                           'and checked the same way before any use',
        },
        'not_proven': [
            'Fidelity, naturalness and the truth of the sense and gating labels: checked here for structure '
            'and spans only.',
            'The declared sha256 of a shard is the generator\'s own figure; it is confirmed against the bytes, '
            'not against an independent hashing by the planner.',
        ],
        'scope': 'R39_DENSE_R1_D02_IMPORT_NOT_TRAINING_ADMISSION',
    }
    digest = common.write_new(common.RESULTS / NODE / out_name, receipt)
    return receipt, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', default='/home/cc/.cache/mt-pruning/r39-r1-data')
    parser.add_argument('--out', default='receipt.json')
    parser.add_argument('--snapshot-dir', default='d02')
    parser.add_argument('--no-drive', action='store_true')
    args = parser.parse_args()
    receipt, digest = run(args.data_root, args.out, args.snapshot_dir, not args.no_drive)
    print(json.dumps({'node': NODE, 'status': receipt['status'], 'identity': receipt['identity'],
                      'row_problems': receipt['row_problems'], 'family_problems': receipt['family_problems'],
                      'totals': receipt['totals'], 'later_files': len(receipt['later_files_not_in_this_snapshot']),
                      'receipt_sha256': digest}))
    return 0 if receipt['status'] == 'PASS' else 3


if __name__ == '__main__':
    raise SystemExit(main())
