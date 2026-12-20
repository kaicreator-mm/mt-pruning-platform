"""D01: recover the historical data that inventory.json names. CPU, standard library and rclone.

  python3 -I -B scripts/r39_specialization/d01_recover.py --data-root DIR [--out NAME] [--no-drive]

DATA_ROOT/raw/<track>/ holds what was copied from the Drive directories of the inventory (each
directory read by its id). Three things are established for every file and the receipt says which
one it had. Identity: the bytes are the bytes the inventory hashed (sha256; the Drive id of the
file is compared with the id the inventory lists). Structure: every row is an object with the keys
of its track, record ids are unique, the manifest of a batch agrees with its shards. Reviews: the
three review folders are patch chains over record, example, case and variant ids, applied in order
v2, v3, v3.1, a later patch superseding the earlier one by id.

Then the mechanical checks of common.py run on every translation pair and every record gets one
state: QUALIFIED_CANDIDATE, ISOLATED_UNCERTAIN, ISOLATED_MECHANICAL_REVIEW or FAILED. Fidelity is
not decided here. A qualified candidate is structurally sound and carries no recorded doubt; the
reviews themselves are generated and claim no training admission. E4 contributes a dictionary of
the entities whose Chinese name is verified, nothing else.

Raw text stays in DATA_ROOT (the effective records are written once under DATA_ROOT/d01/); the
receipt holds hashes and counts. No folder outside the nine directories of the inventory is read.
"""
import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common  # noqa: E402

NODE = 'D01'
OPERATOR = {'actor_role': 'builder', 'operator_kind': 'other', 'operator_id': 'zcode:builder-i152',
            'session_ref': 'zcode-local-sess-f8835396-20261220', 'transport_actor': 'kaicreator-mm', 'task': '#152'}
INVENTORY_BLOB = 'cfe5527b563e283c19cd02e5cf715285dce3976c'
REVIEW_TRACKS = ('review-v2', 'review-v3', 'review-v3.1')
STATES = ('QUALIFIED_CANDIDATE', 'ISOLATED_UNCERTAIN', 'ISOLATED_MECHANICAL_REVIEW', 'GATING_CASE_WITHOUT_TARGET', 'FAILED')
REQUIRED = {
    'FT': ('record_id', 'lineage_group_id', 'direction', 'source_text', 'target_text', 'self_check'),
    'E1': ('record_id', 'lineage_group_id', 'text', 'self_check'),
    'E2': ('record_id', 'lineage_group_id', 'direction', 'examples', 'self_check'),
    'E3': ('record_id', 'lineage_group_id', 'direction', 'cases', 'self_check'),
    'L': ('record_id', 'lineage_group_id', 'direction', 'variants', 'self_check'),
}
PART_KEY = {'E2': 'examples', 'E3': 'cases', 'L': 'variants'}
PART_ID = {'E2': 'example_id', 'E3': 'case_id', 'L': 'variant_id'}
PART_REQUIRED = ('source_text', 'target_text')
CASE_LABEL = ('expected_action', 'expected_sense_id', 'negative_sense_ids', 'visibility_phase',
              'source_or_target_prefix', 'query_span')
# the entity files of the seven logical batches, as the inventory names them; a later aligned
# copy of a batch keeps its verified names, so the inventory-verified file is the one read
ENTITY_FILES = ('entities-001-revised.jsonl', 'entities-002.jsonl', 'entities-003.jsonl', 'entities-004.jsonl',
                'entities-005.jsonl', 'entities-006.jsonl', 'entities-007.jsonl')
NOT_READ = [
    'ALT reference candidates (Drive Distillation/alt-direct-reference-candidates-v1): excluded by the Owner decision',
    'multi-teacher Wave01 folders and the R7 archive: K01 and D03 read them under their own roles',
    'PILOT200 shards: not in the inventory, only its review manifest id',
    'holdout, F01, #13 FINAL_NEW, protected native200, historical evaluation text: protected',
    'Gemini Wave01 supplement: D02',
]


# ---- identity ---------------------------------------------------------------------------------------------------

def hash_directory(directory):
    """sha256, bytes and row count of every file of one directory."""
    out = {}
    for path in sorted(Path(directory).iterdir()):
        if not path.is_file():
            continue
        row = {'sha256': common.sha256_file(path), 'bytes': path.stat().st_size, 'path': str(path)}
        if path.suffix == '.jsonl':
            rows, errors = 0, 0
            for line in path.read_bytes().decode('utf-8', errors='replace').split('\n'):
                if not line.strip():
                    continue
                try:
                    errors += json.loads(line).__class__ is not dict
                    rows += 1
                except ValueError:
                    errors += 1
            row.update(rows=rows, parse_errors=errors)
        out[path.name] = row
    return out


def drive_index(directories):
    """Name, id and size of every file of the Drive directories, read with rclone; None when it cannot."""
    index = {}
    for track, folder in sorted(directories.items()):
        run = subprocess.run(['rclone', 'lsjson', 'gdrive,root_folder_id=%s:' % folder, '--files-only', '--no-mimetype'],
                             capture_output=True, text=True, encoding='utf-8', timeout=300)
        if run.returncode != 0:
            return None, '%s: %s' % (track, run.stderr.strip()[-200:])
        entries = json.loads(run.stdout)
        index[track] = {'files': {e['Name']: {'id': e['ID'], 'bytes': e['Size']} for e in entries},
                        'by_id': {e['ID']: e['Name'] for e in entries}}
    return index, None


def verify_entry(entry, hashed, drive):
    """How one file of the inventory was identified, from the hashed files of its directory."""
    name, expected = entry['name'], entry['sha256']
    row = {'name': name, 'inventory_status': entry['status'], 'sha256': expected, 'status': None,
           'expected_bytes': entry['expected_bytes'], 'expected_rows': entry.get('expected_rows')}
    local = hashed.get(name)
    found = None
    if local and local['sha256'] == expected:
        found, row['status'] = local, 'VERIFIED'
    else:
        others = sorted(n for n, h in hashed.items() if h['sha256'] == expected)
        if others:
            # the inventory hashed this content under a logical name; the Drive holds it under another
            found, row['status'] = hashed[others[0]], 'VERIFIED_UNDER_ANOTHER_NAME'
        elif name.endswith('.jsonl'):
            stem = name[:-len('.jsonl')]
            parts = sorted(n for n in hashed if n.startswith(stem + '-part') and n.endswith('.jsonl'))
            if parts:
                joined = b''.join(Path(hashed[p]['path']).read_bytes() for p in parts)
                if common.sha(joined) == expected:
                    row.update(status='RECONSTRUCTED_FROM_SPLIT_PARTS', parts=parts,
                               bytes=sum(hashed[p]['bytes'] for p in parts))
    if row['status'] == 'VERIFIED_UNDER_ANOTHER_NAME':
        row['actual_name'] = next(n for n, h in hashed.items() if h is found)
    if row['status'] in ('VERIFIED', 'VERIFIED_UNDER_ANOTHER_NAME'):
        row.update(bytes=found['bytes'], rows=found.get('rows'), parse_errors=found.get('parse_errors'))
        if drive:
            actual = drive['files'].get(row.get('actual_name', name))
            row['drive_id'] = actual['id'] if actual else None
            listed = entry.get('drive_ids') or []
            row['inventory_id_names_this_file'] = (drive['by_id'].get(listed[0]) == row.get('actual_name', name)) if listed else None
    elif row['status'] is None:
        # the name is on the disk with other bytes, or not there at all
        if local:
            row.update(status='MISMATCH', bytes=local['bytes'], actual_sha256=local['sha256'])
        else:
            row['status'] = 'MISSING'
    row['bytes_agree'] = row.get('bytes') == entry['expected_bytes']
    row['rows_agree'] = entry.get('expected_rows') in (None, row.get('rows'))
    return row


IDENTITY_OK = ('VERIFIED', 'VERIFIED_UNDER_ANOTHER_NAME', 'RECONSTRUCTED_FROM_SPLIT_PARTS')


def manifest_check(batch, hashed, files):
    """The manifest of a batch against the inventory and against the shards as they were verified.

    FT-006 names its shards `parts` with `filename` and `record_count`; the other batches name them
    `files` with `name` and `rows`.
    """
    name = batch.get('manifest')
    row = {'manifest': name, 'manifest_id': batch.get('manifest_id')}
    local = hashed.get(name)
    if not local or not local['path'].endswith('.json'):
        return dict(row, status='MISSING')
    manifest = common.read_json(local['path'])
    listed = {f['name']: f for f in manifest.get('files') or [] if isinstance(f, dict) and f.get('name')}
    listed.update({f['filename']: dict(f, name=f['filename'], rows=f.get('record_count'))
                   for f in manifest.get('parts') or [] if isinstance(f, dict) and f.get('filename')})
    agreed = [n for n, f in listed.items() if n in files and files[n]['status'] in IDENTITY_OK
              and f.get('sha256') == files[n]['sha256']
              and f.get('rows', files[n].get('rows')) == files[n].get('rows')]
    records = manifest.get('actual_records', manifest.get('total_records'))
    row.update(status='READ', sha256=local['sha256'], files_listed=len(listed), files_agreeing=len(agreed),
               completion_status=manifest.get('completion_status'),
               training_admission_claimed=manifest.get('training_admission_claimed'))
    if records is not None:
        row['actual_records'] = records
        row['records_agree'] = records == batch.get('records')
        row['direction_counts_agree'] = manifest.get('direction_counts') == batch.get('direction_counts')
        row['uncertain_count_agrees'] = manifest.get('uncertain_count') == batch.get('uncertain_count')
    return row


# ---- records and items -----------------------------------------------------------------------------------------

def read_rows(path):
    """The objects of a JSONL file; a line that is not an object is counted and left out."""
    rows, errors = [], 0
    for line in Path(path).read_bytes().decode('utf-8', errors='replace').split('\n'):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            errors += 1
            continue
        if isinstance(row, dict):
            rows.append(row)
        else:
            errors += 1
    return rows, errors


def flatten(track, records):
    """Every record of a track as the items a later node addresses by id; records missing keys are reported."""
    items, problems = [], []
    for record in records:
        missing = [k for k in REQUIRED[track] if k not in record]
        if missing:
            problems.append({'id': record.get('record_id'), 'problem': 'missing ' + ','.join(missing)})
            continue
        base = {'track': track, 'parent': record['record_id'], 'group': record['lineage_group_id'],
                'self_check': record.get('self_check'), 'quality_flags': record.get('quality_flags') or []}
        if track in ('FT', 'E1'):
            if track == 'FT':
                items.append(dict(base, id=record['record_id'], direction=record['direction'],
                                  source=record['source_text'], target=record['target_text'],
                                  category=record.get('category'), invariants=record.get('semantic_invariants'),
                                  ambiguity_note=record.get('ambiguity_note', '')))
            else:
                items.append(dict(base, id=record['record_id'], text=record['text'], lang=record.get('lang'),
                                  spans=record.get('candidate_spans') or []))
            continue
        for part in record[PART_KEY[track]] or []:
            missing = [k for k in (PART_ID[track],) + PART_REQUIRED if k not in part]
            if missing:
                problems.append({'id': record['record_id'], 'problem': 'a %s misses %s' % (PART_KEY[track], ','.join(missing))})
                continue
            item = dict(base, id=part[PART_ID[track]], direction=record['direction'],
                        source=part['source_text'], target=part['target_text'],
                        invariants=part.get('semantic_invariants'))
            if track == 'E2':
                item.update(source_span=part.get('source_span'), target_span=part.get('target_span'),
                            sense_id=record.get('sense_id'), source_lexeme=record.get('source_lexeme'),
                            target_equivalents=record.get('target_equivalents'),
                            confusable_senses=record.get('confusable_senses'))
            elif track == 'E3':
                item.update(surface_form=record.get('surface_form'), label={k: part.get(k) for k in CASE_LABEL})
            else:
                item.update(category=record.get('category'), contrast_type=record.get('contrast_type'),
                            changed_factors=record.get('changed_factors'))
            items.append(item)
    return items, problems


def load_reviews(raw):
    v2, v3, v31 = (raw / t for t in REVIEW_TRACKS)
    read = common.read_jsonl
    keyed = lambda rows, key: {r[key]: r for r in rows}      # noqa: E731
    pair_key = lambda rows: {(r['track'], r['item_id']): r for r in rows}   # noqa: E731
    return {
        'v2_language': pair_key(read(v2 / 'language-corrections.jsonl')),
        'v2_lineage': keyed(read(v2 / 'lineage-relations.jsonl'), 'relation_id'),
        'v2_e3': keyed(read(v2 / 'e3-label-corrections.jsonl'), 'correction_id'),
        'v3_language': pair_key(read(v3 / 'language-patches.jsonl')),
        'v3_lineage': keyed(read(v3 / 'lineage-resolution.jsonl'), 'resolution_id'),
        'v3_canonical': {(r['track'], r.get('example_id') or r.get('case_id')): r
                         for r in read(v3 / 'canonical-sense-refinements.jsonl')},
        'v3_e3_patches': keyed(read(v3 / 'e3-case-patches.jsonl'), 'case_id'),
        'v3_e3_disposition': keyed(read(v3 / 'e3-case-disposition.jsonl'), 'case_id'),
        'v31_e3_patches': keyed(read(v31 / 'prefix-case-patches.jsonl'), 'case_id'),
        'v31_controls': read(v31 / 'prefix-abstain-controls.jsonl'),
    }


def member_ids(relation):
    """The item ids a lineage relation or resolution names, whichever key they carry."""
    ids = []
    rows = list(relation.get('members') or []) + list(relation.get('original_lineage_history') or [])
    for row in rows:
        if isinstance(row, dict):
            ids += [str(row[k]) for k in ('item_id', 'example_id', 'variant_id', 'case_id', 'record_id') if row.get(k)]
    if relation.get('replacement_target_item_id'):
        ids.append(str(relation['replacement_target_item_id']))
    return sorted(set(ids))


def unified_groups(reviews):
    """Unified lineage groups over the v2 relations and the v3 resolutions: item id -> unified group id."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x

    named = {}
    for relation in list(reviews['v2_lineage'].values()) + list(reviews['v3_lineage'].values()):
        ids = member_ids(relation)
        group = relation.get('unified_lineage_group_id')
        if not ids or not group:
            continue
        root = find(ids[0])
        for other in ids[1:]:
            parent[find(other)] = root
        named[root] = group
    return {item: named[find(item)] for item in list(parent) if find(item) in named}


def resolve(items, reviews):
    """Apply the review chains to the items; every item records the chain that produced it."""
    groups = unified_groups(reviews)
    for item in items:
        item['chain'] = []
        item['effective_self_check'] = item.get('self_check')
        if item['id'] in groups:
            item['unified_group'] = groups[item['id']]
        key = (item['track'], item['id'])
        # an L correction is written against the record (its id is the parent of both variants)
        correction = reviews['v2_language'].get(key)
        if not correction and item['track'] == 'L':
            correction = reviews['v2_language'].get((item['track'], item['parent']))
        if correction:
            item['chain'].append(correction['correction_id'])
            item['source'] = correction.get('corrected_source_text') or item.get('source')
            item['target'] = correction.get('corrected_target_text') or item.get('target')
            if item['track'] == 'E2':
                item['source_span'] = correction.get('source_span', item.get('source_span'))
                item['target_span'] = correction.get('target_span', item.get('target_span'))
            if item['track'] == 'L':
                item['contrast_type'] = correction.get('corrected_contrast_type', item.get('contrast_type'))
                item['changed_factors'] = correction.get('corrected_changed_factors', item.get('changed_factors'))
            if correction.get('recommended_self_check'):
                item['effective_self_check'] = correction['recommended_self_check']
            item['review_verdict'] = correction.get('review_verdict')
        patch = reviews['v3_language'].get(key)
        if patch and patch.get('review_verdict') != 'SUPERSEDED_BY_E3_ATOMIC_PATCH':
            item['chain'].append(patch['patch_id'])
            item['review_verdict'] = patch.get('review_verdict')
            after = patch.get('after_object')
            if patch.get('review_verdict') == 'REVISED' and isinstance(after, dict):
                for field in ('source_text', 'target_text', 'source_span', 'target_span', 'semantic_invariants'):
                    if field in after:
                        item[{'source_text': 'source', 'target_text': 'target',
                              'semantic_invariants': 'invariants'}.get(field, field)] = after[field]
            if patch.get('review_verdict') == 'RETAIN_UNCERTAIN':
                item['effective_self_check'] = 'UNCERTAIN'
        canonical = reviews['v3_canonical'].get(key)
        if canonical:
            item['canonical_sense'] = {'id': canonical.get('assigned_canonical_sense_id'),
                                       'mapping_status': canonical.get('mapping_status')}
        if item['track'] == 'E3':
            disposition = reviews['v3_e3_disposition'].get(item['id'])
            for stage in ('v3_e3_patches', 'v31_e3_patches'):
                case_patch = reviews[stage].get(item['id'])
                if case_patch and isinstance(case_patch.get('after_case'), dict):
                    item['chain'].append(case_patch['patch_id'])
                    item['label'].update({k: case_patch['after_case'].get(k) for k in item['label']})
            if disposition:
                item['disposition'] = disposition.get('disposition_status')
                item['label_agrees_with_disposition'] = (
                    item['label'].get('expected_action') == disposition.get('final_expected_action')
                    and item['label'].get('expected_sense_id') == disposition.get('final_expected_sense_id'))
    # lineage replacement: the object of the named item becomes the replacement, the id is kept
    for resolution in reviews['v3_lineage'].values():
        if resolution.get('final_decision') != 'REPLACE_AND_PRESERVE_LINEAGE_HISTORY':
            continue
        target, replacement = resolution.get('replacement_target_item_id'), resolution.get('final_replacement_object')
        if not isinstance(replacement, dict):
            continue
        for item in items:
            if item['id'] == target:
                item['source'] = replacement.get('source_text', item.get('source'))
                item['target'] = replacement.get('target_text', item.get('target'))
                item['invariants'] = replacement.get('semantic_invariants', item.get('invariants'))
                item['chain'].append(resolution['resolution_id'])
                item['replaced_by_lineage_resolution'] = True
    return items


def classify(item):
    """One state per item from its checks and its effective self_check.

    An E3 case without a target is a gating case by design (REJECT and ABSTAIN carry no translation,
    and 20 ACCEPT cases carry none): it is counted as what it is, not as a failed pair.
    """
    if item.get('direction') not in common.DIRECTIONS:
        return 'FAILED', ['direction_not_zh_my_or_my_zh'], []
    if item['track'] == 'E3' and not (item.get('target') or '').strip():
        accept = item['label'].get('expected_action') == 'ACCEPT'
        return 'GATING_CASE_WITHOUT_TARGET', [], ['accept_without_target'] if accept else []
    fails, flags = common.pair_checks(item.get('source') or '', item.get('target') or '', item['direction'])
    other_script = 'han_on_myanmar_side' if item['direction'] == 'zh-my' else 'myanmar_letters_on_zh_side'
    if fails:
        return 'FAILED', fails, flags
    if item['effective_self_check'] != 'PASS':
        return 'ISOLATED_UNCERTAIN', fails, flags
    if 'digit_multiset_differs' in flags or other_script in flags:
        return 'ISOLATED_MECHANICAL_REVIEW', fails, flags
    return 'QUALIFIED_CANDIDATE', fails, flags


def check_doc(item):
    """An E1 document: Burmese, not empty, and how many of its candidate spans occur in the text."""
    problems = []
    if item.get('lang') != 'my':
        problems.append('not_marked_burmese')
    if not (item.get('text') or '').strip():
        problems.append('empty_text')
    elif not common.MYANMAR.search(item['text']):
        problems.append('no_myanmar')
    if common.control_or_space_problem(item.get('text') or ''):
        problems.append('whitespace_or_control')
    spans = [s.get('span') if isinstance(s, dict) else s for s in item.get('spans') or []]
    found = sum(1 for s in spans if s and s in (item.get('text') or ''))
    return problems, {'spans': len(spans), 'spans_in_text': found,
                      'zawgyi_marker': common.zawgyi_marker(item.get('text') or '')}


def dictionary(raw, first_ok):
    """The entities whose Chinese name is verified, from the inventory-verified entity files."""
    rows, per_file = [], {}
    for name in ENTITY_FILES:
        verified = first_ok.get(('E4', name))
        if not verified or verified['status'] not in IDENTITY_OK:
            per_file[name] = 'NOT_VERIFIED:' + verified['status'] if verified else 'NOT_IN_INVENTORY'
            continue
        count = 0
        for record in read_rows(raw / 'E4' / verified.get('actual_name', name))[0]:
            if record.get('zh_verified') is True:
                rows.append({k: record.get(k) for k in ('entity_id', 'my_name', 'zh_name', 'en_name', 'zh_name_status',
                                                         'zh_name_type', 'lineage_group_id', 'category')})
                count += 1
        per_file[name] = count
    ids = Counter(r['entity_id'] for r in rows)
    return rows, {'per_file': per_file, 'rows': len(rows), 'unique_entity_ids': len(ids),
                  'duplicate_entity_ids': sorted(k for k, v in ids.items() if v > 1),
                  'without_zh_name': sum(1 for r in rows if not r['zh_name']),
                  'without_my_name': sum(1 for r in rows if not r['my_name'])}


def write_jsonl_new(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = b''.join(common.canonical(row) + b'\n' for row in rows)
    with path.open('xb') as handle:
        handle.write(data)
    return common.sha(data), len(rows)


# ---- the node ---------------------------------------------------------------------------------------------------

def run(data_root, out_name, with_drive, snapshot_name='d01'):
    raw, out = Path(data_root) / 'raw', Path(data_root) / snapshot_name
    inventory = common.read_json(common.INVENTORY)
    hashed = {track: hash_directory(raw / track) for track in inventory['directories']}
    drive, drive_error = (drive_index(inventory['directories']) if with_drive else (None, 'not requested'))
    files, by_name, manifests, batches = [], defaultdict(list), {}, {}
    # a file name can be listed twice (E4-005 as it was and as it was fixed): every listing is verified
    # and reported on its own; a lookup by name takes the first listing whose identity was established
    for batch in inventory['batches']:
        track, key = batch['track'], '%s (%s)' % (batch['batch'], batch.get('manifest'))
        dir_drive = drive[track] if drive else None
        rows = {}
        for entry in batch['files']:
            row = verify_entry(entry, hashed[track], dir_drive)
            row.update(track=track, batch=batch['batch'], manifest=batch.get('manifest'))
            rows[entry['name']] = row
            files.append(row)
            by_name[(track, entry['name'])].append(row)
        manifests[key] = manifest_check(batch, hashed[track], rows)
        batches[key] = {'track': track, 'role': batch.get('role'), 'inventory_records': batch.get('records'),
                        'files': len(rows), 'identity': dict(Counter(r['status'] for r in rows.values()))}
    first_ok = {key: next((r for r in rows if r['status'] in IDENTITY_OK), rows[0]) for key, rows in by_name.items()}
    identity = dict(Counter(r['status'] for r in files))
    not_ok = sorted(set('%s/%s' % (r['track'], r['name']) for r in files if r['status'] not in IDENTITY_OK))

    records, schema = {}, {}
    for track in ('FT', 'E1', 'E2', 'E3', 'L'):
        rows, problems = [], []
        for (name_track, name), listings in sorted(by_name.items()):
            row = first_ok[(name_track, name)]
            if name_track != track or not name.endswith('.jsonl') or row['status'] not in IDENTITY_OK:
                continue
            loaded, errors = read_rows(raw / track / row.get('actual_name', name))
            if errors:
                problems.append({'file': name, 'problem': '%d lines are not JSON objects' % errors})
            for record in loaded:
                record['_source_file'] = name
                rows.append(record)
        ids = Counter(r.get('record_id') for r in rows)
        problems += [{'id': k, 'problem': 'record_id appears %d times' % v} for k, v in ids.items() if v > 1]
        records[track] = rows
        schema[track] = {'records': len(rows), 'duplicate_record_ids': sum(1 for v in ids.values() if v > 1)}
    reviews = load_reviews(raw)
    items = {}
    for track in ('FT', 'E2', 'E3', 'L', 'E1'):
        flattened, problems = flatten(track, records[track])
        items[track] = flattened
        schema[track].update(items=len(flattened), schema_problem_count=len(problems), schema_problems=problems[:20])
        if track != 'E1':
            resolve(flattened, reviews)
    states, flags = {}, {}
    for track in ('FT', 'E2', 'E3', 'L'):
        for item in items[track]:
            item['state'], item['fails'], item['flags'] = classify(item)
            item.pop('_source_file', None)
        by_state = defaultdict(lambda: Counter())
        flag_count = Counter()
        for item in items[track]:
            by_state[item['state']][item['direction']] += 1
            flag_count.update(f for f in item['flags'])
            flag_count.update('fail:' + f for f in item['fails'])
        states[track] = {s: dict(by_state[s]) for s in STATES}
        flags[track] = dict(sorted(flag_count.items()))
    doc_problems, doc_stats = Counter(), Counter()
    for item in items['E1']:
        problems, facts = check_doc(item)
        doc_problems.update(problems)
        doc_stats.update(facts)
        item['state'] = 'QUALIFIED_CANDIDATE' if not problems else 'FAILED'
    entities, entity_facts = dictionary(raw, first_ok)

    # the effective records, written once, raw text included: they stay on this host
    outputs = {}
    for track in ('FT', 'E2', 'E3', 'L'):
        digest, count = write_jsonl_new(out / ('items-%s.jsonl' % track), items[track])
        outputs['items-%s.jsonl' % track] = {'sha256': digest, 'rows': count}
    digest, count = write_jsonl_new(out / 'docs-E1.jsonl', items['E1'])
    outputs['docs-E1.jsonl'] = {'sha256': digest, 'rows': count}
    digest, count = write_jsonl_new(out / 'dictionary-E4.jsonl', entities)
    outputs['dictionary-E4.jsonl'] = {'sha256': digest, 'rows': count}
    groups = unified_groups(reviews)
    digest, count = write_jsonl_new(out / 'lineage.jsonl', [
        {'unified_group': g, 'members': sorted(i for i in groups if groups[i] == g)} for g in sorted(set(groups.values()))])
    outputs['lineage.jsonl'] = {'sha256': digest, 'rows': count}

    trainable = {t: states[t]['QUALIFIED_CANDIDATE'] for t in ('FT', 'E2', 'E3', 'L')}
    qualified = sum(sum(v.values()) for v in trainable.values())
    passed = (not not_ok or all(k.startswith('E4/') for k in not_ok)) and qualified > 0 \
        and all(schema[t]['schema_problem_count'] == 0 and schema[t]['duplicate_record_ids'] == 0
                for t in ('FT', 'E1', 'E2', 'E3', 'L'))
    review_counts = {k: len(v) for k, v in reviews.items()}
    label_agrees = Counter(i.get('label_agrees_with_disposition') for i in items['E3'])
    receipt = {
        'node': NODE, 'title': common.node(NODE)['title'], 'status': 'PASS' if passed else 'FAILED_TECHNICAL',
        'recorded_at': common.now(), 'operator': OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(['common.py', 'd01_recover.py']), 'host': common.host_facts(),
        'data_root': str(data_root),
        'inventory': {'path': 'docs/research/r39-data/inventory.json', 'blob': INVENTORY_BLOB,
                      'sha256': common.sha256_file(common.INVENTORY), 'batches': len(inventory['batches']),
                      'files': sum(len(b['files']) for b in inventory['batches']), 'as_of': inventory['as_of']},
        'drive_index': 'READ' if drive else 'NOT_RUN: ' + str(drive_error),
        'identity': {'files': identity, 'listings': len(files), 'not_established': not_ok,
                     'bytes_disagree': sorted(set('%s/%s' % (r['track'], r['name']) for r in files if not r['bytes_agree'])),
                     'rows_disagree': sorted(set('%s/%s' % (r['track'], r['name']) for r in files if not r['rows_agree'])),
                     'parse_errors': sum(r.get('parse_errors') or 0 for r in files),
                     'inventory_id_names_another_file': sorted(set(
                         '%s/%s' % (r['track'], r['name']) for r in files if r.get('inventory_id_names_this_file') is False))},
        'batches': batches, 'manifests': manifests, 'files': files,
        'schema': schema, 'reviews': {'rows': review_counts,
                                      'v3_e3_label_agrees_with_disposition': dict(Counter(
                                          str(v) for v in label_agrees.elements()))},
        'states': states, 'flags': flags,
        'e3_cases': {'by_action_and_target': dict(Counter(
            '%s:%s' % (i['label'].get('expected_action'), 'target' if (i.get('target') or '').strip() else 'no_target')
            for i in items['E3']))},
        'e1_documents': {'state': dict(Counter(i['state'] for i in items['E1'])), 'problems': dict(doc_problems),
                         'spans': dict(doc_stats)},
        'e4_dictionary': entity_facts, 'lineage': {'unified_groups': len(set(groups.values())), 'items': len(groups)},
        'qualified_candidates': dict(trainable, total=qualified),
        'snapshot': outputs,
        'not_read': NOT_READ,
        'meaning': {
            'QUALIFIED_CANDIDATE': 'structurally sound, no recorded doubt, no mechanical fail; fidelity not reviewed',
            'ISOLATED_UNCERTAIN': 'the generator or a review keeps the item uncertain',
            'ISOLATED_MECHANICAL_REVIEW': 'the two sides disagree on digits, or the target carries the script of the '
                                         'the other language; needs a reading before use',
            'GATING_CASE_WITHOUT_TARGET': 'an E3 case that carries a gating label and no translation',
            'FAILED': 'a missing key, a wrong direction, an empty side of a pair, the same text on both sides, '
                      'control characters, or a side without the script of its language',
        },
        'not_proven': [
            'Fidelity of any pair: the reviews are generated and their manifests claim no training admission.',
            'Encoding: the Zawgyi check is a marker on rarely used code points, not a classifier.',
            'The Drive id of a file the inventory lists under a logical name: the content hash settles identity, '
            'the id check is recorded per file.',
        ],
        'scope': 'R39_DENSE_R1_D01_RECOVERY_NOT_TRAINING_ADMISSION',
    }
    digest = common.write_new(common.RESULTS / NODE / out_name, receipt)
    return receipt, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', default='/home/cc/.cache/mt-pruning/r39-r1-data')
    parser.add_argument('--out', default='receipt.json')
    parser.add_argument('--snapshot', default='d01', help='directory under the data root for the effective records')
    parser.add_argument('--no-drive', action='store_true')
    args = parser.parse_args()
    receipt, digest = run(args.data_root, args.out, not args.no_drive, args.snapshot)
    print(json.dumps({'node': NODE, 'status': receipt['status'], 'identity': receipt['identity']['files'],
                      'not_established': receipt['identity']['not_established'],
                      'qualified_candidates': receipt['qualified_candidates'],
                      'receipt_sha256': digest}))
    return 0 if receipt['status'] == 'PASS' else 3


if __name__ == '__main__':
    raise SystemExit(main())
