"""R39 fit-only review queue and checked data access. No evaluation data in the queue."""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import common

SFT = ('FT', 'B2', 'B6')
TRACKS = {'sft': SFT, 'teacher_source': SFT, 'loop': ('L', 'B5'), 'index': ('B1', 'E2', 'E3', 'B6')}
CHECKS = ('meaning', 'numbers_units', 'polarity_roles', 'entities', 'completeness', 'naturalness')
ROOT = Path.home() / '.cache/mt-pruning/r39-r1-data'


def snapshot(data_root):
    path = Path(data_root) / 'd03-v2' / 'rows.jsonl'
    digest = common.sha256_file(path)
    receipt = common.read_json(common.RESULTS / 'D03' / 'receipt.json')
    if (receipt['status'] != 'PASS' and not receipt.get('structure_passed')) or digest != receipt['snapshot']['rows.jsonl']['sha256']:
        raise RuntimeError('D03 snapshot mismatch')
    return common.read_jsonl(path), digest


def eligible(rows, purpose):
    return [r for r in rows if r['state'] == 'IN_DATASET' and r['kind'] == 'pair'
            and r['role'] == 'fit' and r['track'] in TRACKS[purpose]
            and r['direction'] in common.DIRECTIONS and r['source'].strip() and r['target'].strip()]


def units(rows, purpose):
    """Review a Loop family atomically. Quarantine every conflicting exact teacher source."""
    buckets = defaultdict(list)
    for row in eligible(rows, purpose):
        if purpose == 'loop':
            key = row['track'], row['family']
        elif purpose == 'teacher_source':
            key = row['direction'], row['source']
        else:
            key = row['id']
        buckets[key].append(row)
    kept, held = [], []
    for group in buckets.values():
        group.sort(key=lambda r: r['id'])
        if purpose == 'loop':
            a = group[0]
            if (len(group) != 2 or len({r['direction'] for r in group}) != 1
                    or len({r['group'] for r in group}) != 1
                    or any(len({r[f] for r in group}) != 2 for f in ('id', 'source', 'target'))
                    or (a['track'] == 'B5' and {r.get('variant_id') for r in group} != {'A', 'B'})):
                held.extend(group)
                continue
        if purpose == 'teacher_source' and len(group) != 1:
            held.extend(group)
            continue
        kept.append(group)
    return sorted(kept, key=lambda g: common.sha(g[0]['id'])), held


def identity(group, purpose):
    members = [{k: r[k] for k in ('id', 'family', 'group', 'track', 'direction', 'role')} for r in group]
    return {'purpose': purpose, 'members': members, 'unit_sha256': common.sha(common.canonical(group))}


def required(purpose):
    return CHECKS + {'loop': ('contrast_preserved',), 'index': ('sense_aligned',)}.get(purpose, ())


def reviewed(rows, digest, purpose, document):
    if document.get('snapshot_sha256') != digest or document.get('purpose') != purpose:
        raise RuntimeError('wrong admission snapshot or purpose')
    if not isinstance(document.get('reviews'), list):
        raise RuntimeError('missing reviews')
    known = {common.sha(common.canonical(identity(g, purpose))): g for g in units(rows, purpose)[0]}
    found = []
    for item in document['reviews']:
        key = common.sha(common.canonical(item['unit']))
        if key not in known:
            raise RuntimeError('unrecognized, partial, non-fit or repeated unit')
        group = known.pop(key)
        if item['decision'] == 'REJECT':
            continue
        if (item['decision'] != 'ACCEPT'
                or any(not isinstance(item.get(k), str) or not item[k].strip() for k in ('reviewer', 'evidence'))
                or any(item['checks'].get(k) is not True for k in required(purpose))):
            raise RuntimeError('missing semantic review or unresolved decision')
        found.extend(group)
    if not found:
        raise RuntimeError('empty admitted fit subset')
    return found


def admitted(data_root, purpose):
    rows, digest = snapshot(data_root)
    key = 'R39_' + purpose.upper() + '_REVIEW'
    path, pin = os.getenv(key), os.getenv(key + '_SHA256')
    if not path or not pin:
        raise RuntimeError('missing review and SHA256 for ' + key)
    raw = Path(path).read_bytes()
    if common.sha(raw) != pin:
        raise RuntimeError('review hash mismatch')
    return reviewed(rows, digest, purpose, json.loads(raw)), pin


def prepare(data_root, out):
    rows, digest = snapshot(data_root)
    summary = {'snapshot_sha256': digest, 'status': 'REVIEW_PENDING', 'purposes': {}}
    for purpose in TRACKS:
        groups, held = units(rows, purpose)
        reviews = [{'unit': identity(g, purpose), 'decision': 'PENDING', 'reviewer': '', 'evidence': '',
                    'checks': dict.fromkeys(required(purpose))} for g in groups]
        queue = {'snapshot_sha256': digest, 'purpose': purpose, 'reviews': reviews}
        sha = common.write_new(out / (purpose + '.json'), queue)
        summary['purposes'][purpose] = {
            'queue_sha256': sha, 'units': len(groups), 'rows_held': len(held),
            'units_by_direction': dict(Counter(g[0]['direction'] for g in groups)),
            'units_by_track': dict(Counter(g[0]['track'] for g in groups))}
    common.write_new(out / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', type=Path)
    action.add_argument('--check', choices=TRACKS)
    args = parser.parse_args()
    if args.prepare:
        args.prepare.mkdir(mode=0o700, parents=True, exist_ok=False)
        print(json.dumps(prepare(args.data_root, args.prepare), sort_keys=True))
    else:
        rows, digest = admitted(args.data_root, args.check)
        print(json.dumps({'purpose': args.check, 'rows': len(rows), 'review_sha256': digest,
                          'by_direction': dict(Counter(r['direction'] for r in rows))}))


if __name__ == '__main__':
    main()
