"""R39: review sheets of fit units, and the binding of bilingual verdicts into a reviewed manifest.

  python -I -B scripts/r39_specialization/review.py sheet --purpose teacher_source --queue DIR --out PREFIX
                                                      [--per-direction 32] [--skip MANIFEST ...]
  python -I -B scripts/r39_specialization/review.py bind --purpose teacher_source --queue DIR --units PREFIX.units.json
                                                      --verdicts FILE [FILE ...] [--adjudication FILE] --out FILE

No verdict is made here. A sheet shows the raw fit rows of the units to review; the verdicts are written by
reviewers, one JSON object a unit (key, decision, checks, evidence, reviewer), and are bound as they are:
every accepting verdict must hold every check the purpose requires. Where verdicts disagree the unit stays
out of the manifest unless an adjudication decides it. admission.py checks the manifest that comes out.
Raw text stays on the host that holds the data; a sheet is written for the reviewers and is not committed.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for directory in (HERE, HERE.parents[1]):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
import admission  # noqa: E402
import common  # noqa: E402

SHORT = 12


def queue(path, purpose):
    value = common.read_json(path)
    if value.get('purpose') != purpose or not isinstance(value.get('reviews'), list):
        raise RuntimeError('not a %s queue: %s' % (purpose, path))
    return value


def short(unit):
    return unit['unit_sha256'][:SHORT]


def held(path, purpose):
    """The units a reviewed manifest or a sheet sidecar holds, in the form select() leaves out."""
    value = common.read_json(path)
    if value.get('purpose') != purpose:
        raise RuntimeError('not a %s manifest: %s' % (purpose, path))
    return value['reviews'] if 'reviews' in value else [{'unit': unit} for unit in value['units']]


def shared(counts, total):
    """`total` places over the counts, in proportion, a place at least for each when there are enough places."""
    whole = sum(counts.values())
    if total < len(counts):
        raise RuntimeError('%d places for %d tracks: name fewer strata' % (total, len(counts)))
    places = {k: total * v // whole for k, v in counts.items()}
    left = total - sum(places.values())
    for k in sorted(counts, key=lambda k: (-(total * counts[k] % whole), k))[:left]:
        places[k] += 1
    while min(places.values()) < 1:                       # a small track keeps a place when the rounding drops it
        donor = max(places, key=lambda k: places[k])
        taker = min(places, key=lambda k: places[k])
        places[donor] -= 1
        places[taker] += 1
    return places


def select(reviews, per_direction, skip=()):
    """Units of the queue in its order, `per_direction` a direction (zero takes all), spread over the tracks as the
    queue is, leaving out the units the manifests in `skip` already hold."""
    done = {item['unit']['unit_sha256'] for manifest in skip for item in manifest}
    picked = set()
    for direction in common.DIRECTIONS:
        available = [n for n, item in enumerate(reviews)
                     if item['unit']['members'][0]['direction'] == direction and item['unit']['unit_sha256'] not in done]
        if not per_direction:
            picked.update(available)
            continue
        by_track = {}
        for n in available:
            by_track.setdefault(reviews[n]['unit']['members'][0]['track'], []).append(n)
        if per_direction > len(available):
            raise RuntimeError('insufficient unreviewed units in %s: %d of %d' % (direction, len(available), per_direction))
        for track, places in shared({t: len(v) for t, v in by_track.items()}, per_direction).items():
            picked.update(by_track[track][:places])
    return [reviews[n] for n in sorted(picked)]


def block(unit, rows, purpose, index):
    members = unit['members']
    head = '[%03d] %s | %s | %s | key %s' % (index, purpose, members[0]['direction'], members[0]['track'], short(unit))
    if purpose == 'loop':
        head += ' | two variants: judge the pair as a whole'
    lines = ['=' * 100, head]
    for n, member in enumerate(members, 1):
        row = rows[member['id']]
        label = '' if purpose != 'loop' else 'VARIANT %d ' % n
        lines += ['  %sSOURCE: %s' % (label, row['source']), '  %sREF   : %s' % (label, row['target'])]
    return '\n'.join(lines)


def sheet(purpose, queue_dir, data_root, prefix, per_direction, skip_paths):
    document = queue(Path(queue_dir) / (purpose + '.json'), purpose)
    rows, digest = admission.snapshot(data_root)
    if document['snapshot_sha256'] != digest:
        raise RuntimeError('the queue was prepared over another snapshot')
    rows = {row['id']: row for row in rows}                       # the raw fit rows, by id, for the sheet only
    skip = [held(p, purpose) for p in skip_paths]
    chosen = select(document['reviews'], per_direction, skip)
    if not chosen:
        raise RuntimeError('nothing to review')
    text = '\n'.join(block(item['unit'], rows, purpose, n) for n, item in enumerate(chosen)) + '\n'
    with Path(str(prefix) + '.txt').open('x', encoding='utf-8') as handle:
        handle.write(text)
    side = {'purpose': purpose, 'snapshot_sha256': digest, 'queue': str(Path(queue_dir) / (purpose + '.json')),
            'queue_sha256': common.sha256_file(Path(queue_dir) / (purpose + '.json')),
            'skipped_manifests': [str(p) for p in skip_paths],
            'units': [item['unit'] for item in chosen]}
    counts = {}
    for unit in side['units']:
        key = '%s/%s' % (unit['members'][0]['direction'], unit['members'][0]['track'])
        counts[key] = counts.get(key, 0) + 1
    side['strata'] = counts
    common.write_new(str(prefix) + '.units.json', side)
    return {'sheet': str(prefix) + '.txt', 'units': len(chosen), 'strata': counts}


def verdicts(path):
    """The verdicts of one reviewer: a JSON array, or JSON objects one a line."""
    raw = Path(path).read_bytes().decode('utf-8').strip()
    values = json.loads(raw) if raw.startswith('[') else [json.loads(line) for line in raw.splitlines() if line.strip()]
    out = {}
    for item in values:
        key = item.get('key')
        if not isinstance(key, str) or len(key) != SHORT or key in out:
            raise RuntimeError('a verdict without a key of %d signs, or twice: %s' % (SHORT, path))
        if item.get('decision') not in ('ACCEPT', 'REJECT'):
            raise RuntimeError('a verdict that is neither ACCEPT nor REJECT for %s' % key)
        for field in ('evidence', 'reviewer'):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise RuntimeError('verdict %s has no %s' % (key, field))
        if not isinstance(item.get('checks'), dict):
            raise RuntimeError('verdict %s has no checks' % key)
        out[key] = item
    return out


def decide(items, required, adjudication=None):
    """(decision, checks, evidence, reviewers) over the verdicts of one unit, or None where they disagree. An
    acceptance holds every check the purpose requires; an adjudication decides a unit that is disputed."""
    def valid(value):
        return value['decision'] == 'ACCEPT' and all(value['checks'].get(name) is True for name in required)

    every = list(items) + ([adjudication] if adjudication else [])
    if adjudication is not None:
        chosen = [adjudication]
    else:
        accepted = [v for v in items if valid(v)]
        if len(accepted) != len(items) and accepted:
            return None
        chosen = items
    reviewers = '; '.join(dict.fromkeys(v['reviewer'].strip() for v in every))
    evidence = ' | '.join(dict.fromkeys(v['evidence'].strip() for v in every))
    checks = {name: all(v['checks'].get(name) is True for v in chosen) for name in required}
    return ('ACCEPT' if all(valid(v) for v in chosen) else 'REJECT'), checks, evidence, reviewers


def bind(purpose, queue_dir, data_root, units_files, verdict_paths, adjudication_path, out):
    document = queue(Path(queue_dir) / (purpose + '.json'), purpose)
    queue_sha = common.sha256_file(Path(queue_dir) / (purpose + '.json'))
    units_files = [units_files] if not isinstance(units_files, (list, tuple)) else list(units_files)
    sides = [common.read_json(path) for path in units_files]
    for side in sides:
        if side['purpose'] != purpose or side['queue_sha256'] != queue_sha:
            raise RuntimeError('the units were drawn from another queue')
    units = [unit for side in sides for unit in side['units']]
    if len({short(unit) for unit in units}) != len(units):
        raise RuntimeError('a unit is on two sheets')
    rows, digest = admission.snapshot(data_root)
    votes, keys = {}, {short(u) for u in units}
    for path in verdict_paths:
        for key, value in verdicts(path).items():
            if key not in keys:
                raise RuntimeError('a verdict for a unit outside the sheet: %s' % key)
            votes.setdefault(key, []).append(value)
    adjudications = verdicts(adjudication_path) if adjudication_path else {}
    if set(adjudications) - set(votes):
        raise RuntimeError('an adjudication names a unit without verdicts')
    reviews, left, disputes = [], [], []
    for unit in units:
        items = votes.get(short(unit), [])
        if not items:
            left.append(short(unit))
            continue
        outcome = decide(items, admission.required(purpose), adjudications.get(short(unit)))
        if outcome is None:
            disputes.append(short(unit))
            continue
        decision, checks, evidence, reviewers = outcome
        reviews.append({'unit': unit, 'decision': decision, 'reviewer': reviewers, 'evidence': evidence,
                        'checks': checks, 'verdicts': len(items), 'adjudicated': short(unit) in adjudications})
    manifest = {'snapshot_sha256': document['snapshot_sha256'], 'purpose': purpose, 'reviews': reviews,
                'source_queue_sha256': queue_sha, 'sheet_units': [str(p) for p in units_files],
                'verdict_files': [str(p) for p in verdict_paths],
                'adjudication_file': str(adjudication_path) if adjudication_path else None,
                'not_reviewed': left, 'disputes_left': disputes}
    found = admission.reviewed(rows, digest, purpose, manifest)
    digest_out = common.write_new(out, manifest)
    return {'out': str(out), 'sha256': digest_out, 'units': len(units), 'admitted_rows': len(found),
            'accepted': sum(r['decision'] == 'ACCEPT' for r in reviews),
            'rejected': sum(r['decision'] == 'REJECT' for r in reviews), 'not_reviewed': left, 'disputes_left': disputes}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    one = commands.add_parser('sheet')
    one.add_argument('--purpose', choices=admission.TRACKS, required=True)
    one.add_argument('--queue', required=True, help='the directory admission.py --prepare wrote')
    one.add_argument('--data-root', type=Path, default=admission.ROOT)
    one.add_argument('--out', required=True, help='prefix: PREFIX.txt is the sheet, PREFIX.units.json its units')
    one.add_argument('--per-direction', type=int, default=0)
    one.add_argument('--skip', action='append', default=[], help='a reviewed manifest whose units are left out')
    two = commands.add_parser('bind')
    two.add_argument('--purpose', choices=admission.TRACKS, required=True)
    two.add_argument('--queue', required=True)
    two.add_argument('--data-root', type=Path, default=admission.ROOT)
    two.add_argument('--units', action='append', required=True, help='the PREFIX.units.json of a sheet; more than one')
    two.add_argument('--verdicts', action='append', required=True)
    two.add_argument('--adjudication')
    two.add_argument('--out', required=True)
    args = parser.parse_args()
    if args.command == 'sheet':
        value = sheet(args.purpose, args.queue, args.data_root, args.out, args.per_direction, args.skip)
    else:
        value = bind(args.purpose, args.queue, args.data_root, args.units, args.verdicts, args.adjudication, args.out)
    print(json.dumps(value, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
