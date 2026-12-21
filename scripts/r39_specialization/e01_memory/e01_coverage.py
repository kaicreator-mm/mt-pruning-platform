"""E01: the coverage and the disambiguation of a retrieval index built from the bilingual pairs of D03, read
the way R8 N01 read its index. CPU.

  python -I -B scripts/r39_specialization/e01_memory/e01_coverage.py fit  --raw DIR --code-commit SHA
  python -I -B scripts/r39_specialization/e01_memory/e01_coverage.py probe --raw DIR --fit SHA --code-commit SHA
  python -I -B scripts/r39_specialization/e01_memory/e01_coverage.py node

The index: keys of three families (the model tokens of the source under the tokenizer of the 1.8B, one
grapheme cluster, aligned phrases of two to four units), each key with its dominant sense, built from the
fit pairs of D03 on the tracks the plan names (B1, E2, E3, B6); template pieces removed; one grid point
per family and direction frozen on the cal rows and committed before any dev_probe row is read (fit.json).
The reading on dev_probe, once: coverage of the source units and sense accuracy against an unrelated
source, under the gates and the family bootstrap of R8 N01 (the 5 percent coverage line among them).

Two readings are this node's own: the same table with its senses passed along among the keys (memory that
cannot be right by content), and the pairs of B3, the disambiguation track, read against the frozen table
for conflict rejection: how many of the matches are keys with a second supported sense, and how often
each kind hits. B3 is not in the index.

Raw keys and phrases stay on the V100; the results hold counts and hashes.
"""
import argparse
import hashlib
import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
SCRIPTS = NODES.parent
REPO = SCRIPTS.parent
for _p in (NODES, NODES / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import admission  # noqa: E402
import common  # noqa: E402
import p01_budget  # noqa: E402

NODE = 'E01'
TRACKS = ('B1', 'E2', 'E3', 'B6')            # the bilingual tracks the plan names for the index
DISAMBIGUATION = 'B3'                        # read apart: pairs made to tell senses apart
GROUPS = ('fit', 'cal', 'dev_probe')
DATA_ROOT = '/home/cc/.cache/mt-pruning/r39-r1-data'
DIRECTIONS = common.DIRECTIONS
R8_CODE = ['scripts/r38_r8/n01/coverage.py', 'scripts/r38_r8/r8_common.py', 'scripts/r38_r7/common.py',
           'scripts/r38_r6_1/grapheme_memory.py']
VERDICT = {'N01_GAIN_VERIFIED': 'E01_GAIN_VERIFIED', 'N01_NO_GAIN_ON_DEV_PROBE': 'E01_NO_GAIN_ON_DEV_PROBE',
           'N01_CLOSED_ON_CAL': 'E01_CLOSED_ON_CAL'}


def r8():
    """The reading of R8 N01, loaded from its file the way its own command loads it. Its common module binds the
    name `common` to the R7 controller, so this round's module of that name steps aside, with its paths, for the
    load and is put back afterwards; what was imported keeps its own references."""
    name = 'r39_e01_r8_coverage'
    if name not in sys.modules:
        mine = sys.modules.pop('common', None)
        mine and sys.modules.__setitem__('r39_specialization_common', mine)
        own = {str(p) for p in (HERE, NODES / 'p01_baseline', NODES)}
        front = [p for p in sys.path if p in own]
        for _p in front:
            sys.path.remove(_p)
        for name_ in ('r38_r8', 'r38_r6_1', 'r38_r6/b01', 'r38_r5/b01', 'r38_r4/l02'):     # the R8 module puts these in front itself
            if str(SCRIPTS / name_) in sys.path:
                sys.path.remove(str(SCRIPTS / name_))
        try:
            spec = importlib.util.spec_from_file_location(name, SCRIPTS / 'r38_r8' / 'n01' / 'coverage.py')
            sys.modules[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(sys.modules[name])
        except Exception:
            sys.modules.pop(name, None)
            raise
        finally:
            if mine is not None:
                sys.modules['common'] = mine
            sys.modules.pop('r39_specialization_common', None)
            for _p in reversed(front):
                sys.path.insert(0, _p)
    return sys.modules[name]


def dense():
    """The reading of R8 with the tokenizer of the 1.8B from the HF weights P01 verified."""
    import transformers

    class Dense(r8().Pinned):
        def __init__(self):
            if str(REPO) not in sys.path:
                sys.path.insert(0, str(REPO))
            from mtpruning.corpus import build_prompt
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(p01_budget.HF['hy-mt3-1.8b'], local_files_only=True,
                                                                        trust_remote_code=False)
            self.build_prompt = build_prompt
            self._tokens = {}

    return Dense()


def d03_rows(data_root=DATA_ROOT):
    """The rows of D03, checked against the hash its receipt recorded."""
    path = Path(data_root) / 'd03-v2' / 'rows.jsonl'
    if common.sha256_file(path) != common.read_json(common.RESULTS / 'D03' / 'receipt.json')['snapshot']['rows.jsonl']['sha256']:
        raise RuntimeError('the rows of D03 are not the ones its receipt hashed')
    return common.read_jsonl(path), common.sha256_file(path)


def form(row):
    """A D03 pair in the row form the reading of R8 uses; the record key is the track and the id of the row."""
    return {'token_record_sha256': common.sha(('%s|%s' % (row['track'], row['id'])).encode('utf-8')),
            'direction': row['direction'], 'source': row['source'], 'target': row['target'],
            'semantic_family_id': row['family'], 'track': row['track']}


def groups(rows):
    """The pairs of the index tracks by role, and the digest of the assignment that fit.json freezes; the
    disambiguation pairs apart."""
    out = {group: [] for group in GROUPS}
    for row in rows:
        if row['kind'] == 'pair' and row['track'] in TRACKS and row['role'] in out:
            out[row['role']].append(form(row))
    assignment = {r['token_record_sha256']: group for group, found in out.items() for r in found}
    apart = [form(row) for row in rows if row['kind'] == 'pair' and row['track'] == DISAMBIGUATION]
    return out, common.sha(common.canonical(assignment)), apart


def fit(raw, split, digest, rows_sha, code_commit, tokenizer_sha, segment):
    """The indexes of each direction from the fit rows and one frozen grid point per family on the cal rows.
    No dev_probe row is read here."""
    module = r8()
    raw = Path(raw)
    raw.mkdir(mode=0o700, parents=False, exist_ok=False)
    report = {'schema': 'R39-DENSE-R1-E01-INDEX-v1', 'node': NODE, 'written_at_utc': module.stamp(),
              'code_commit': code_commit, 'rows_sha256': rows_sha, 'splits_sha256': digest,
              'registration': module.REGISTRATION, 'tracks': list(TRACKS), 'read_with': 'the code of R8 N01, unchanged',
              'tokenizer': {'model': 'hy-mt3-1.8b', 'tokenizer_json_sha256': tokenizer_sha},
              'raw_dir': str(raw), 'directions': {}, 'cal': {}}
    for direction in DIRECTIONS:
        fit_rows, cal = module.of_group(split, 'fit', direction), module.of_group(split, 'cal', direction)
        index = module.extract_all(fit_rows, segment)
        hits = module.template_hits(segment, direction)
        facts, choice = {'fit_rows': len(fit_rows), 'fit_families': module.families(fit_rows),
                         'fit_tracks': sorted({r['track'] for r in fit_rows}),
                         'cal_rows': len(cal), 'cal_families': module.families(cal),
                         'alignment': {'forward': index['forward'], 'reverse': index['reverse']},
                         'template': {'units': len(hits['units']), 'token_ngrams': len(hits['token'])},
                         'families': {}}, {}
        control = module.controls(cal)
        for kind in module.KEY_TYPES:
            entries = module.entries_of(index, kind)
            supported = {key: item for key, item in entries.items() if item['support'] >= module.SUPPORTS[0]}
            removed = sum(module.is_template(kind, key, item['target_candidates'][0], hits)
                          for key, item in supported.items())
            points = []
            for dominance in module.DOMINANCES:
                for support in module.SUPPORTS:
                    for occurrence in module.OCCURRENCES:
                        table = module.table_of(entries, kind, support, dominance, occurrence, hits)
                        data = module.table_bytes(table)
                        with (raw / module.table_name(direction, kind, support, dominance, occurrence)).open('xb') as handle:
                            handle.write(data)
                        summary = module.summarize(module.reading(cal, table, kind, segment, control))
                        points.append({'support': support, 'dominance': dominance, 'occurrence': occurrence,
                                       'entries': len(table), 'sha256': hashlib.sha256(data).hexdigest(),
                                       'summary': summary, 'failed': module.failed(summary)})
            best, closed = module.choose(points)
            facts['families'][kind] = {'extracted_keys': len(entries), 'keys_with_support': len(supported),
                                       'template_keys_removed': removed,
                                       'collision_keys': sum(item['collision'] for item in supported.values()),
                                       'points': [module.brief(point) for point in points],
                                       'chosen': module.brief(best), 'closed_on_cal': closed}
            choice[kind] = {'chosen': module.brief(best), 'closed_on_cal': closed}
        report['directions'][direction] = facts
        report['cal'][direction] = choice
    return report


def shuffled(table, seed):
    """The same keys with the senses passed along among them: every key takes the sense of the key a seeded
    number of places away in sorted order, so no key keeps its own sense. Memory that cannot be right by content."""
    keys = sorted(table, key=lambda key: [str(unit) for unit in key])
    step = random.Random(seed).randrange(1, len(keys)) if len(keys) > 1 else 0
    return {key: dict(table[key], target_candidates=table[keys[(n + step) % len(keys)]]['target_candidates'])
            for n, key in enumerate(keys)}


def conflict(pairs, table, kind, segment):
    """The matches of the disambiguation pairs against a frozen table: keys with a second supported sense and
    keys without one, and how often each kind's sense occurs in the reference."""
    module = r8()
    out = {'pairs': len(pairs), 'candidates': 0, 'collision_candidates': 0, 'target_occurrences': 0, 'collision_hits': 0,
           'clean_candidates': 0, 'collision_share': None, 'occurrence_rate': None, 'collision_occurrence_rate': None,
           'clean_occurrence_rate': None}
    if len({row['semantic_family_id'] for row in pairs}) < 2:          # the unrelated source needs another family
        return out
    for record in module.reading(pairs, table, kind, segment, module.controls(pairs)):
        matched = record['matched']
        out['candidates'] += matched['candidate_count']
        out['collision_candidates'] += matched['collision_candidates']
        out['target_occurrences'] += matched['target_occurrences']
        out['collision_hits'] += matched['collision_hits']
    out['clean_candidates'] = out['candidates'] - out['collision_candidates']
    out['collision_share'] = out['collision_candidates'] / out['candidates'] if out['candidates'] else None
    out['occurrence_rate'] = out['target_occurrences'] / out['candidates'] if out['candidates'] else None
    out['collision_occurrence_rate'] = (out['collision_hits'] / out['collision_candidates']) if out['collision_candidates'] else None
    out['clean_occurrence_rate'] = ((out['target_occurrences'] - out['collision_hits']) / out['clean_candidates']
                                    if out['clean_candidates'] else None)
    return out


def directions_of(verified):
    """The directions of the verified cells; a cell is named by its direction and its key family."""
    return sorted({cell.split(' ')[0] for cell in verified})


def probe(raw, fit_sha, split, digest, apart, code_commit, segment, results=None):
    """Read the dev_probe rows once, with the frozen tables of the committed fit.json. The result file is
    claimed before the first row is read, so a second reading cannot start."""
    module = r8()
    results = Path(results) if results else common.RESULTS / NODE
    raw = Path(raw)
    data = (results / 'fit.json').read_bytes()
    if hashlib.sha256(data).hexdigest() != fit_sha:
        raise RuntimeError('fit.json is not the committed registration %s' % fit_sha[:16])
    frozen = json.loads(data)
    if frozen['registration'] != module.REGISTRATION or frozen['splits_sha256'] != digest:
        raise RuntimeError('the registration or the split changed after the fit phase')
    target = results / 'coverage.json'
    with target.open('x', encoding='utf-8', newline='\n') as handle:
        handle.write('claimed by the dev_probe reading of %s at %s\n' % (fit_sha[:16], module.stamp()))
    cells, rejection, problems = {}, {}, []
    for direction in DIRECTIONS:
        fit_rows, dev = module.of_group(split, 'fit', direction), module.of_group(split, 'dev_probe', direction)
        index, hits, control = module.extract_all(fit_rows, segment), module.template_hits(segment, direction), module.controls(dev)
        cells[direction], rejection[direction] = {}, {}
        for kind in module.KEY_TYPES:
            closed, chosen = frozen['cal'][direction][kind]['closed_on_cal'], frozen['cal'][direction][kind]['chosen']
            entries = module.entries_of(index, kind)
            table = module.table_of(entries, kind, chosen['support'], chosen['dominance'], chosen['occurrence'], hits)
            stored = (raw / module.table_name(direction, kind, chosen['support'], chosen['dominance'],
                                              chosen['occurrence'])).read_bytes()
            reproduced = (hashlib.sha256(module.table_bytes(table)).hexdigest() == chosen['sha256']
                          == hashlib.sha256(stored).hexdigest())
            if not reproduced:
                problems.append('%s %s: the fit rows do not reproduce the frozen table' % (direction, kind))
            template = segment.template(direction)
            unfiltered = {key: item for key, item in entries.items()
                          if module.admitted(item, chosen['support'], chosen['dominance'], chosen['occurrence'])}
            records = module.reading(dev, table, kind, segment, control)
            summary = module.summarize(records, with_keys=True)
            summary['template_control'] = {
                'candidates_before_removal': len(module.select(kind, template, unfiltered, segment)),
                'candidates_after_removal': len(module.select(kind, template, table, segment))}
            summary['interval'] = module.interval(records)
            summary['shuffled_memory'] = module.summarize(
                module.reading(dev, shuffled(table, module.BOOTSTRAP['seed']), kind, segment, control))
            miss = module.failed(summary) + (['template'] if summary['template_control']['candidates_after_removal'] else [])
            verdict = module.CLOSED if closed else module.VERIFIED if not miss and summary['interval']['lower'] > 0 else module.NO_GAIN
            cells[direction][kind] = dict({'support': chosen['support'], 'dominance': chosen['dominance'],
                                           'occurrence': chosen['occurrence'], 'entries': len(table), 'sha256': chosen['sha256'],
                                           'frozen_table_reproduced': reproduced, 'closed_on_cal': closed, 'cal': chosen,
                                           'verdict': VERDICT[verdict], 'failed': miss}, **summary)
            rejection[direction][kind] = conflict([r for r in apart if r['direction'] == direction], table, kind, segment)
    verified = ['%s %s' % (d, k) for d in DIRECTIONS for k in module.KEY_TYPES if cells[d][k]['verdict'] == VERDICT[module.VERIFIED]]
    fit_families = {row['semantic_family_id'] for row in split['fit']}
    checks = [
        {'name': 'committed_registration', 'ok': not problems, 'detail': '; '.join(problems) or
         'the frozen tables are rebuilt from the fit rows and match their committed hashes'},
        {'name': 'families_apart', 'ok': not any(row['semantic_family_id'] in fit_families
                                                 for g in ('cal', 'dev_probe') for row in split[g]),
         'detail': 'no cal or dev_probe row belongs to a fit family'},
    ]
    record = {'schema': 'R39-DENSE-R1-E01-COVERAGE-v1', 'node': NODE, 'written_at_utc': module.stamp(),
              'code_commit': code_commit, 'fit_code_commit': frozen['code_commit'], 'fit_sha256': fit_sha,
              'rows_sha256': frozen['rows_sha256'], 'splits_sha256': digest, 'registration': module.REGISTRATION,
              'tracks': list(TRACKS),
              'one_reading': 'coverage.json was claimed before the first dev_probe row was read; the reading needs the '
                             'committed fit.json %s' % fit_sha[:16],
              'dev_probe_rows': {d: len(module.of_group(split, 'dev_probe', d)) for d in DIRECTIONS},
              'cells': cells, 'conflict_rejection': rejection,
              'status': 'E01_RETRIEVAL_GAIN_VERIFIED' if verified else 'E01_NO_RETRIEVAL_GAIN',
              'verified': verified, 'open_directions': directions_of(verified),
              'released_to_training': bool(verified),
              'checks': checks, 'checks_failed': [c['name'] for c in checks if not c['ok']]}
    with target.open('w', encoding='utf-8', newline='\n') as handle:
        json.dump(record, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    return record


def relative(path):
    """A path inside the repository as the tree names it; None for a path outside it."""
    import os
    try:
        inside = Path(os.path.relpath(str(path), str(REPO)))
    except ValueError:
        return None
    return None if '..' in inside.parts else inside.as_posix()


def committed_before(path, other):
    """Whether a file was committed before another one existed in the tree: the commit that last touched the
    first does not hold the second."""
    inside = (relative(path), relative(other))
    if not all(inside):
        return False
    commit = common.git('log', '--format=%H', '-n', '1', '--', inside[0])
    held = subprocess.run(['git', '-C', str(REPO), 'cat-file', '-e', '%s:%s' % (commit, inside[1])], capture_output=True)
    return bool(commit) and held.returncode != 0


def cell_facts(cells):
    """The reading of every cell in few numbers."""
    out = {}
    for direction, table in cells.items():
        out[direction] = {}
        for kind, cell in table.items():
            out[direction][kind] = {
                'verdict': cell['verdict'], 'entries': cell['entries'], 'failed': cell['failed'],
                'support': cell['support'], 'dominance': cell['dominance'], 'occurrence': cell['occurrence'],
                'source_coverage': cell['matched']['source_coverage'], 'advantage': cell['advantage'],
                'interval': cell['interval'], 'occurrence_rate': cell['matched']['occurrence_rate'],
                'unrelated_rate': cell['unrelated']['occurrence_rate'],
                'shuffled_rate': cell['shuffled_memory']['matched']['occurrence_rate'],
                'sentences_with_candidates': cell['matched']['sentences_with_candidates'],
                'ambiguous_matches': cell['matched']['ambiguous_matches'], 'collision_candidates': cell['matched']['collision_candidates'],
                'clean_occurrence_rate': cell['matched']['clean_occurrence_rate'],
                'collision_occurrence_rate': cell['matched']['collision_occurrence_rate'],
                'rows_below_the_coverage_line': cell['insufficient_coverage']['rows'],
                'rows_without_a_trigger': cell['zero_trigger']['rows']}
    return out


def conflict_reading(rejection):
    """The pairs of B3 in words: how many matches are keys with a second supported sense, and how often each kind
    hits the reference."""
    out = []
    for direction, kinds in rejection.items():
        for kind, read in kinds.items():
            if not read.get('candidates'):
                out.append('%s %s: no match on the %d pairs' % (direction, kind, read.get('pairs', 0)))
            else:
                out.append('%s %s: %d of the %d matches are keys with a second sense; they hit %.3f, the others %.3f'
                           % (direction, kind, read['collision_candidates'], read['candidates'],
                              read['collision_occurrence_rate'], read['clean_occurrence_rate']))
    return out


def run(out_name='receipt.json'):
    fit_report = common.read_json(common.RESULTS / NODE / 'fit.json')
    record = common.read_json(common.RESULTS / NODE / 'coverage.json')
    verified, opened = record['verified'], directions_of(record['verified'])
    value = {
        'node': NODE, 'title': common.node(NODE)['title'],
        'status': 'PASS' if verified else 'COMPLETE_NEGATIVE',
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': dict(common.code_sha256(['e01_memory/e01_coverage.py']),
                            **{name: common.sha256_file(REPO / name) for name in R8_CODE}),
        'host': common.host_facts(),
        'index': {'tracks': list(TRACKS), 'model_tokens': 'the tokenizer of the 1.8B', 'registration': fit_report['registration'],
                  'tokenizer': fit_report['tokenizer'], 'raw_dir': fit_report['raw_dir'], 'rows_sha256': fit_report['rows_sha256'],
                  'fit': {'file': 'fit.json', 'sha256': common.sha256_file(common.RESULTS / NODE / 'fit.json'),
                          'code_commit': fit_report['code_commit'], 'written_at': fit_report['written_at_utc'],
                          'committed_before_the_reading': committed_before(common.RESULTS / NODE / 'fit.json',
                                                                      common.RESULTS / NODE / 'coverage.json')},
                  'coverage': {'file': 'coverage.json', 'sha256': common.sha256_file(common.RESULTS / NODE / 'coverage.json'),
                               'fit_sha256': record['fit_sha256']},
                  'rows': {d: {'fit': fit_report['directions'][d]['fit_rows'], 'cal': fit_report['directions'][d]['cal_rows'],
                               'dev_probe': record['dev_probe_rows'][d]} for d in DIRECTIONS},
                  'keys': {d: {k: {'extracted': f['extracted_keys'], 'with_support': f['keys_with_support'],
                                   'template_removed': f['template_keys_removed'], 'collision_keys': f['collision_keys'],
                                   'chosen': f['chosen'], 'closed_on_cal': f['closed_on_cal']}
                               for k, f in fit_report['directions'][d]['families'].items()} for d in DIRECTIONS}},
        'gate': fit_report['registration']['gate'],
        'cells': cell_facts(record['cells']),
        'conflict_rejection': record['conflict_rejection'],
        'conflict_rejection_reading': conflict_reading(record['conflict_rejection']),
        'verified': verified, 'open_directions': opened,
        'closed_directions': [d for d in DIRECTIONS if d not in opened],
        'released_to_training': record['released_to_training'],
        'open_directions_read_from': ('the verified cells; coverage.json was written by a first probe that listed '
                                      'the cells themselves under open_directions (%s); the reading was not repeated'
                                      % ', '.join(record['open_directions'])) if record['open_directions'] != opened
        else 'the verified cells, as coverage.json lists them',
        'checks': record['checks'], 'checks_failed': record['checks_failed'],
        'read_with': 'the code of R8 N01 (scripts/r38_r8/n01/coverage.py), unchanged: keys, grid, objective, gates, '
                     'the unrelated source and the family bootstrap',
        'deviations_from_r8': [
            'the index is built from the fit pairs of D03 on the tracks %s (%d and %d rows in zh-my and my-zh) in '
            'place of the 150 fit rows of the A02 split' % (', '.join(TRACKS), fit_report['directions']['zh-my']['fit_rows'],
                                                           fit_report['directions']['my-zh']['fit_rows']),
            'the model tokens are those of the tokenizer of the 1.8B in place of the tokenizer pinned for R8',
            'the families of D03 are lineage families, not the semantic families of a panel: an unseen family is an '
            'unseen lineage, not an unseen topic',
            'two readings are added: the same table with its senses passed along among the keys, and the pairs of B3',
        ],
        'not_proven': [
            'anything as a translation result: the reading says whether a source key retrieves a phrase the reference '
            'contains, more often than an unrelated source does',
            'a gain in generated translations: E02 is the node that would train and read it',
            'conflict rejection as the behaviour of a trained memory: the pairs of B3 say how often a match on a key '
            'with a second supported sense hits the reference and how often a match on a single-sense key does; they '
            'do not say which matches a model should refuse',
        ],
        'scope': 'R39_DENSE_R1_E01_MEMORY_COVERAGE_NOT_A_TRANSLATION_RESULT',
    }
    return value, common.write_new(common.RESULTS / NODE / out_name, value)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    one = commands.add_parser('fit')
    one.add_argument('--raw', required=True, help='a new directory on the V100 for the raw tables')
    one.add_argument('--code-commit', required=True)
    one.add_argument('--data-root', default=DATA_ROOT)
    two = commands.add_parser('probe')
    two.add_argument('--raw', required=True)
    two.add_argument('--fit', required=True, help='the sha256 of the committed fit.json')
    two.add_argument('--code-commit', required=True)
    two.add_argument('--data-root', default=DATA_ROOT)
    commands.add_parser('node')
    args = parser.parse_args()
    if args.command == 'node':
        value, digest = run()
        print(json.dumps({'node': NODE, 'status': value['status'], 'verified': value['verified'],
                          'open_directions': value['open_directions'], 'sha256': digest}, ensure_ascii=False))
        return 0
    rows, rows_sha = d03_rows(args.data_root)
    accepted, pin = admission.admitted(args.data_root, 'index')
    allowed = {row['id'] for row in accepted}
    split, digest, apart = groups([r for r in rows if r['role'] != 'fit' or r['id'] in allowed])
    segment = dense()
    if args.command == 'fit':
        report = fit(args.raw, split, digest, rows_sha, args.code_commit,
                     common.sha256_file(Path(p01_budget.HF['hy-mt3-1.8b']) / 'tokenizer.json'), segment)
        report['index_review_sha256'] = pin
        written = common.write_new(common.RESULTS / NODE / 'fit.json', report)
        print(json.dumps({'node': NODE, 'fit': written, 'cal': {d: {k: (v['chosen']['entries'], v['chosen']['advantage'], v['closed_on_cal'])
                                                                      for k, v in table.items()} for d, table in report['cal'].items()}}, ensure_ascii=False))
        return 0
    record = probe(args.raw, args.fit, split, digest, apart, args.code_commit, segment)
    print(json.dumps({'node': NODE, 'status': record['status'], 'verified': record['verified'],
                      'checks_failed': record['checks_failed'],
                      'sha256': common.sha256_file(common.RESULTS / NODE / 'coverage.json')}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
