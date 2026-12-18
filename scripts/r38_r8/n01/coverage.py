"""R38-R8 N01: the coverage and the disambiguation of a new retrieval index. CPU.

A retrieval index maps a key of the source to one target phrase. Three key families are built
from the fit rows of the A02 split only and compared: the model tokens of the source (keys of
one to three tokens), one grapheme cluster of the source (a Burmese cluster or a han character)
and the aligned phrases of two to four units (the R6.1 IBM1/grow-diag extraction, unchanged).
A key that occurs in the chat template of its direction, and a sense that is a piece of that
template, is removed.

The thresholds of a family are chosen on the cal rows, per direction, from the registered grid
by the registered objective; the choice is written to fit.json and committed before any
dev_probe row is read. The dev_probe reading is the verification: coverage and sense accuracy
of the selected matches, against the same reading for an unrelated source (another row of the
same direction and group in token-record order, of another semantic family; never chosen by
content).

Nothing here is a translation result. The reading says whether a source key of an unseen
family retrieves a target phrase that the reference contains, more often than an unrelated
source does. Raw keys and phrases stay on the V100; the result holds counts and hashes.

  fit    python -I -B scripts/r38_r8/n01/coverage.py fit --raw DIR --code-commit SHA
  probe  python -I -B scripts/r38_r8/n01/coverage.py probe --raw DIR --fit SHA --code-commit SHA
"""
import argparse
import datetime
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[0], HERE.parents[0] / 'a01', HERE.parents[0] / 'a02', HERE.parents[1],
           HERE.parents[1] / 'r38_r7', HERE.parents[1] / 'r38_r7' / 'a01', HERE.parents[1] / 'r38_r6_1'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r8_common  # noqa: E402

import grapheme_memory as gm  # noqa: E402

DIRECTIONS = r8_common.DIRECTIONS
GROUPS = ('fit', 'cal', 'dev_probe')
KEY_TYPES = ('token', 'grapheme', 'phrase')
MAX_TOKENS = 3
MAX_UNITS = gm.MAX_UNITS
SUPPORTS, DOMINANCES = (3, 5, 8), (0.60, 0.80, 0.95)
OCCURRENCES = (0.25, 0.10, 0.03)             # the R6.1 share first; the grid is chosen on cal
GATE = {'sentences': gm.MIN_MATCHED_SENTENCES, 'candidates': gm.MIN_TABLE_ENTRIES,
        'occurrence': gm.MIN_MATCHED_OCCURRENCE, 'advantage': gm.MIN_MATCHED_ADVANTAGE,
        'coverage': gm.MIN_SOURCE_COVERAGE}
AMBIGUOUS, WEAK = 0.5, 0.8
BOOTSTRAP = {'resamples': 1000, 'seed': 20261218, 'unit': 'semantic family', 'level': 0.95}
PUBLISHED_SPLITS_SHA256 = 'db5cc8ba1e982f55a29fddebb263bc8fa99f24aa21685a2185c2a735170750e5'
EXPERIMENT = 'r38-r8-n01-coverage-20261219'
VERIFIED, NO_GAIN, CLOSED = 'N01_GAIN_VERIFIED', 'N01_NO_GAIN_ON_DEV_PROBE', 'N01_CLOSED_ON_CAL'
STATUS = {True: 'N01_RETRIEVAL_GAIN_VERIFIED', False: 'N01_NO_RETRIEVAL_GAIN'}
REGISTRATION = {
    'key_types': {
        'token': 'the model tokens of the source, tokenized alone by the pinned tokenizer; keys of one to '
                 '%d tokens, each mapped to the target phrase its units align to' % MAX_TOKENS,
        'grapheme': 'one grapheme cluster of the source (the R6.1 rule: an ASCII word or an extended '
                    'grapheme cluster)',
        'phrase': 'two to four source units with their aligned target phrase (the R6.1 IBM1/grow-diag '
                  'extraction, unchanged)'},
    'sense': 'one target phrase of one to four units; a key holds its dominant sense',
    'template': 'a key that occurs in the rendered chat template of its direction is removed, and so is '
                'a sense that occurs in that template',
    'grid': {'support': list(SUPPORTS), 'dominance': list(DOMINANCES), 'min_source_occurrence': list(OCCURRENCES)},
    'grid_note': 'the first registration held the R6.1 occurrence share of 0.25 fixed; its cal reading showed that '
                 'share to be the binding constraint on coverage (five entries, one percent of the source units), '
                 'so the share became the third dimension of the grid. No dev_probe row had been read',
    'objective': 'on the cal rows: among the grid points that pass the gate, the largest advantage of sense '
                 'accuracy over the unrelated source; ties go to the higher dominance, then the higher '
                 'support; a family with no passing point carries its best point to the reading and is '
                 'closed on cal',
    'gate': GATE, 'bootstrap': BOOTSTRAP,
    'control': 'the next row of the same direction and group in token-record order that belongs to '
               'another semantic family',
    'pass_rule': 'on the dev_probe rows, read once after fit.json is committed: every gate value passes, '
                 'the lower bound of the family bootstrap of the advantage is above zero and the template '
                 'selects no candidate from the frozen table',
    'hypothesis': 'A fit-only index of source keys retrieves the right target sense on unseen semantic '
                  'families more often than an unrelated source does, in at least one key family and '
                  'direction, so that N02 has a retrieval signal to train on',
    'historical_difference': 'R6.1 N03 held one fixed threshold over 110 rows (12 entries, a panel that was '
                             'not isolated by family, my-zh not qualifying); R1 and R2 N01 counted hits of '
                             'hashed token n-grams without a sense; the M02 index fitted 12 rows. Here three '
                             'key families share one reading, template pieces are removed, thresholds are '
                             'chosen on a separated cal group and verified once on the family-isolated '
                             'dev_probe with a family bootstrap',
    'falsifier': 'no direction and key family passes the registered rule on dev_probe: no direction is '
                 'released to N02'}
RULE = ('N01 -> N02: the new index is built from fit only, compares source token, grapheme and phrase, '
        'removes template false hits, freezes thresholds per direction on cal and verifies coverage and '
        'sense accuracy against an unrelated source on dev_probe; weak directions are closed (README)')


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def token_ranges(spans, offsets):
    """The unit range of every model token from the character offsets the tokenizer reports;
    None for a token that covers whitespace only."""
    out = []
    for start, end in offsets:
        first = next((i for i, (_, low, high) in enumerate(spans) if high > start), None)
        last = max((i for i, (_, low, high) in enumerate(spans) if low < end), default=None)
        out.append(None if first is None or last is None or last < first else (first, last + 1))
    return out


class Pinned:
    """The pinned tokenizer of the dataset. Units follow the R6.1 grapheme rule, model tokens come
    from the tokenizer applied to the source alone, the template is the chat wrapper of an empty source."""

    def __init__(self):
        import b01_worker
        import transformers
        sys.path.insert(0, str(HERE.parents[2]))
        from mtpruning.corpus import build_prompt
        _, preflight = b01_worker.load_panel()
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            preflight['evidence']['tokenizer_host_path'], local_files_only=True, trust_remote_code=False)
        self.build_prompt = build_prompt
        self._tokens = {}

    def units(self, text):
        return gm.units(text)

    def tokens(self, text):
        if text not in self._tokens:
            spans = gm.grapheme_spans(text)
            encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            ranges = token_ranges(spans, encoded['offset_mapping'])
            self._tokens[text] = [(span[0], span[1], token) for span, token in zip(ranges, encoded['input_ids'])
                                  if span is not None]
        return self._tokens[text]

    def template(self, direction):
        first, second = direction.split('-')
        prompt, _ = self.build_prompt(first, second, '')
        ids = self.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}], tokenize=True, add_generation_prompt=True,
            return_dict=True)['input_ids']
        return self.tokenizer.decode(ids, skip_special_tokens=False)


def ngrams(items, longest):
    return {tuple(items[i:i + n]) for n in range(1, longest + 1) for i in range(len(items) - n + 1)}


def template_hits(segment, direction):
    """Every key and every target phrase of at most four units that occurs in the template."""
    text = segment.template(direction)
    units, tokens = list(segment.units(text)), [token for _, _, token in segment.tokens(text)]
    return {'grapheme': ngrams(units, 1), 'phrase': ngrams(units, MAX_UNITS) - ngrams(units, 1),
            'token': ngrams(tokens, MAX_TOKENS), 'units': set(units), 'target': ngrams(units, MAX_UNITS)}


def is_template(kind, key, target, hits):
    """A key that occurs in the template, or is made of template pieces only; a sense that is a
    piece of the template."""
    if key in hits[kind]:
        return True
    pieces = hits['units'] if kind != 'token' else {token for item in hits['token'] for token in item}
    return all(unit in pieces for unit in key) or tuple(target) in hits['target']


def extract_all(rows, segment):
    """The phrase pairs and the token n-gram pairs of the fit rows of one direction, with the
    occurrence of every key. Alignment input is the fit rows only."""
    pairs = [(segment.units(row['source']), segment.units(row['target'])) for row in rows]
    if not all(a and b for a, b in pairs):
        raise RuntimeError('a fit row has an empty side')
    forward, forward_summary = gm.alignfit(pairs)
    backward, backward_summary = gm.alignfit([(b, a) for a, b in pairs])
    counts = {kind: defaultdict(Counter) for kind in KEY_TYPES}
    occurrences = {kind: Counter() for kind in KEY_TYPES}
    reverse = defaultdict(Counter)
    for row, (source, target), first, second in zip(rows, pairs, forward, backward):
        linked = gm.symmetrize(first, second)
        to_source = defaultdict(set)
        for i, j in linked:
            to_source[j].add(i)
        for source_phrase, target_phrase in gm.extract(source, target, linked):
            counts['grapheme' if len(source_phrase) == 1 else 'phrase'][source_phrase][target_phrase] += 1
            reverse[target_phrase][source_phrase] += 1
        for n in range(1, MAX_UNITS + 1):
            kind = 'grapheme' if n == 1 else 'phrase'
            for i in range(len(source) - n + 1):
                occurrences[kind][source[i:i + n]] += 1
        tokens = segment.tokens(row['source'])
        for n in range(1, MAX_TOKENS + 1):
            for i in range(len(tokens) - n + 1):
                low, high = tokens[i][0], tokens[i + n - 1][1]
                key = tuple(token for _, _, token in tokens[i:i + n])
                occurrences['token'][key] += 1
                positions = {j for a, j in linked if low <= a < high}
                span = (min(positions), max(positions) + 1) if positions else (0, 0)
                if (not positions or span[1] - span[0] > MAX_UNITS
                        or any(not low <= a < high for j in range(*span) for a in to_source[j])
                        or not gm.content(source[low:high]) or not gm.content(target[span[0]:span[1]])):
                    continue
                counts['token'][key][target[span[0]:span[1]]] += 1
    return {'pairs': len(pairs), 'forward': forward_summary, 'reverse': backward_summary,
            'counts': {kind: dict(found) for kind, found in counts.items()},
            'occurrences': {kind: dict(found) for kind, found in occurrences.items()},
            'reverse_counts': reverse}


def entry(key, candidates, reverse, occurrence):
    """A key with its dominant sense, in the R6.1 entry form that the selection reads."""
    target, support = min(candidates.items(), key=lambda item: (-item[1], item[0]))
    total = sum(candidates.values())
    alternatives = sorted((count for other, count in candidates.items() if other != target), reverse=True)
    return {'source_pattern': list(key), 'target_candidates': [list(target)],
            'support': support, 'aligned_total': total, 'dominance': support / total,
            'source_occurrence': occurrence, 'source_coverage': support / occurrence,
            'confidence': (support / total) * (support / occurrence),
            'ambiguity': 1.0 - support / max(1, sum(reverse[tuple(target)].values())),
            'alternatives': alternatives,
            'collision': any(count >= gm.MIN_SUPPORT for count in alternatives)}


def entries_of(index, kind):
    return {key: entry(key, candidates, index['reverse_counts'], index['occurrences'][kind][key])
            for key, candidates in index['counts'][kind].items() if candidates}


def admitted(item, support, dominance, occurrence):
    return item['support'] >= support and item['dominance'] >= dominance \
        and item['source_coverage'] >= occurrence


def table_of(entries, kind, support, dominance, occurrence, hits):
    """The admitted keys under one grid point: support, dominance, source occurrence, template."""
    return {key: item for key, item in entries.items()
            if admitted(item, support, dominance, occurrence)
            and not is_template(kind, key, item['target_candidates'][0], hits)}


def table_bytes(table):
    """The raw table as canonical bytes, every entry with its key: raw text and token ids, V100 only."""
    rows = [dict(item, key=list(key)) for key, item in sorted(table.items(), key=lambda kv: [str(u) for u in kv[0]])]
    return json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')


def table_name(direction, kind, support, dominance, occurrence):
    return '%s-%s-%d-%02d-%03d.json' % (direction, kind, support, round(dominance * 100), round(occurrence * 100))


def select(kind, text, table, segment):
    """The matches of one source: longest, best supported, non-overlapping in source units.
    The target of the row is never read."""
    if kind == 'token':
        tokens = segment.tokens(text)
        candidates = [(i, n, tuple(token for _, _, token in tokens[i:i + n]))
                      for n in range(1, MAX_TOKENS + 1) for i in range(len(tokens) - n + 1)
                      if tuple(token for _, _, token in tokens[i:i + n]) in table]
        candidates.sort(key=lambda item: (-item[1], -table[item[2]]['support'], -table[item[2]]['dominance'],
                                          item[0], table[item[2]]['target_candidates']))
        used, selected = set(), []
        for i, n, key in candidates:
            positions = set(range(tokens[i][0], tokens[i + n - 1][1]))
            if positions & used:
                continue
            used |= positions
            selected.append(dict(table[key], start=i, length=n, units=n))
        return selected
    selected = gm.select_matches(segment.units(text), table)
    for match in selected:
        match['units'] = match['length']
    return selected


def measure(matches, target_units):
    """The candidates of one source against the units of one reference: does the stored sense occur?"""
    hits = clean = collided = 0
    for match in matches:
        target = tuple(match['target_candidates'][0])
        found = bool(gm.occurs(target_units, target))
        hits += found
        clean += found and not match['collision']
        collided += found and match['collision']
    return {'candidate_count': len(matches), 'target_occurrences': hits,
            'source_units_covered': sum(match['units'] for match in matches),
            'ambiguous': sum(match['ambiguity'] > AMBIGUOUS for match in matches),
            'weak': sum(match['dominance'] < WEAK for match in matches),
            'collision_candidates': sum(match['collision'] for match in matches),
            'collision_hits': collided, 'clean_hits': clean,
            'support': sum(match['support'] for match in matches)}


def reading(rows, table, kind, segment, control):
    """One record per row: the matches of its own source and those of its unrelated source."""
    records = []
    for row in rows:
        target_units = segment.units(row['target'])
        matched = measure(select(kind, row['source'], table, segment), target_units)
        unrelated = measure(select(kind, control[row['token_record_sha256']], table, segment), target_units)
        records.append({'key': row['token_record_sha256'], 'family': row['semantic_family_id'],
                        'source_units': len(segment.tokens(row['source'])) if kind == 'token'
                        else len(segment.units(row['source'])),
                        'matched': matched, 'unrelated': unrelated})
    return records


def quotient(part, whole):
    return part / whole if whole else 0.0


def side_of(records, name):
    """One side of a reading (own source or unrelated source) over its rows."""
    total = {field: sum(r[name][field] for r in records) for field in (
        'candidate_count', 'target_occurrences', 'source_units_covered', 'ambiguous', 'weak',
        'collision_candidates', 'collision_hits', 'clean_hits', 'support')}
    candidates, collisions = total['candidate_count'], total['collision_candidates']
    side = {'sentences_with_candidates': sum(r[name]['candidate_count'] > 0 for r in records),
            'candidates': candidates, 'target_occurrences': total['target_occurrences'],
            'occurrence_rate': quotient(total['target_occurrences'], candidates),
            'source_units_covered': total['source_units_covered'],
            'source_units': sum(r['source_units'] for r in records),
            'ambiguous_matches': total['ambiguous'], 'weak_matches': total['weak'],
            'collision_candidates': collisions, 'collision_hits': total['collision_hits'],
            'clean_candidates': candidates - collisions, 'clean_hits': total['clean_hits'],
            'mean_support': quotient(total['support'], candidates)}
    side['source_coverage'] = quotient(side['source_units_covered'], side['source_units'])
    side['collision_occurrence_rate'] = quotient(total['collision_hits'], collisions)
    side['clean_occurrence_rate'] = quotient(total['clean_hits'], candidates - collisions)
    return side


def rate_side(records, name):
    candidates = sum(r[name]['candidate_count'] for r in records)
    return quotient(sum(r[name]['target_occurrences'] for r in records), candidates)


def advantage_of(records):
    return rate_side(records, 'matched') - rate_side(records, 'unrelated')


def summarize(records, with_keys=False):
    """Coverage, sense accuracy and the two lists of the acceptance, for one reading."""
    matched, unrelated = side_of(records, 'matched'), side_of(records, 'unrelated')
    zero = [r['key'][:12] for r in records if not r['matched']['candidate_count']]
    insufficient = [r['key'][:12] for r in records if r['matched']['candidate_count'] and
                    r['matched']['source_units_covered'] < GATE['coverage'] * r['source_units']]
    out = {'sentences': len(records), 'families': len({r['family'] for r in records}),
           'matched': matched, 'unrelated': unrelated, 'advantage': advantage_of(records),
           'zero_trigger': {'rows': len(zero)}, 'insufficient_coverage': {'rows': len(insufficient)}}
    if with_keys:
        out['zero_trigger']['keys'] = zero
        out['insufficient_coverage']['keys'] = insufficient
    return out


def failed(summary):
    """The gate values a reading does not reach."""
    matched = summary['matched']
    return [name for name, value, limit in (
        ('sentences', matched['sentences_with_candidates'], GATE['sentences']),
        ('candidates', matched['candidates'], GATE['candidates']),
        ('occurrence', matched['occurrence_rate'], GATE['occurrence']),
        ('advantage', summary['advantage'], GATE['advantage']),
        ('coverage', matched['source_coverage'], GATE['coverage'])) if value < limit]


def choose(points):
    """The frozen grid point of one family and whether it is closed on cal."""
    passing = [point for point in points if not point['failed']]
    best = max(passing or points, key=lambda p: (p['summary']['advantage'], p['dominance'], p['support']))
    return best, not passing


def controls(rows):
    """The unrelated source of every row: the next row of the same direction in token-record
    order that belongs to another semantic family. Content is never compared."""
    ordered = sorted(rows, key=lambda row: row['token_record_sha256'])
    out = {}
    for index, row in enumerate(ordered):
        step = next(k for k in range(1, len(ordered))
                    if ordered[(index + k) % len(ordered)]['semantic_family_id'] != row['semantic_family_id'])
        out[row['token_record_sha256']] = ordered[(index + step) % len(ordered)]['source']
    return out


def interval(records, spec=BOOTSTRAP):
    """The family bootstrap of the advantage: families are drawn with replacement."""
    families = sorted({r['family'] for r in records})
    by_family = defaultdict(list)
    for record in records:
        by_family[record['family']].append(record)
    rng, values = random.Random(spec['seed']), []
    for _ in range(spec['resamples']):
        values.append(advantage_of([r for _ in families for r in by_family[rng.choice(families)]]))
    values.sort()
    tail = (1 - spec['level']) / 2
    pick = lambda share: values[min(len(values) - 1, int(share * len(values)))]  # noqa: E731
    return {'lower': pick(tail), 'upper': pick(1 - tail)}


def brief(point):
    summary = point['summary']
    return {'support': point['support'], 'dominance': point['dominance'], 'entries': point['entries'],
            'occurrence': point['occurrence'], 'sha256': point['sha256'], 'advantage': summary['advantage'],
            'occurrence_rate': summary['matched']['occurrence_rate'],
            'unrelated_rate': summary['unrelated']['occurrence_rate'],
            'sentences_with_candidates': summary['matched']['sentences_with_candidates'],
            'candidates': summary['matched']['candidates'],
            'source_coverage': summary['matched']['source_coverage'],
            'zero_trigger': summary['zero_trigger']['rows'], 'failed': point['failed']}


def families(rows):
    return len({row['semantic_family_id'] for row in rows})


def of_group(groups, group, direction):
    return [row for row in groups[group] if row['direction'] == direction]


def fit_phase(args, groups, manifest, digest, segment):
    """Build the three indexes of each direction from the fit rows and freeze one grid point per
    family on the cal rows. No dev_probe row is touched."""
    out, raw = Path(args.output), Path(args.raw)
    raw.mkdir(mode=0o700, parents=False, exist_ok=False)
    report = {'schema': 'R38-R8-N01-INDEX-v1', 'node': 'N01', 'written_at_utc': stamp(),
              'code_commit': args.code_commit, 'splits_sha256': digest, 'registration': REGISTRATION,
              'dataset': {'batch': 'r38-r7-a01-dataset-v1', 'train_sha256': manifest['train_sha256'],
                          'tokenizer_sha256': manifest.get('tokenizer_sha256')},
              'raw_dir': str(raw), 'directions': {}, 'cal': {}}
    for direction in DIRECTIONS:
        fit, cal = of_group(groups, 'fit', direction), of_group(groups, 'cal', direction)
        index = extract_all(fit, segment)
        hits = template_hits(segment, direction)
        facts, choice = {'fit_rows': len(fit), 'fit_families': families(fit),
                         'cal_rows': len(cal), 'cal_families': families(cal),
                         'alignment': {'forward': index['forward'], 'reverse': index['reverse']},
                         'template': {'units': len(hits['units']), 'token_ngrams': len(hits['token'])},
                         'families': {}}, {}
        control = controls(cal)
        for kind in KEY_TYPES:
            entries = entries_of(index, kind)
            supported = {key: item for key, item in entries.items() if item['support'] >= SUPPORTS[0]}
            removed = sum(is_template(kind, key, item['target_candidates'][0], hits)
                          for key, item in supported.items())
            points = []
            for dominance in DOMINANCES:
                for support in SUPPORTS:
                    for occurrence in OCCURRENCES:
                        table = table_of(entries, kind, support, dominance, occurrence, hits)
                        data = table_bytes(table)
                        with (raw / table_name(direction, kind, support, dominance, occurrence)).open('xb') as handle:
                            handle.write(data)
                        summary = summarize(reading(cal, table, kind, segment, control))
                        points.append({'support': support, 'dominance': dominance, 'occurrence': occurrence,
                                       'entries': len(table), 'sha256': hashlib.sha256(data).hexdigest(),
                                       'summary': summary, 'failed': failed(summary)})
            best, closed = choose(points)
            facts['families'][kind] = {'extracted_keys': len(entries), 'keys_with_support': len(supported),
                                       'template_keys_removed': removed,
                                       'collision_keys': sum(item['collision'] for item in supported.values()),
                                       'points': [brief(point) for point in points],
                                       'chosen': brief(best), 'closed_on_cal': closed}
            choice[kind] = {'chosen': brief(best), 'closed_on_cal': closed}
        report['directions'][direction] = facts
        report['cal'][direction] = choice
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'fit.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(report, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    return report


def probe_phase(args, groups, manifest, digest, segment):
    """Read the dev_probe rows once, with the frozen tables of the committed fit.json. The result
    file is claimed before the first row is read, so a second reading cannot start."""
    out, raw = Path(args.output), Path(args.raw)
    data = (out / 'fit.json').read_bytes()
    if hashlib.sha256(data).hexdigest() != args.fit:
        raise RuntimeError('fit.json is not the committed registration %s' % args.fit[:16])
    frozen = json.loads(data)
    if frozen['registration'] != REGISTRATION or frozen['splits_sha256'] != digest:
        raise RuntimeError('the registration or the split changed after the fit phase')
    target = out / 'coverage.json'
    with target.open('x', encoding='utf-8', newline='\n') as handle:
        handle.write('claimed by the dev_probe reading of %s at %s\n' % (args.fit[:16], stamp()))
    probe, problems = {}, []
    for direction in DIRECTIONS:
        fit, dev = of_group(groups, 'fit', direction), of_group(groups, 'dev_probe', direction)
        index, hits, control = extract_all(fit, segment), template_hits(segment, direction), controls(dev)
        probe[direction] = {}
        for kind in KEY_TYPES:
            closed = frozen['cal'][direction][kind]['closed_on_cal']
            chosen = frozen['cal'][direction][kind]['chosen']
            entries = entries_of(index, kind)
            table = table_of(entries, kind, chosen['support'], chosen['dominance'], chosen['occurrence'], hits)
            stored = (raw / table_name(direction, kind, chosen['support'], chosen['dominance'],
                                       chosen['occurrence'])).read_bytes()
            reproduced = (hashlib.sha256(table_bytes(table)).hexdigest() == chosen['sha256']
                          == hashlib.sha256(stored).hexdigest())
            if not reproduced:
                problems.append('%s %s: the fit rows do not reproduce the frozen table' % (direction, kind))
            template = segment.template(direction)
            unfiltered = {key: item for key, item in entries.items()
                          if admitted(item, chosen['support'], chosen['dominance'], chosen['occurrence'])}
            records = reading(dev, table, kind, segment, control)
            summary = summarize(records, with_keys=True)
            summary['template_control'] = {
                'candidates_before_removal': len(select(kind, template, unfiltered, segment)),
                'candidates_after_removal': len(select(kind, template, table, segment))}
            summary['interval'] = interval(records)
            miss = failed(summary) + (['template'] if summary['template_control']['candidates_after_removal'] else [])
            verdict = CLOSED if closed else VERIFIED if not miss and summary['interval']['lower'] > 0 else NO_GAIN
            probe[direction][kind] = dict({'support': chosen['support'], 'dominance': chosen['dominance'],
                                           'occurrence': chosen['occurrence'],
                                           'entries': len(table), 'sha256': chosen['sha256'],
                                           'frozen_table_reproduced': reproduced, 'closed_on_cal': closed,
                                           'cal': chosen, 'verdict': verdict, 'failed': miss}, **summary)
    verified = [(d, k) for d in DIRECTIONS for k in KEY_TYPES if probe[d][k]['verdict'] == VERIFIED]
    open_directions = sorted({d for d, _ in verified})
    fit_families = {row['semantic_family_id'] for row in groups['fit']}
    checks = [
        {'name': 'committed_registration', 'ok': not problems, 'detail': '; '.join(problems) or
         'the frozen tables are rebuilt from the fit rows and match their committed hashes'},
        {'name': 'families_apart', 'ok': not any(
            row['semantic_family_id'] in fit_families for g in ('cal', 'dev_probe') for row in groups[g]),
         'detail': 'no cal or dev_probe row belongs to a fit family'}]
    record = {'schema': 'R38-R8-N01-COVERAGE-v1', 'node': 'N01', 'rule': RULE,
              'written_at_utc': stamp(), 'code_commit': args.code_commit,
              'fit_code_commit': frozen['code_commit'], 'fit_sha256': args.fit, 'splits_sha256': digest,
              'tokenizer_sha256': frozen['dataset'].get('tokenizer_sha256'), 'registration': REGISTRATION,
              'one_reading': 'coverage.json was claimed before the first dev_probe row was read; the reading '
                             'needs the committed fit.json %s' % args.fit[:16],
              'dev_probe_rows': {d: len(of_group(groups, 'dev_probe', d)) for d in DIRECTIONS},
              'cells': probe, 'status': STATUS[bool(verified)], 'verified': ['%s %s' % c for c in verified],
              'open_directions': open_directions, 'n02_released': bool(verified),
              'checks': checks, 'checks_failed': [c['name'] for c in checks if not c['ok']],
              'promotion_eligible': False}
    record.update(findings(record))
    with target.open('w', encoding='utf-8', newline='\n') as handle:
        json.dump(record, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    r8_common.write_experience(out / 'experience' / (EXPERIMENT + '.yaml'),
                                experience_record(record, args.code_commit))
    return record


def cells_order():
    return [(d, k) for d in DIRECTIONS for k in KEY_TYPES]


def findings(record):
    """The findings of the reading from its numbers, and what follows for N02. A closed cell is
    never named as a gain: its few candidates say nothing about an unseen family."""
    cells = record['cells']
    order = cells_order()
    opened = [cell for cell in order if not cells[cell[0]][cell[1]]['closed_on_cal']]
    closed = [cell for cell in order if cells[cell[0]][cell[1]]['closed_on_cal']]
    above = [cell for cell in opened if cells[cell[0]][cell[1]]['interval']['lower'] > 0]
    reproduced = all(cells[d][k]['frozen_table_reproduced'] for d, k in order)
    templates = [cells[d][k]['template_control']['candidates_after_removal'] for d, k in order]

    def line(d, k):
        cell = cells[d][k]
        return ('%s %s (support %d, dominance %.2f, occurrence %.2f, %d entries): sense accuracy %.3f '
                '(%d of %d candidates) against %.3f (%d of %d) for the unrelated source, advantage %+.3f, '
                'family bootstrap [%.3f, %.3f], %d of %d rows trigger, source coverage %.4f against the gate '
                '%.2f, %d rows below the gate, %d without a trigger, %s' % (
                    d, k, cell['support'], cell['dominance'], cell['occurrence'], cell['entries'],
                    cell['matched']['occurrence_rate'], cell['matched']['target_occurrences'],
                    cell['matched']['candidates'], cell['unrelated']['occurrence_rate'],
                    cell['unrelated']['target_occurrences'], cell['unrelated']['candidates'], cell['advantage'],
                    cell['interval']['lower'], cell['interval']['upper'],
                    cell['matched']['sentences_with_candidates'], cell['sentences'],
                    cell['matched']['source_coverage'], GATE['coverage'], cell['insufficient_coverage']['rows'],
                    cell['zero_trigger']['rows'], cell['verdict']))

    def gain(d, k):
        cell = cells[d][k]
        return ('%s %s: the stored sense occurs in %d of %d candidates against %d of %d for the unrelated '
                'source, advantage %+.3f, family bootstrap [%.3f, %.3f]' % (
                    d, k, cell['matched']['target_occurrences'], cell['matched']['candidates'],
                    cell['unrelated']['target_occurrences'], cell['unrelated']['candidates'], cell['advantage'],
                    cell['interval']['lower'], cell['interval']['upper']))

    verified = [cell for cell in order if cells[cell[0]][cell[1]]['verdict'] == VERIFIED]
    positive = (['every frozen table was rebuilt from the fit rows and matched its committed hash'] if reproduced
                else ['a frozen table was not reproduced from the fit rows'])
    positive += ['%s %s passes the registered rule' % (d, k) for d, k in verified]
    positive += [gain(d, k) for d, k in above]
    if not any(templates):
        positive.append('the template selects no candidate from any frozen table after removal')
    negative = [line(d, k) for d, k in opened if (d, k) not in verified]
    negative += ['%s %s is closed on cal: %d entries, %d candidates on dev_probe' % (
        d, k, cells[d][k]['entries'], cells[d][k]['matched']['candidates']) for d, k in closed]
    negative += ['%s %s: the family bootstrap of the advantage reaches zero' % (d, k)
                 for d, k in opened if (d, k) not in above]
    negative += ['the template selects %d candidate from the %s %s table after removal' % (
        cells[d][k]['template_control']['candidates_after_removal'], d, k) for d, k in order if cells[d][k][
        'template_control']['candidates_after_removal']]
    shrink = ['%s %s: sense accuracy %.3f on cal and %.3f on dev_probe' % (
        d, k, cells[d][k]['cal']['occurrence_rate'], cells[d][k]['matched']['occurrence_rate'])
        for d, k in opened if cells[d][k]['matched']['occurrence_rate'] < cells[d][k]['cal']['occurrence_rate']]
    if verified:
        negative += shrink
        root = 'the fit index holds source keys whose dominant sense is the sense of the unseen family'
        action = ('N02 trains the new Engram on %s against static memory, the equal-parameter adapter and S0; '
                  'every other cell stays closed' % ', '.join(sorted({d for d, _ in verified})))
    elif opened:
        negative += shrink
        reach = [cells[d][k]['matched']['source_coverage'] for d, k in opened]
        margins = ['%s %s by %.4f' % (d, k, GATE['coverage'] - cells[d][k]['matched']['source_coverage'])
                   for d, k in opened if cells[d][k]['matched']['source_coverage'] < GATE['coverage']]
        root = ('the index is right when it fires and fires too seldom: 150 fit rows give %d to %d entries per '
                'open cell, which cover %.1f to %.1f percent of the source units of an unseen family, below the '
                'gate of %d percent (%s); coverage, not sense accuracy, is what fails' % (
                    min(cells[d][k]['entries'] for d, k in opened), max(cells[d][k]['entries'] for d, k in opened),
                    100 * min(reach), 100 * max(reach), round(100 * GATE['coverage']), ', '.join(margins)))
        action = ('N02 is not released: every open cell misses the coverage gate. The memory branch of this round '
                  'ends here; a later round needs a larger fit corpus for its index, not a lower gate')
    else:
        root = 'no key family passes the gate on cal: the fit rows give too few entries with a stable sense'
        action = 'N02 is not released: no key family is open after cal'
    return {'positive_findings': positive, 'negative_findings': negative, 'root_cause': root,
            'next_action': action}


def margins(record):
    """How far each open cell is from the coverage gate; the gate itself is never moved."""
    cells = record['cells']
    parts = ['%s %s reaches %.4f of the source units against the gate %.2f' % (
        d, k, cells[d][k]['matched']['source_coverage'], GATE['coverage'])
        for d, k in cells_order() if not cells[d][k]['closed_on_cal']]
    return ('the coverage gate is not lowered: ' + '; '.join(parts)) if parts else 'no cell is open after cal'


def reword_phase(args):
    """Rewrite the interpretive fields of a written reading with the corrected findings function. The
    numbers are not touched; the record keeps the hash of the text it replaces."""
    out = Path(args.output)
    target = out / 'coverage.json'
    data = target.read_bytes()
    record = json.loads(data)
    before = hashlib.sha256(data).hexdigest()
    record.update(findings(record))
    record['reworded'] = {'from_sha256': record.get('reworded', {}).get('from_sha256', before),
                          'written_at_utc': stamp(), 'code_commit': args.code_commit,
                          'reason': 'the findings of the first reading named its best cell among closed cells; '
                                    'the interpretive fields are generated again from the same numbers'}
    with target.open('w', encoding='utf-8', newline='\n') as handle:
        json.dump(record, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    path = out / 'experience' / (EXPERIMENT + '.yaml')
    text = r8_common.experience(experience_record(record, record['code_commit']))
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(text)
    return record


def experience_record(record, code_commit):
    failed = record['checks_failed']
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': REGISTRATION['hypothesis'],
        'historical_basis': REGISTRATION['historical_difference'] + '. Rule: ' + RULE,
        'code_commit': code_commit,
        'model_identity': 'no model is loaded; the pinned tokenizer of the dataset %s' % (
            record['tokenizer_sha256'] or 'not recorded')[:16],
        'data_identity': 'the A02 assignment %s; index from the fit rows only, thresholds on cal, one '
                         'reading of dev_probe; registration fit.json %s' % (
                             record['splits_sha256'], record['fit_sha256']),
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': 'none; the raw tables stay on the V100 in the directory fit.json names',
        'actual_generation': 'none',
        'positive_findings': record['positive_findings'] if not failed else ['checks not passed: %s' % failed],
        'negative_findings': record['negative_findings'] + (['checks not passed: %s' % failed] if failed else []),
        'root_cause': record['root_cause'],
        'remaining_uncertainty': margins(record) + '; a retriever bounded to the source span could keep the keys '
                                  'and senses that coincide with template pieces, which this reading removes; keys '
                                  'longer than three tokens or four units, and any trainable key, are not measured '
                                  'here; an occurrence in the reference is not a translation improvement',
        'resource_usage': 'CPU only, standard library, numpy and the pinned tokenizer; no GPU, no lease',
        'reuse_value': 'the raw tables and their hashes are on the V100; fit.json is the registration any '
                       'later reading must cite; the toy segmenter tests cover selection, controls and verdicts',
        'next_action': record['next_action'],
        'scope': 'R38_R8_RETRIEVAL_COVERAGE_NOT_A_QUALITY_RESULT'}


def load_groups():
    """The published assignment, rebuilt and verified, with the dataset rows in its three groups."""
    import capture
    import dataset_factory
    import splits as split_module
    rows, manifest = dataset_factory.load_dataset(1)
    split = split_module.build(rows, capture.positions_meta())
    digest = split_module.digest(split)
    if digest != PUBLISHED_SPLITS_SHA256:
        raise RuntimeError('the split built on this host is not the published one')
    return rows, manifest, digest, {g: [r for r in rows if split['rows'][r['token_record_sha256']]['group'] == g]
                                    for g in GROUPS}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('phase', choices=('fit', 'probe', 'reword'))
    parser.add_argument('--output', default=str(r8_common.RESULTS / 'N01'))
    parser.add_argument('--raw', required=True, help='a new directory on the V100 for the raw tables')
    parser.add_argument('--fit', help='probe: the sha256 of the committed fit.json')
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    if args.phase == 'probe' and not args.fit:
        parser.error('probe needs --fit')
    if args.phase == 'reword':
        reword_phase(args)
        return 0
    rows, manifest, digest, groups = load_groups()
    segment = Pinned()
    if args.phase == 'fit':
        report = fit_phase(args, groups, manifest, digest, segment)
        print(json.dumps({d: {k: (v['chosen']['support'], v['chosen']['dominance'], v['chosen']['occurrence'],
                                 v['chosen']['entries'],
                                 round(v['chosen']['advantage'], 4), v['closed_on_cal'])
                             for k, v in report['cal'][d].items()} for d in DIRECTIONS}, indent=1))
        return 0
    record = probe_phase(args, groups, manifest, digest, segment)
    print(json.dumps({d: {k: (v['verdict'], round(v['advantage'], 4), round(v['interval']['lower'], 4),
                           v['failed'], v['zero_trigger']['rows'], v['insufficient_coverage']['rows'])
                         for k, v in record['cells'][d].items()} for d in DIRECTIONS}, indent=1))
    return 0 if not record['checks_failed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
