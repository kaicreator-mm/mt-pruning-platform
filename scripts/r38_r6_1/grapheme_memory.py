"""R38-R6.1 N03: train-only grapheme/lexical memory diagnosis.

ALT110 parallel rows are recovered from the already authenticated R5 panel and checked
against the research contract. The R32 IBM1/grow-diag algorithm is reused at a bounded phrase
length of four. Development references are used only after the table is frozen, for matched
versus unrelated occurrence diagnostics; they are never alignment input. No syllable splitter
or unadmitted POI dictionary is invented. Raw entries stay on the V100.
"""
import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]
for _p in (HERE, HERE.parent / 'r38_r6' / 'f01', HERE.parent / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import b01_worker
import eval_rows

BATCH = 'r38-r6-1-n03-lexical-v%d'
DIRECTIONS = ('my-zh', 'zh-my')
MAX_UNITS = 4
MIN_SUPPORT = 3
MIN_DOMINANCE = 0.60
MIN_SOURCE_OCCURRENCE = 0.25
MIN_TABLE_ENTRIES = 20
MIN_MATCHED_SENTENCES = 8
MIN_MATCHED_OCCURRENCE = 0.30
MIN_MATCHED_ADVANTAGE = 0.10
MIN_SOURCE_COVERAGE = 0.05
ASCII = re.compile(r"[A-Za-z0-9]+(?:[.,][0-9]+)*")
try:
    import regex as _regex
except ImportError:  # the Windows test host has no regex package; the V100 alignment venv does.
    _regex = None


def canon(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def sha_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def grapheme_spans(text):
    """(normalized unit, original start, original end) without losing offset mapping."""
    result = []
    if _regex is not None:
        matches = [(m.start(), m.end(), m.group()) for m in _regex.finditer(
            r"[A-Za-z0-9]+(?:[.,][0-9]+)*|\X", text)]
    else:
        matches = []
        index = 0
        while index < len(text):
            match = ASCII.match(text, index)
            if match:
                matches.append((match.start(), match.end(), match.group()))
                index = match.end()
                continue
            end = index + 1
            while end < len(text):
                char = text[end]
                if unicodedata.category(char).startswith('M'):
                    end += 1
                    continue
                if char == '\u200d' and end + 1 < len(text):
                    end += 2
                    continue
                break
            matches.append((index, end, text[index:end]))
            index = end
    for start, end, unit in matches:
        normalized = unicodedata.normalize('NFC', unit).casefold()
        if normalized and not normalized.isspace():
            result.append((normalized, start, end))
    return result


def units(text):
    return tuple(unit for unit, _, _ in grapheme_spans(text))


def occurs(sequence, key):
    return [index for index in range(len(sequence) - len(key) + 1) if sequence[index:index + len(key)] == key]


def source_from_prompt(prompt, direction, build_prompt, render=None):
    """Recover the exact source between the pinned prompt's prefix and suffix.

    `render` applies the chat template to a user prompt. When ids were decoded, the caller
    supplies it and decodes with special tokens included, so role scaffolding is preserved.
    """
    marker = '__R61_SOURCE_7F3A__'
    first, second = direction.split('-')
    marked, _ = build_prompt(first, second, marker)
    if render is not None:
        marked = render(marked)
    if marked.count(marker) != 1:
        raise RuntimeError('source marker is not unique')
    prefix, suffix = marked.split(marker)
    if not prompt.startswith(prefix) or not prompt.endswith(suffix):
        raise RuntimeError('decoded prompt is not the pinned prompt')
    return prompt[len(prefix):len(prompt) - len(suffix) if suffix else None]


RAW_TRAIN = ROOT / 'r29-alt-scale-v1/train.jsonl'
RAW_TRAIN_SHA256 = '30465b1f6a0444f974c41e67326526fa74135a0a9503f2116f58967fbd2a92f0'


def parallel_fit_rows():
    """The 110 admitted ALT rows from the raw parallel file, never decoded from token ids.

    Some historical token rows truncate a response, while the contract hashes the complete
    reference. The raw file's own receipt hash is pinned; each admitted SNT id, direction,
    source and reference must agree with both the contract and the authenticated R5 panel.
    """
    if b01_worker.sha256_file(RAW_TRAIN) != RAW_TRAIN_SHA256:
        raise RuntimeError('raw ALT train file drift')
    raw = {}
    with RAW_TRAIN.open(encoding='utf-8') as handle:
        for line in handle:
            record = json.loads(line)
            if record['id'] in raw:
                raise RuntimeError('duplicate raw SNT id')
            raw[record['id']] = record
    panel, preflight = b01_worker.load_panel()
    contract_path = SOURCE / eval_rows.CONTRACT[0]
    if b01_worker.sha256_file(contract_path) != eval_rows.CONTRACT[1]:
        raise RuntimeError('research contract drift')
    contract = json.loads(contract_path.read_bytes())
    entries = {row['group']: row for row in contract['rows'] if row['role'] == 'fit'}
    rows = {}
    for row in panel['rows']['train']:
        group = row['group']
        if group in rows:
            continue
        entry = entries[group]
        record = raw[entry['source_id'].removeprefix('ALT:').removeprefix('t:')]
        if (record['article'] != group.removeprefix('ALT_ARTICLE:')
                or record['direction'] != row['direction']
                or sha_text(record['source']) != entry['source_sha256']
                or sha_text(record['target']) != entry['reference_sha256']):
            raise RuntimeError('an ALT110 raw row does not match the contract and panel')
        rows[group] = {'group': group, 'direction': row['direction'],
                       'source': record['source'], 'target': record['target'],
                       'source_sha256': entry['source_sha256'], 'reference_sha256': entry['reference_sha256']}
    if len(rows) != 110:
        raise RuntimeError('not the 110 admitted ALT rows')
    return sorted(rows.values(), key=lambda row: row['group']), preflight


def alignfit(pairs):
    """R32 IBM1 EM: six iterations, diagonal prior, explicit NULL. Train-only."""
    import numpy as np
    source_vocab = {unit: i + 1 for i, unit in enumerate(sorted({u for a, _ in pairs for u in a}))}
    target_vocab = {unit: i for i, unit in enumerate(sorted({u for _, b in pairs for u in b}))}
    packed = []
    table = np.zeros((len(source_vocab) + 1, len(target_vocab)), dtype=np.float64)
    for source, target in pairs:
        x = np.array([0] + [source_vocab[u] for u in source])
        y = np.array([target_vocab[u] for u in target])
        prior = np.exp(-3 * abs((np.arange(len(x) - 1) + .5)[:, None] / (len(x) - 1)
                                - (np.arange(len(y)) + .5)[None, :] / len(y)))
        prior = np.concatenate([np.full((1, len(y)), .2), prior], axis=0)
        packed.append((x, y, prior))
        table[x[:, None], y[None, :]] = 1.0
    table /= np.maximum(table.sum(axis=1, keepdims=True), 1e-30)
    for _ in range(6):
        accumulated = np.zeros_like(table)
        likelihood = 0.0
        for x, y, prior in packed:
            weights = table[x[:, None], y[None, :]] * prior
            denominator = weights.sum(axis=0)
            if not (denominator > 0).all():
                raise RuntimeError('alignment normalization failed')
            likelihood += float(np.log(denominator).sum())
            weights /= denominator[None, :]
            np.add.at(accumulated, (x[:, None], y[None, :]), weights)
        table = accumulated / np.maximum(accumulated.sum(axis=1, keepdims=True), 1e-30)
    links = []
    for x, y, prior in packed:
        weights = table[x[:, None], y[None, :]] * prior
        denominator = weights.sum(axis=0, keepdims=True)
        if not (denominator > 0).all():
            raise RuntimeError('alignment link normalization failed')
        weights /= denominator
        best = weights.argmax(axis=0)
        aligned = set()
        for j, i in enumerate(best):
            if i and weights[i, j] >= .18:
                aligned.add((int(i) - 1, j))
        links.append(aligned)
    return links, {'source_vocab': len(source_vocab), 'target_vocab': len(target_vocab),
                   'iterations': 6, 'last_weighted_log_likelihood': likelihood}


def symmetrize(forward, backward):
    """R32 grow-diag symmetrization from mutual anchors."""
    backward = {(j, i) for i, j in backward}
    result = forward & backward
    union = forward | backward
    while True:
        source_used = {i for i, _ in result}
        target_used = {j for _, j in result}
        added = {(i, j) for i, j in union - result
                 if (i not in source_used or j not in target_used)
                 and any(abs(i - u) <= 1 and abs(j - v) <= 1 for u, v in result)}
        if not added:
            return result
        result |= added


def content(sequence):
    return any(char.isalpha() for char in ''.join(sequence))


def extract(source, target, links, max_units=MAX_UNITS):
    """R32 consistent phrase extraction, bounded by this task's four-unit candidate."""
    output = set()
    source_map, target_map = defaultdict(set), defaultdict(set)
    for i, j in links:
        source_map[i].add(j)
        target_map[j].add(i)
    for low in range(len(source)):
        if low not in source_map:
            continue
        for high in range(low + 1, min(len(source), low + max_units) + 1):
            if high - 1 not in source_map:
                continue
            positions = {j for i in range(low, high) for j in source_map[i]}
            if not positions:
                continue
            first, last = min(positions), max(positions) + 1
            if last - first > max_units or any(i < low or i >= high for j in range(first, last)
                                               for i in target_map[j]):
                continue
            source_phrase, target_phrase = source[low:high], target[first:last]
            if not content(source_phrase) or not content(target_phrase) or source_phrase == target_phrase:
                continue
            output.add((source_phrase, target_phrase))
    return output


def build_table(fit_rows):
    """Train both alignment directions per translation direction and freeze a phrase table."""
    tables, summaries, entries = {}, {}, []
    for direction in DIRECTIONS:
        subset = [row for row in fit_rows if row['direction'] == direction]
        pairs = [(units(row['source']), units(row['target'])) for row in subset]
        if not all(a and b for a, b in pairs):
            raise RuntimeError('empty grapheme sequence')
        forward, forward_summary = alignfit(pairs)
        backward, backward_summary = alignfit([(b, a) for a, b in pairs])
        counts, reverse, occurrences = defaultdict(Counter), defaultdict(Counter), Counter()
        for (source, target), first, second in zip(pairs, forward, backward):
            for source_phrase, target_phrase in extract(source, target, symmetrize(first, second)):
                counts[source_phrase][target_phrase] += 1
                reverse[target_phrase][source_phrase] += 1
            for key in {source[i:i + n] for n in range(1, MAX_UNITS + 1)
                        for i in range(len(source) - n + 1)}:
                occurrences[key] += 1
        table = {}
        for source_phrase, candidates in counts.items():
            target_phrase, support = min(candidates.items(), key=lambda item: (-item[1], item[0]))
            total = sum(candidates.values())
            occurrence = occurrences[source_phrase]
            if support >= MIN_SUPPORT and support / total >= MIN_DOMINANCE \
                    and support / occurrence >= MIN_SOURCE_OCCURRENCE:
                confidence = (support / total) * (support / occurrence)
                entry = {
                    'memory_id': hashlib.sha256(canon([direction, source_phrase, target_phrase])).hexdigest()[:24],
                    'source_pattern': list(source_phrase), 'normalized_pattern': list(source_phrase),
                    'target_candidates': [list(target_phrase)], 'translation_direction': direction,
                    'context_features': {'max_units': MAX_UNITS, 'alignment': 'IBM1_GROW_DIAG'},
                    'semantic_category': 'lexical_or_phrase',
                    'provenance': {'corpus': 'ALT110', 'support_sentences': support},
                    'confidence': confidence, 'support': support, 'aligned_total': total,
                    'source_occurrence': occurrence, 'dominance': support / total,
                    'source_coverage': support / occurrence,
                    'ambiguity': 1.0 - support / sum(reverse[target_phrase].values()),
                    'reverse_dominance': support / sum(reverse[target_phrase].values()),
                    'embedding_identity': 'unicode_grapheme_ibm1_v1'}
                table[source_phrase] = entry
                entries.append(entry)
        summaries[direction] = {'fit_rows': len(subset), 'forward': forward_summary,
                                'reverse': backward_summary, 'phrase_keys': len(counts),
                                'qualified_keys': len(table)}
        tables[direction] = table
    return tables, entries, summaries


def select_matches(source_units, table):
    """Longest, highest-support non-overlapping source matches; no target future is read."""
    candidates = []
    for index in range(len(source_units)):
        for length in range(1, min(MAX_UNITS, len(source_units) - index) + 1):
            key = source_units[index:index + length]
            if key in table:
                candidates.append((index, length, table[key]))
    candidates.sort(key=lambda item: (-item[1], -item[2]['support'], -item[2]['dominance'],
                                      item[0], item[2]['target_candidates']))
    used, selected = set(), []
    for index, length, entry in candidates:
        positions = set(range(index, index + length))
        if positions & used:
            continue
        used |= positions
        selected.append(dict(start=index, length=length, **entry))
    return sorted(selected, key=lambda item: item['start'])


def hint_block(matches, max_hints=8, max_bytes=2048):
    """Structured retrieval data for a prompt-side control, capped like the R4 hint builder.

    Only frozen ALT-derived entries are included. Evaluation references are never inputs.
    """
    selected = []
    for match in matches:
        if len(selected) >= max_hints:
            break
        selected.append({'memory_id': match['memory_id'],
                         'source_pattern': match['source_pattern'],
                         'target_candidates': match['target_candidates'],
                         'support': match['support'], 'confidence': match['confidence']})
    omitted = max(0, len(matches) - len(selected))
    while True:
        text = json.dumps({'translation_memory': selected, 'omitted': omitted},
                          ensure_ascii=False, sort_keys=True)
        if len(text.encode('utf-8')) <= max_bytes or not selected:
            return text, len(selected), omitted
        omitted += 1
        selected.pop()


def occurrence_diagnosis(source, reference, table, unrelated_source):
    matched = select_matches(units(source), table)
    unrelated = select_matches(units(unrelated_source), table)
    target_units = units(reference)

    def measure(matches):
        hits = 0
        covered = set()
        for match in matches:
            target = tuple(match['target_candidates'][0])
            positions = occurs(target_units, target)
            hits += bool(positions)
            for index in positions:
                covered.update(range(index, index + len(target)))
        return {'candidate_count': len(matches), 'target_occurrences': hits,
                'target_units_covered': len(covered),
                'source_units_covered': sum(match['length'] for match in matches),
                'ambiguous_matches': sum(match['ambiguity'] > 0.5 for match in matches)}
    return {'matched': measure(matched), 'unrelated': measure(unrelated),
            'source_units': len(units(source)), 'target_units': len(target_units)}


def summarize_diagnosis(rows):
    summary = {}
    for direction in DIRECTIONS:
        subset = [row for row in rows if row['direction'] == direction]
        direction_summary = {'sentences': len(subset)}
        for name in ('matched', 'unrelated'):
            metrics = [row[name] for row in subset]
            candidates = sum(row['candidate_count'] for row in metrics)
            occurrences = sum(row['target_occurrences'] for row in metrics)
            direction_summary[name] = {
                'sentences_with_candidates': sum(row['candidate_count'] > 0 for row in metrics),
                'candidates': candidates, 'target_occurrences': occurrences,
                'occurrence_rate': occurrences / max(1, candidates),
                'source_units_covered': sum(row['source_units_covered'] for row in metrics),
                'source_units': sum(row['source_units'] for row in subset),
                'source_coverage': sum(row['source_units_covered'] for row in metrics)
                / max(1, sum(row['source_units'] for row in subset)),
                'ambiguous_matches': sum(row['ambiguous_matches'] for row in metrics)}
        direction_summary['occurrence_advantage'] = (
            direction_summary['matched']['occurrence_rate'] - direction_summary['unrelated']['occurrence_rate'])
        summary[direction] = direction_summary
    return summary


def generation_eligible(summary, entries):
    """Pre-registered N03 gate for any later prompt-hint generation; not a quality claim."""
    for direction in DIRECTIONS:
        matched = summary[direction]['matched']
        if (matched['sentences_with_candidates'] >= MIN_MATCHED_SENTENCES
                and matched['candidates'] >= MIN_TABLE_ENTRIES
                and matched['occurrence_rate'] >= MIN_MATCHED_OCCURRENCE
                and summary[direction]['occurrence_advantage'] >= MIN_MATCHED_ADVANTAGE
                and matched['source_coverage'] >= MIN_SOURCE_COVERAGE):
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('prepare',))
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--version', type=int, default=1)
    parser.add_argument('--panel-version', type=int, default=1)
    args = parser.parse_args()
    import memory_worker
    panel, panel_report = memory_worker.load_panel(args.panel_version)
    _, r5_preflight = b01_worker.load_panel()
    fit_rows, _ = parallel_fit_rows()
    tables, entries, alignment_summary = build_table(fit_rows)
    dev_rows = []
    for row in panel['rows']:
        source = row['source']  # bound and verified when the V100-only panel was built
        if sha_text(source) != row['source_sha256']:
            raise RuntimeError('development source identity mismatch')
        dev_rows.append({'direction': row['direction'], 'source': source, 'reference': row['reference'],
                         'group': row['group']})
    diagnostics = []
    for direction in DIRECTIONS:
        subset = [row for row in dev_rows if row['direction'] == direction]
        for index, row in enumerate(subset):
            unrelated = subset[(index + 1) % len(subset)]['source']
            result = occurrence_diagnosis(row['source'], row['reference'], tables[direction], unrelated)
            diagnostics.append({'direction': direction, 'group': row['group'], **result})
    summary = summarize_diagnosis(diagnostics)
    eligible = generation_eligible(summary, entries)
    out = ROOT / (BATCH % args.version)
    out.mkdir(mode=0o700, exist_ok=False)
    raw_path = out / 'lexicon-v100-only.json'
    b01_worker.write_new(raw_path, {'entries': entries, 'alignment': alignment_summary,
                                    'diagnostics': diagnostics})
    status = 'N03_LEXICAL_CANDIDATE_FOR_BOUNDED_GENERATION' if eligible else 'N03_NO_QUALIFIED_LEXICAL_MEMORY'
    report = {'status': status, 'source_commit': args.source_commit,
              'panel_sha256': panel_report['panel_sha256'],
              'r5_panel_sha256': r5_preflight['panel_sha256'],
              'raw_sha256': b01_worker.sha256_file(raw_path),
              'fit_rows': len(fit_rows), 'entries': len(entries),
              'entries_by_direction': {d: sum(e['translation_direction'] == d for e in entries) for d in DIRECTIONS},
              'alignment': alignment_summary, 'development_occurrence': summary,
              'eligible_for_generation': eligible,
              'generation_requests': 0, 'optimizer_updates': 0, 'trainable_parameters': 0,
              'token_memory': 'handled separately by N01/N02 with the frozen NGRAM table',
              'grapheme_memory': 'NFC + extended grapheme clusters with original offset mapping',
              'syllable_memory': 'NOT_RUN_NO_VALIDATED_BURMESE_SYLLABLE_SEGMENTER_OR_WEIGHTS',
              'poi_dictionary': 'NOT_USED_NO_ADMITTED_RELEASE',
              'thresholds': {'max_units': MAX_UNITS, 'support': MIN_SUPPORT, 'dominance': MIN_DOMINANCE,
                             'source_occurrence': MIN_SOURCE_OCCURRENCE,
                             'matched_sentences': MIN_MATCHED_SENTENCES,
                             'matched_occurrence': MIN_MATCHED_OCCURRENCE,
                             'matched_advantage': MIN_MATCHED_ADVANTAGE,
                             'source_coverage': MIN_SOURCE_COVERAGE},
              'scope': 'DEVELOPMENT_OCCURRENCE_DIAGNOSTIC_NOT_SEMANTIC_QUALITY',
              'promotion_eligible': False}
    b01_worker.write_new(out / 'result.json', report)
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    main()
