"""R38-R6 B03: minimal-difference contrast pairs built from the admitted training rows.

A pair is one training source with two translations: the ALT reference (the chosen
translation) and a corruption of it (the rejected one). The corruptions are the error
families the task names — a changed number, a swapped unit or time word, a substituted
entity, a reversed negation, an omitted clause or an added sentence, a dropped grammatical
particle — applied by rule to the reference text, so that `semantic_difference` and
`error_severity` are known by construction. No model output, development row or evaluation
reference is read: the added sentence of an "addition" pair is another training row's
reference.

The words the rules look for are not in this file. They sit in a lexicon record whose hash
the panel carries (`lexicon_sha256`). One pair per source: a unit or number error where the
text has one, else one of a time, an entity or a negation error drawn evenly, else a dropped
clause or particle, else an added sentence. Every choice is seeded from the row's token
record, so building the panel twice gives the same pairs.
"""
import hashlib
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent / 'b01') not in sys.path:
    sys.path.insert(0, str(HERE.parent / 'b01'))

import stage_rows

CATEGORIES = ('number', 'unit', 'time', 'entity', 'negation', 'omission', 'addition', 'grammar')
# Every corruption changes what the translation says, except the dropped particle, which
# only makes it ungrammatical: the classes of the semantic reviews (a wrong meaning is major).
SEVERITY = {category: 'major' for category in CATEGORIES}
SEVERITY['grammar'] = 'minor'
REFERENCE_ORIGIN, REJECTED_ORIGIN = 'ALT_REFERENCE', 'CORRUPTED_REFERENCE'
DIRECTIONS = stage_rows.DIRECTIONS
EOS = stage_rows.EOS
MAX_SEQUENCE = 512
ARABIC = '0123456789'
MYANMAR = ''.join(chr(c) for c in range(0x1040, 0x104A))
DIGITS = '[%s]+|[%s]+' % (ARABIC, MYANMAR)


def lexicon_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def number_edits(text):
    """Every digit run of the translation, with its last digit moved one step either way."""
    edits = []
    for match in re.finditer(DIGITS, text):
        run = match.group(0)
        digits = ARABIC if run[-1] in ARABIC else MYANMAR
        index = digits.index(run[-1])
        for step in (1, -1):
            edits.append({'start': match.start(), 'end': match.end(),
                          'replacement': run[:-1] + digits[(index + step) % 10],
                          'category': 'number', 'detail': 'last_digit_moved'})
    return edits


def swap_edits(text, rule, category):
    """Every match of a rule's pattern, replaced by each of the alternatives the rule gives
    for it (keyed by the match without its spaces)."""
    edits = []
    for match in re.finditer(rule['pattern'], text):
        # A pattern may match the space before its word; the word is what gets replaced.
        word = match.group(0)
        leading = word[:len(word) - len(word.lstrip())]
        for alternative in rule['swap'][re.sub(r'\s+', '', word)]:
            edits.append({'start': match.start(), 'end': match.end(),
                          'replacement': leading + alternative, 'category': category, 'detail': 'swap'})
    return edits


def template_edits(text, rule, category):
    """The first (or the last) match of a rule's pattern, rewritten by its replacement; a
    match that contains an excluded word is left alone."""
    matches = list(re.finditer(rule['pattern'], text))
    if not matches:
        return []
    match = matches[0] if rule.get('occurrence', 'first') == 'first' else matches[-1]
    if any(word in match.group(0) for word in rule.get('exclude', ())):
        return []
    return [{'start': match.start(), 'end': match.end(), 'replacement': match.expand(rule['replacement']),
             'category': category, 'detail': 'template'}]


def clauses(text, rule):
    """The clauses of a translation: (start, end, separator end) for every clause that a
    separator ends. The last clause, which the end mark closes, is not among them."""
    breaks, spans, start = list(re.finditer(rule['separator'], text)), [], 0
    for brake in breaks:
        spans.append((start, brake.start(), brake.end()))
        start = brake.end()
    return spans


def omission_edits(text, rule):
    """Dropping one clause that a separator ends, where the clause is long enough to carry
    meaning. The remaining text is joined as the rule says."""
    join, minimum = rule.get('join', ''), int(rule['min_chars'])
    edits = []
    for start, end, after in clauses(text, rule):
        if len(re.sub(r'\s', '', text[start:end])) < minimum:
            continue
        # The clause goes with the separator that ends it; where the two remaining sides
        # meet without a space, the rule's join is put in.
        head, tail = text[:start], text[after:]
        if not head:
            tail = tail.lstrip()          # the first clause went with the space that followed it
        if join and head and tail and head[-1] not in ' \t' and tail[0] not in ' \t':
            tail = join + tail
        edits.append({'start': 0, 'end': len(text), 'replacement': head + tail,
                      'category': 'omission', 'detail': 'clause_dropped'})
    return edits


def addition_edit(text, rule, donor):
    """Adding the whole translation of another training row (`donor`) as one more sentence
    after this one."""
    added = donor.strip()
    if len(re.sub(r'\s', '', added)) < int(rule['donor_min_chars']) or added == text.strip():
        return []
    body = text.rstrip()
    return [{'start': 0, 'end': len(text), 'replacement': body + rule.get('join', '') + added + text[len(body):],
             'category': 'addition', 'detail': 'sentence_added_from_another_training_row'}]


def corrupted(text, rule, rng, donor):
    """The chosen corruption of one translation and how many candidates each category had.
    A unit or number error where the text has one; else one of a time, an entity or a
    negation error, drawn evenly; else one of a dropped clause or particle; else a sentence
    added from another training row; None where nothing applies."""
    negation = [dict(edit, category='negation')
                for edit in swap_edits(text, rule['negation_swap'], 'negation')]
    for template in rule['negation_templates']:
        negation.extend(template_edits(text, template, 'negation'))
    found = {
        'number': number_edits(text),
        'unit': swap_edits(text, rule['unit'], 'unit'),
        'time': swap_edits(text, rule['time'], 'time'),
        'entity': swap_edits(text, rule['entity'], 'entity'),
        'negation': negation,
        'omission': omission_edits(text, rule['clause']),
        'addition': addition_edit(text, rule['clause'], donor),
        'grammar': [edit for template in rule.get('grammar_templates', ())
                    for edit in template_edits(text, template, 'grammar')]}
    counts = {name: len(edits) for name, edits in found.items()}
    for tier in (('unit', 'number'), ('time', 'entity', 'negation'), ('omission', 'grammar'), ('addition',)):
        open_ = [category for category in tier if found[category]]
        if open_:
            # In the first tier the order decides (a unit error is the more specific one);
            # elsewhere the category is drawn.
            category = open_[0] if tier[0] == 'unit' else rng.choice(open_)
            return rng.choice(found[category]), counts
    return None, counts


def apply(text, edit):
    return text[:edit['start']] + edit['replacement'] + text[edit['end']:]


def encode(tokenizer, text):
    """The token ids of a text, as the panel rows hold them (no special tokens)."""
    encoded = tokenizer.encode(text, add_special_tokens=False)
    return list(encoded.ids if hasattr(encoded, 'ids') else encoded)


def decode(tokenizer, ids):
    return tokenizer.decode(list(ids), skip_special_tokens=True)


def build_pairs(stage_train_rows, lexicon, tokenizer, *, seed=42):
    """One pair for every reference row of the frozen stage panel, in panel order.

    `stage_train_rows` holds the ALT reference rows (with their pools); `lexicon` maps a
    direction to its rules; `tokenizer` encodes the corrupted text. A row whose corrupted
    translation does not tokenize, equals its reference or exceeds the sequence bound is
    left without a pair and counted."""
    references = [dict(row) for row in stage_train_rows if row['origin'] == REFERENCE_ORIGIN]
    if len({row['token_record_sha256'] for row in references}) != len(references):
        raise ValueError('a source has two reference rows')
    # The text of a reference is its target tokens without the EOS that closes them.
    texts = {row['token_record_sha256']: decode(tokenizer, row['ids'][row['start']:-1])
             for row in references}
    # The donor of a row is the next row of its direction in a seeded order.
    order = list(references)
    random.Random(seed).shuffle(order)
    donors = {}
    for direction in DIRECTIONS:
        rows = [row for row in order if row['direction'] == direction]
        for index, row in enumerate(rows):
            donors[row['token_record_sha256']] = texts[rows[(index + 1) % len(rows)]['token_record_sha256']]
    pairs, rejected, skipped = [], {}, []
    for row in references:
        key = row['token_record_sha256']
        if row['ids'][-1] != EOS:
            raise ValueError('a reference row does not end with EOS')
        rng = random.Random(seed ^ int(key[:16], 16))
        edit, _ = corrupted(texts[key], lexicon[row['direction']], rng, donors[key])
        if edit is None:
            skipped.append({'token_record_sha256': key, 'direction': row['direction'], 'reason': 'no_rule_applies'})
            continue
        text = apply(texts[key], edit)
        target = encode(tokenizer, text) + [EOS]
        full = list(row['ids'][:row['start']]) + target
        if not text.strip() or len(full) > MAX_SEQUENCE or target == list(row['ids'][row['start']:]):
            skipped.append({'token_record_sha256': key, 'direction': row['direction'], 'reason': 'tokenization'})
            continue
        reference_ids = list(row['ids'][row['start']:])
        shared = next((i for i, (a, b) in enumerate(zip(target, reference_ids)) if a != b),
                      min(len(target), len(reference_ids)))
        record = {
            'ids': full, 'start': row['start'], 'direction': row['direction'],
            'group': 'CORRUPTED_' + row['group'], 'token_record_sha256': stage_rows.digest_ids(full),
            'pool': row['pool'], 'origin': REJECTED_ORIGIN, 'source_record_sha256': key,
            'rejected_text_sha256': stage_rows.text_sha256(text),
            'shared_prefix_with_reference': shared,
            'pair': {'semantic_difference': edit['category'], 'error_severity': SEVERITY[edit['category']],
                     'edit': edit['detail'], 'characters': len(edit['replacement'])}}
        rejected[key] = record
        pairs.append({'chosen': key, 'rejected': record['token_record_sha256'], 'direction': row['direction'],
                      'pool': row['pool'], 'semantic_difference': edit['category'],
                      'error_severity': SEVERITY[edit['category']], 'edit': edit['detail'],
                      'chosen_tokens': len(reference_ids), 'rejected_tokens': len(target),
                      'shared_prefix_with_reference': shared})
    categories = Counter((pair['direction'], pair['semantic_difference']) for pair in pairs)
    summary = {
        'sources': len(references), 'pairs': len(pairs), 'without_a_pair': len(skipped),
        'categories': {'%s:%s' % key: value for key, value in sorted(categories.items())},
        'severity': dict(sorted(Counter(pair['error_severity'] for pair in pairs).items())),
        'per_direction': {d: {
            'sources': sum(row['direction'] == d for row in references),
            'pairs': sum(pair['direction'] == d for pair in pairs),
            'major_pairs': sum(pair['direction'] == d and pair['error_severity'] == 'major'
                               for pair in pairs),
            'mean_chosen_tokens': (sum(pair['chosen_tokens'] for pair in pairs if pair['direction'] == d)
                                   / max(1, sum(pair['direction'] == d for pair in pairs))),
            'mean_rejected_tokens': (sum(pair['rejected_tokens'] for pair in pairs if pair['direction'] == d)
                                     / max(1, sum(pair['direction'] == d for pair in pairs)))}
                          for d in DIRECTIONS},
        'skipped': skipped}
    return pairs, rejected, summary
