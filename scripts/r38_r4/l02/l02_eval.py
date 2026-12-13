"""L02 generation evaluator: pure-Python chrF++ (char6 word2 beta2) with the
same statistic path as sacrebleu 2.6 CHRF, plus digit multiset difference and
text identity hashes. A pure implementation is required because the pinned GPU
worker environment does not carry sacrebleu; equivalence is cross-checked
against sacrebleu in the CPU tests. No data loading or corpus authority.
"""
import collections
import hashlib
import re
import math

PUNCTS = set('!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~')
CHAR_ORDER = 6
WORD_ORDER = 2
BETA = 2.0


def _remove_punctuation(sent):
    """Same word/punctuation split as sacrebleu CHRF._remove_punctuation."""
    tokenized = []
    for w in sent.split():
        if len(w) == 1:
            tokenized.append(w)
        else:
            if w[-1] in PUNCTS:
                tokenized += [w[:-1], w[-1]]
            elif w[0] in PUNCTS:
                tokenized += [w[0], w[1:]]
            else:
                tokenized.append(w)
    return tokenized


def _char_ngrams(line, max_order):
    line = ''.join(line.split())
    counters = []
    for n in range(1, max_order + 1):
        counters.append(collections.Counter(line[i:i + n] for i in range(len(line) - n + 1)))
    return counters


def _word_ngrams(tokens, n):
    return collections.Counter(' '.join(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _match_statistics(hyp_ngrams, ref_ngrams):
    match_count, hyp_count = 0, 0
    for ng, count in hyp_ngrams.items():
        hyp_count += count
        if ng in ref_ngrams:
            match_count += min(count, ref_ngrams[ng])
    return [hyp_count if ref_ngrams else 0, sum(ref_ngrams.values()), match_count]


def _f_score(statistics):
    eps = 1e-16
    score = 0.0
    effective_order = 0
    factor = BETA ** 2
    avg_prec, avg_rec = 0.0, 0.0
    for i in range(CHAR_ORDER + WORD_ORDER):
        n_hyp, n_ref, n_match = statistics[3 * i:3 * i + 3]
        prec = n_match / n_hyp if n_hyp > 0 else eps
        rec = n_match / n_ref if n_ref > 0 else eps
        denom = factor * prec + rec
        score += ((1 + factor) * prec * rec / denom) if denom > 0 else eps
        if n_hyp > 0 and n_ref > 0:
            avg_prec += prec
            avg_rec += rec
            effective_order += 1
    if effective_order == 0:
        avg_prec = avg_rec = 0.0
    else:
        avg_prec /= effective_order
        avg_rec /= effective_order
    if avg_prec + avg_rec:
        score = (1 + factor) * avg_prec * avg_rec
        score /= (factor * avg_prec) + avg_rec
        return 100 * score
    return 0.0


def chrfpp(hypothesis, reference):
    """Sentence-level chrF++ matching CHRF(char_order=6, word_order=2, beta=2).sentence_score."""
    all_hyp = _char_ngrams(hypothesis, CHAR_ORDER)
    hwords = _remove_punctuation(hypothesis)
    all_hyp += [_word_ngrams(hwords, n) for n in range(1, WORD_ORDER + 1)]
    rwords = _remove_punctuation(reference)
    ref_stats = [_char_ngrams(reference, CHAR_ORDER) + [_word_ngrams(rwords, n) for n in range(1, WORD_ORDER + 1)]]
    best_stats, best_f = [], -1.0
    for ref_ngrams in ref_stats:
        stats = []
        for h, r in zip(all_hyp, ref_ngrams):
            stats.extend(_match_statistics(h, r))
        f = _f_score(stats)
        if f > best_f:
            best_f, best_stats = f, stats
    return best_f


def digit_multiset_diff(hypothesis, reference):
    return collections.Counter(re.findall(r'\d+', hypothesis)) != collections.Counter(re.findall(r'\d+', reference))


def text_sha256(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def score_texts(hypothesis, reference):
    value = chrfpp(hypothesis, reference)
    if not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError('invalid chrF++ value')
    return {'chrfpp': value, 'digit_multiset_diff': digit_multiset_diff(hypothesis, reference),
            'hypothesis_sha256': text_sha256(hypothesis), 'reference_sha256': text_sha256(reference)}


def score_token_ids(tokenizer, generated_ids, reference):
    """Score decoded output against an explicitly supplied text reference.

    Do not silently drop GGUF padding IDs unknown to the tokenizer.
    No data loading, panel selection, or authority is implied.
    Termination eligibility remains the existing Q00 caller's responsibility.
    """
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError('nonempty text reference required')
    ids = list(generated_ids)
    if any(type(i) is not int or i < 0 or tokenizer.id_to_token(i) is None for i in ids):
        raise ValueError('generated token outside tokenizer vocabulary')
    return score_texts(tokenizer.decode(ids, skip_special_tokens=True), reference)
