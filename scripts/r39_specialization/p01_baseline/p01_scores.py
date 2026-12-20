"""P01: what every reading of a baseline shares. Torch-free: the flags, the scores and the tables
over stored records. A record is one generated row; its text and token ids stay on the V100.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
SCRIPTS = NODES.parent
for _p in (NODES, SCRIPTS / 'r38_r4' / 'l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import l02_eval  # noqa: E402  the project's chrF++

# a row is flagged as stuck words when its longest run without a space passes this over the reference
STUCK_FLOOR, STUCK_HEADROOM = 16, 6


def wrapped_in_backticks(text):
    """An answer the model wrapped in a pair of backticks, as the prompt shows the source."""
    return len(text) > 2 and text.startswith('`') and text.endswith('`')


def longest_run(text):
    """The most characters in a row of text without a space."""
    return max((len(part) for part in text.split()), default=0)


def stuck_words(text, reference):
    """Words run together: a stretch without a space far longer than the reference ever has."""
    return longest_run(text) > max(STUCK_FLOOR, longest_run(reference) + STUCK_HEADROOM)


def segment_statistics(hypothesis, reference):
    """The match statistics of one sentence, as analyze.py of R39-D01 sums them for a corpus score."""
    orders = range(1, l02_eval.WORD_ORDER + 1)
    hyp = l02_eval._char_ngrams(hypothesis, l02_eval.CHAR_ORDER)
    hyp += [l02_eval._word_ngrams(l02_eval._remove_punctuation(hypothesis), n) for n in orders]
    ref = l02_eval._char_ngrams(reference, l02_eval.CHAR_ORDER)
    ref += [l02_eval._word_ngrams(l02_eval._remove_punctuation(reference), n) for n in orders]
    return [value for h, r in zip(hyp, ref) for value in l02_eval._match_statistics(h, r)]


def corpus_chrfpp(statistics):
    """The corpus-level chrF++ of a direction: the statistics summed, then one score."""
    return l02_eval._f_score([sum(column) for column in zip(*statistics)])


def sacrebleu_sentence_mean(hypotheses, references):
    """The mean sentence score through sacrebleu, when it is installed; None otherwise. The corpus call of
    sacrebleu 2.6.0 on the V100 returned the first segment's score for corpora of 2 and 96 segments, so
    the corpus-level reading is the project statistic only."""
    try:
        import sacrebleu
    except ImportError:
        return None
    return sum(sacrebleu.sentence_chrf(h, [r], word_order=2).score for h, r in zip(hypotheses, references)) / len(hypotheses)


def score(record, reference):
    """Add to a record what is read from its text against the reference."""
    text = record['text']
    record.update(chrfpp=l02_eval.chrfpp(text, reference),
                  digit_multiset_diff=l02_eval.digit_multiset_diff(text, reference),
                  wrapped_in_backticks=wrapped_in_backticks(text),
                  longest_run=longest_run(text),
                  reference_longest_run=longest_run(reference),
                  text_sha256=l02_eval.text_sha256(text), reference_sha256=l02_eval.text_sha256(reference))
    record['stuck_words'] = record['direction'] == 'zh-my' and stuck_words(text, reference)
    return record


def mean(values):
    return sum(values) / len(values)


def table(records):
    """One set of scored records of one direction: scores, how the rows ended, flags, speed."""
    if not records:
        return {'rows': 0}
    decode_tokens = sum(r['new_tokens'] - 1 for r in records)
    decode_seconds = sum(r['decode_s'] for r in records)
    statistics = [segment_statistics(r['text'], r['text_reference']) for r in records]
    return {
        'rows': len(records), 'new_tokens': sum(r['new_tokens'] for r in records),
        'chrfpp_sentence_mean': mean([r['chrfpp'] for r in records]),
        'chrfpp_corpus': corpus_chrfpp(statistics),
        'sacrebleu_sentence_mean': sacrebleu_sentence_mean([r['text'] for r in records], [r['text_reference'] for r in records]),
        'ended_by_the_end_token': sum(r['finish'] == 'eos' for r in records),
        'hit_the_budget': sum(r['finish'] == 'budget' for r in records),
        'empty_answers': sum(not r['text'].strip() for r in records),
        'digit_multiset_differs': sum(r['digit_multiset_diff'] for r in records),
        'wrapped_in_backticks': sum(r['wrapped_in_backticks'] for r in records),
        'stuck_words': sum(r['stuck_words'] for r in records),
        'longest_run_mean': mean([r['longest_run'] for r in records]),
        'reference_longest_run_mean': mean([r['reference_longest_run'] for r in records]),
        'decode_tokens_per_second': decode_tokens / decode_seconds if decode_seconds > 0 else None,
        'prefill_ms_per_token': 1000 * sum(r['prefill_s'] for r in records) / max(1, sum(r['prompt_tokens'] for r in records)),
        'seconds_per_row': mean([r['wall_s'] for r in records]),
    }


def tables(records):
    """All the rows and the SCREEN-64 rows, each by direction."""
    out = {}
    for name, chosen in (('all', records), ('screen', [r for r in records if r['screen']])):
        out[name] = {direction: table([r for r in chosen if r['direction'] == direction]) for direction in common.DIRECTIONS}
    return out
