"""R38-R7 A01: specialized Dataset Factory on the pinned ALT train split.

The R5 adapter trained on 110 ALT rows (4,232 supervised my-zh tokens against 35,412 zh-my
tokens). This factory mines the unused part of the ALT train split (18,088 aligned
Chinese-Burmese sentences) into six capability pools of 50 pairs each: 600 directional rows
in the first batch. It is CPU-only; the dataset with text and token ids stays on the V100 and
Google Drive, and the manifest holds counts, cue statistics and hashes.

Rules fixed on 2026-12-17, before mining:
  * a candidate is a train-split sentence that no earlier ALT-derived batch used (sentence ids
    collected mechanically from the cache), whose article has no earlier evaluation sentence,
    that passes the quality filter and fits 512 tokens in both directions;
  * every exclusion is recorded by identity (sentence id or text hash);
  * a sentence joins at most one pool and at most two sentences of one article are used;
  * no training sentence is an exact or near-duplicate (trigram Jaccard >= 0.80, either
    language) of any research evaluation text: the R38-R1 contract rows, the R6.1 development
    panel and the R7 development panels.
Cue words are written as Unicode escapes only. Torch-free.
"""
import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import textutil

BATCH = 'r38-r7-a01-dataset-v%d'
STATUS = 'R38_R7_A01_DATASET_BUILT'
SCOPE = 'R38_R7_TRAINING_DATA_NOT_AN_EVALUATION_ASSET'
EOS = 120025
MAX_SEQUENCE = 512
SEED = 20261217
RARE_DF = 3                 # a token seen in at most this many candidate sentences is rare
PER_ARTICLE = 2
LONG_CHARS = 120
PAIRS_PER_POOL = 50         # 600 directional rows: six pools, fifty pairs, two directions
DIRECTIONS = ('my-zh', 'zh-my')
POOLS = ('rare_word_loanword', 'entity_poi', 'number_time_unit', 'negation_roles',
         'long_sentence', 'general_retention')
CONTRACT = (HERE.parents[2] / 'docs/research/r38-r1/a01/final-research-contract.json',
            'd21df01a7c2e625d0c6d2706ac6c14230819ce6ebf0ac264e19bbab78051ecc0')
R61_PANEL = textutil.ROOT / 'r38-r6-1-panel-v1/panel.json'
PROJECTION = textutil.ROOT / 'r38-r1-a01-quota-v1/quota-public-projection.json'
# Cue patterns. Chinese: negation, role and relation markers, place and organization words,
# units. Burmese: only multi-character words whose meaning is unambiguous.
NEGATION = re.compile('\u4e0d|\u6ca1|\u65e0|\u672a|\u52ff|\u83ab|\u975e(?![\u5e38\u6d32\u51a1])'
                      '|\u5426(?:\u5b9a|\u8ba4|\u51b3)'
                      '|(?<![\u5206\u533a\u5dee\u7ea7\u8bc6\u7c7b\u6027\u5224\u9274\u8fa8\u6d3e\u7279])'
                      '\u522b(?![\u4eba\u5904\u7684\u662f]|$)')
MY_NEGATION = ('\u1019\u101f\u102d\u102f\u1000', '\u101c\u1030\u1004\u1031\u1000')
ROLE = re.compile('\u7ed9|\u544a\u8bc9|\u9001|\u6559|\u95ee(?!\u9898)|\u5e2e|\u8ba9|\u88ab|\u628a'
                  '|\u6bd4(?![\u5982\u8d5b])|\u6700|\u66f4')
MY_ROLE = ('\u1000\u102f\u1004\u103a', '\u1015\u1036', '\u1015\u103c', '\u101c\u1031\u1000',
           '\u1019\u1031\u1000', '\u101c\u1031\u102c\u1004\u103a', '\u1019\u103c\u1019\u103a',
           '\u1015\u102d\u1014\u103a\u1000', '\u101c\u101c\u1031\u102c\u1004\u103a')
ENTITY = re.compile('\u7701|\u5e02|\u533a|\u53bf|\u9547|\u6751|\u8def|\u8857|\u56fd|\u533b\u9662'
                    '|\u5b66\u6821|\u5927\u5b66|\u516c\u53f8|\u7ad9|\u673a\u573a|\u5bfa|\u5e99'
                    '|\u6559\u5802|\u516c\u56ed|\u94f6\u884c')
MY_ENTITY = ('\u1018\u103c\u1019\u103a', '\u1000\u102d\u1000\u101c\u103a\u1015\u102c\u1004\u103a',
             '\u1000\u102f\u1004\u108f\u1004\u1080\u1004\u103a\u101b\u1031',
             '\u1015\u103c\u1000\u1000\u103a\u101c\u102c\u1004\u103a\u1019\u103a',
             '\u101b\u1000\u103c\u1014\u103a\u1004\u103a', '\u1001\u102f\u1000\u102f\u1015\u102c\u1004\u103a',
             '\u1005\u102d\u102f\u1004\u108f', '\u101c\u1019\u103a', '\u1005\u1002\u102f\u1004\u103a',
             '\u1000\u1002\u102d\u1010\u102f\u1004\u108f\u1004\u1080\u1004\u103a\u101b\u1031',
             '\u1010\u1014\u103a')
UNIT = re.compile('\u5e74|\u6708|\u65e5|\u53f7|\u70b9|\u5206|\u79d2|\u5757|\u5143|\u5c81|\u6b21'
                  '|\u65a4|\u7c73|\u516c\u91cc|\u7b2c\u4e00|\u4e07|\u767e|\u5343|\u4e24|\u4e09')
DIGITS = re.compile(r'[0-9\u1040-\u1049]+')
HAN = re.compile(r'[\u3400-\u9fff]')
MYANMAR = re.compile(r'[\u1000-\u109f]')
LATIN = re.compile(r'[A-Za-z]{2,}')
JUNK = re.compile(r'https?://www\.|www\.|\.com|\.net|\.org|==|\|', re.I)


def sha(value):
    return textutil.sha(value)


def quality(source, target):
    """Rejection reasons of one ALT sentence pair (zh, my)."""
    reasons = []
    zh, my = source.strip(), target.strip()
    if not zh or not my:
        reasons.append('empty')
    if len(zh) < 6 or len(my) < 8 or len(zh) > 400 or len(my) > 500:
        reasons.append('length')
    if not HAN.search(zh) or not MYANMAR.search(my):
        reasons.append('script')
    if JUNK.search(zh) or JUNK.search(my):
        reasons.append('junk')
    ratio = len(my) / max(len(zh), 1)
    if not 0.5 <= ratio <= 12:
        reasons.append('length_ratio')
    if sorted(numerals(zh)) != sorted(numerals(my)):
        reasons.append('digits_differ')
    return reasons


def numerals(text):
    """The numbers of a text, Burmese digits mapped to Arabic ones."""
    return [''.join(chr(ord(c) - 0x1040 + 48) if 0x1040 <= ord(c) <= 0x1049 else c for c in run)
            for run in DIGITS.findall(text)]


def count(pattern, text):
    return len(pattern.findall(text))


def words(text, table):
    return sum(text.count(word) for word in table)


def features(zh, my, rare):
    """Capability scores of one accepted pair; `rare` is the number of its rare tokens."""
    return {
        'negation': count(NEGATION, zh) + words(my, MY_NEGATION),
        'role': count(ROLE, zh) + words(my, MY_ROLE),
        'entity': count(ENTITY, zh) + words(my, MY_ENTITY) + 2 * len(LATIN.findall(zh + my)),
        'number': len(DIGITS.findall(zh)) + len(DIGITS.findall(my)) + count(UNIT, zh),
        'rare': rare,
        'chars': len(zh) + len(my)}


def score(pool, item):
    """Higher is better inside a pool; equal scores keep the sentence-id order."""
    f = item['features']
    if pool == 'number_time_unit':
        return (min(f['number'], 6), f['rare'] > 0)
    if pool == 'negation_roles':
        return (min(f['negation'], 3), min(f['role'], 4))
    if pool == 'entity_poi':
        return (min(f['entity'], 5),)
    if pool == 'rare_word_loanword':
        return (min(f['rare'], 6), f['negation'] + f['role'] > 0)
    if pool == 'long_sentence':
        return (min(f['chars'], 260),)
    return (int(hashlib.blake2b((str(SEED) + item['id']).encode(), digest_size=8).hexdigest(), 16),)


POOL_FEATURE = {'number_time_unit': 'number', 'negation_roles': 'negation', 'entity_poi': 'entity',
                'rare_word_loanword': 'rare'}


def admits(pool, item):
    f = item['features']
    if pool in POOL_FEATURE:
        return f[POOL_FEATURE[pool]] > 0
    if pool == 'long_sentence':
        return f['chars'] >= LONG_CHARS
    return not (f['negation'] or f['entity'] or f['number'])


def select(candidates, quota):
    """One pass per pool in the fixed pool order; a sentence joins at most one pool and an
    article at most PER_ARTICLE sentences. Candidates arrive in sentence-id order and the
    sort is stable, so equal scores keep that order."""
    article_count, used, chosen = Counter(), set(), {}
    for pool in POOLS:
        ordered = sorted((c for c in sorted(candidates, key=lambda c: c['id'])
                          if c['id'] not in used and admits(pool, c)),
                         key=lambda c: score(pool, c), reverse=True)
        picked = []
        for candidate in ordered:
            if article_count[candidate['article']] >= PER_ARTICLE:
                continue
            picked.append(candidate)
            used.add(candidate['id'])
            article_count[candidate['article']] += 1
            if len(picked) == quota:
                break
        chosen[pool] = picked
    return chosen


def base_id(source_id):
    """The ALT sentence of a contract id: `ALT:SNT.a.n`, `ALT:t:SNT.a.n` or a `-k` variant."""
    sentence = source_id.split(':', 1)[1]
    sentence = sentence[2:] if sentence.startswith('t:') else sentence
    return re.sub(r'-\d+$', '', sentence)


def used_alt_ids(path, contract):
    """Sentence ids every earlier ALT-derived batch used: every SNT id in any json or jsonl
    file of the cache outside the protected directories, plus the fit rows of the contract
    (their ids are authority even where no scanned file names them)."""
    scanned = set(re.findall(r'SNT\.\d+\.\d+', Path(path).read_text()))
    fit = {base_id(r['source_id']) for r in contract['rows'] if r['source_corpus'] == 'ALT'}
    if not fit:
        raise RuntimeError('the contract has no ALT fit rows')
    return scanned | fit, {'scanned': len(scanned), 'fit_rows': len(fit),
                           'fit_rows_named_in_scan': len(fit & scanned)}


def evaluation_index(contract, lines, projection, panel_rows):
    """Normalized texts of every non-protected research evaluation row."""
    if any(r.get('protected') for r in contract['rows']):
        raise RuntimeError('the contract holds a protected row; it is not read here')
    texts = []
    for row in contract['rows']:
        entry = dict(row, id=row['source_id'].split(':', 1)[1])
        if row['source_corpus'] == 'OmniL2L':
            source, reference = csv_texts(entry, lines)
        elif row['source_corpus'] == 'TICO19':
            bound = [item for item in projection if item.get('group') == row['group']]
            if len(bound) != 1:
                raise RuntimeError('a bound TICO19 row is not in the public projection')
            source, reference = bound[0]['source'], bound[0]['reference']
        else:
            continue                       # ALT fit rows are excluded by sentence id
        if sha(source) != row['source_sha256'] or sha(reference) != row['reference_sha256']:
            raise RuntimeError('a contract row does not match its source: %s' % row['group'])
        texts.append((row['group'], source, reference))
    for row in panel_rows:
        texts.append((row['group'], row['source'], row['reference']))
    return texts


def csv_texts(entry, lines):
    number = int(entry['id'])               # the contract id is the 1-based line of the CSV
    line = lines[number - 1]
    first, second = entry['direction'].split('-')
    return line['burmese' if first == 'my' else 'chinese'].strip(), \
        line['chinese' if second == 'zh' else 'burmese'].strip()


def known_index(evaluation, zh, my, used):
    """The near-duplicate index of everything a new training sentence must stay away from:
    every research evaluation text and every earlier ALT training sentence."""
    entries = [(group, textutil.normalize(text)) for group, source, reference in evaluation
               for text in (source, reference)]
    entries += [('ALT:' + key, textutil.normalize(text)) for key in sorted(used & set(zh))
                for text in (zh[key], my[key])]
    return textutil.NearDuplicates(entries)


def contract_hashes(contract):
    """Normalized text hashes bound by the research contract, every role."""
    return {r[k] for r in contract['rows']
            for k in ('source_normalized_sha256', 'target_normalized_sha256') if k in r}


def near_evaluation(zh, my, hashes, index):
    """Whether a training pair is an exact or near-duplicate of an evaluation text."""
    for text in (zh, my):
        normalized = textutil.normalize(text)
        if sha(normalized) in hashes or index.matches(normalized):
            return True
    return False


def token_rare(tokens, frequency):
    """Rare tokens with letter or digit content."""
    return [t for t in tokens if frequency[t] <= RARE_DF and any(c.isalnum() for c in t.strip('\u2581'))]


def build(args):
    """The dataset and its manifest; run on the V100 CPU with the pinned tokenizer."""
    import csv
    import io
    import transformers
    sys.path.insert(0, str(HERE.parents[1] / 'r38_r5' / 'b01'))
    import b01_worker
    os.umask(0o077)
    raw = CONTRACT[0].read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONTRACT[1]:
        raise RuntimeError('research contract drift')
    contract = json.loads(raw)
    zh, my, split_of = textutil.load_alt()
    used, used_report = used_alt_ids(args.used_ids, contract)
    evaluation_articles = {key.split('.')[1] for key in zh
                           if split_of[key] == 'dev' and key in used}
    csv_raw = (textutil.ROOT / 'r38-r1-a01-data-v1/burmese-chinese.csv').read_bytes()
    lines = list(csv.DictReader(io.StringIO(csv_raw.decode('utf-8-sig'))))
    panels_a03 = HERE.parent / 'a03' / 'panels.py'
    sys.path.insert(0, str(panels_a03.parent))
    import panels
    a03, a03_preflight = panels.load_panels(args.panel_version)
    panel_rows = json.loads(R61_PANEL.read_bytes())['rows'] + a03['rows']
    evaluation = evaluation_index(contract, lines, json.loads(PROJECTION.read_bytes()), panel_rows)
    hashes, index = contract_hashes(contract), known_index(evaluation, zh, my, used)
    _, r5_preflight = b01_worker.load_panel()
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        r5_preflight['evidence']['tokenizer_host_path'], local_files_only=True, trust_remote_code=False)
    sys.path.insert(0, str(Path.home() / 'mt-pruning-platform'))
    from mtpruning.corpus import build_prompt

    excluded, candidates = Counter(), []
    for key in sorted(zh):
        reasons = quality(zh[key], my[key])
        if split_of.get(key) != 'train':
            excluded['not_train_split'] += 1
        elif key in used:
            excluded['earlier_alt_batch'] += 1
        elif key.split('.')[1] in evaluation_articles:
            excluded['earlier_evaluation_article'] += 1
        elif near_evaluation(zh[key], my[key], hashes, index):   # evaluation rows and earlier training rows
            excluded['near_duplicate_of_evaluation'] += 1
        elif reasons:
            excluded['quality:' + reasons[0]] += 1
        else:
            candidates.append({'id': key, 'article': key.split('.')[1], 'zh': zh[key], 'my': my[key]})
    frequency, tokens_of = Counter(), {}
    for item in candidates:
        tokens_of[item['id']] = tokenizer.tokenize(item['zh']) + tokenizer.tokenize(item['my'])
        frequency.update(set(tokens_of[item['id']]))
    for item in candidates:
        item['features'] = features(item['zh'], item['my'], len(token_rare(tokens_of[item['id']], frequency)))

    def encode(item, direction):
        first, second = direction.split('-')
        source, target = (item['my'], item['zh']) if first == 'my' else (item['zh'], item['my'])
        prompt, _ = build_prompt(first, second, source)
        prefix = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=True,
                                               add_generation_prompt=True, return_dict=True)['input_ids']
        response = tokenizer.encode(target, add_special_tokens=False) + [EOS]
        return source, target, list(prefix), response

    lengths = {item['id']: [len(encode(item, d)[2]) + len(encode(item, d)[3]) for d in DIRECTIONS]
               for item in candidates}
    fit = [item for item in candidates if max(lengths[item['id']]) <= MAX_SEQUENCE]
    excluded['sequence_too_long'] = len(candidates) - len(fit)
    chosen = select(fit, args.pairs_per_pool)
    rows, number = [], 0
    for pool in POOLS:
        for item in chosen[pool]:
            number += 1
            facts = {'numbers': numerals(item['zh'] + item['my']), 'negation_cues': item['features']['negation'],
                     'entity_cues': item['features']['entity'], 'rare_tokens': item['features']['rare']}
            for direction in DIRECTIONS:
                source, target, prefix, response = encode(item, direction)
                full = prefix + response
                rows.append({
                    'sample_id': 'R7A01-%s-%04d' % (pool, number),
                    'semantic_family_id': 'ALT:' + item['article'], 'source': source, 'target': target,
                    'direction': direction, 'domain': 'ALT-web', 'capability': pool,
                    'difficulty': 1 + (item['features']['negation'] > 0) + (item['features']['chars'] > 120),
                    'key_facts': facts, 'contrast_targets': [],
                    'provenance': {'corpus': 'ALT-Parallel-Corpus-20191206', 'sentence_id': item['id'],
                                   'article': item['article'], 'split': 'train'},
                    'source_identity': {'source_sha256': sha(source), 'target_sha256': sha(target),
                                        'source_normalized_sha256': sha(textutil.normalize(source)),
                                        'target_normalized_sha256': sha(textutil.normalize(target))},
                    'quality_check': {'reasons': [], 'digits_agree': True},
                    'split': 'train', 'ids': full, 'start': len(prefix), 'response_ids': response,
                    'token_record_sha256': textutil.sha(textutil.canon(full))})
    out = textutil.ROOT / (BATCH % args.version)
    out.mkdir(mode=0o700, exist_ok=False)
    raw_rows = json.dumps({'rows': rows}, ensure_ascii=False, sort_keys=True).encode('utf-8')
    (out / 'train.json').write_bytes(raw_rows)
    pairs = {d: len([r for r in rows if r['direction'] == d]) for d in DIRECTIONS}
    manifest = {
        'status': STATUS, 'batch': out.name, 'source_commit': args.source_commit, 'scope': SCOPE,
        'alt': textutil.ALT, 'contract_sha256': CONTRACT[1],
        'omnil2l_csv_sha256': hashlib.sha256(csv_raw).hexdigest(),
        'r61_panel_sha256': textutil.sha256_file(R61_PANEL),
        'a03_panels_sha256': a03_preflight['panel_sha256'],
        'used_ids_file_sha256': textutil.sha256_file(args.used_ids),
        'train_sha256': hashlib.sha256(raw_rows).hexdigest(), 'train_bytes': len(raw_rows),
        'source_hashes': {name: textutil.sha256_file(HERE.parent / name)
                          for name in ('a01/dataset_factory.py', 'textutil.py')},
        'candidate_sentences': len(candidates), 'fit_sentences': len(fit),
        'excluded': dict(sorted(excluded.items())), 'used_alt_sentences': len(used), 'used_ids_report': used_report,
        'evaluation_texts_indexed': len(index.sizes),
        'rules': {'pairs_per_pool': args.pairs_per_pool, 'per_article_cap': PER_ARTICLE,
                  'rare_token_df_max': RARE_DF, 'long_sentence_min_chars': LONG_CHARS,
                  'max_sequence_tokens': MAX_SEQUENCE, 'seed': SEED},
        'rows': len(rows), 'pairs': sum(len(v) for v in chosen.values()),
        'rows_per_direction': pairs,
        'pools': {p: {'pairs': len(chosen[p]),
                      'rows': sum(r['capability'] == p for r in rows),
                      'supervised_tokens': {d: sum(len(r['response_ids']) for r in rows
                                                    if r['capability'] == p and r['direction'] == d)
                                            for d in DIRECTIONS}}
                  for p in POOLS},
        'supervised_tokens': {d: sum(len(r['response_ids']) for r in rows if r['direction'] == d)
                              for d in DIRECTIONS},
        'articles': len({r['semantic_family_id'] for r in rows}),
        'max_sequence': max(len(r['ids']) for r in rows),
        'tokenizer_sha256': r5_preflight['evidence'].get('tokenizer_json_sha256'),
        'authority': 'ALT train split under the R38-R7 task and the Owner decision of 2026-12-15',
        'not_read': ['Native200', 'FINAL_NEW', 'ISSUE_13', 'protected rows'],
        'promotion_eligible': False}
    (out / 'manifest.json').write_bytes(json.dumps(manifest, sort_keys=True, indent=1).encode())
    return manifest


def load_dataset(version):
    """A built dataset, verified against its manifest; raw rows stay on the V100."""
    out = textutil.ROOT / (BATCH % version)
    manifest = json.loads((out / 'manifest.json').read_bytes())
    if manifest['status'] != STATUS or textutil.sha256_file(out / 'train.json') != manifest['train_sha256']:
        raise RuntimeError('A01 dataset drift')
    for name, expected in manifest['source_hashes'].items():
        if textutil.sha256_file(HERE.parent / name) != expected:
            raise RuntimeError('A01 source drift: ' + name)
    return json.loads((out / 'train.json').read_bytes())['rows'], manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--version', type=int, required=True)
    parser.add_argument('--panel-version', type=int, required=True)
    parser.add_argument('--used-ids', required=True)
    parser.add_argument('--pairs-per-pool', type=int, default=PAIRS_PER_POOL)
    args = parser.parse_args()
    print(json.dumps(build(args), sort_keys=True, indent=1))


if __name__ == '__main__':
    main()
