"""R38-R7 A03: build the four development panels on the V100 CPU.

Usage: build_panels.py --source-commit COMMIT --version N [--exposure-hits FILE]

The frozen selection (panels.py) runs over the authored labels. The text of every adequate
candidate comes from the pinned CSV and is checked by sha256. Each candidate is then checked
against every sentence of the pinned ALT train split, the only corpus R7 trains on: an exact
or near-duplicate in either language (which includes the reverse direction) removes the
candidate before the selection. Tokenization follows the R6.1 panel and is proven bitwise
on four of its rows. A cache-wide scan must show that no earlier batch used any candidate.
`panels.json` holds text and token ids and stays on the V100; `preflight.json` and
`manifest.json` hold hashes, labels and counts only.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent, HERE.parents[1] / 'r38_r5' / 'b01', HERE.parents[1] / 'r38_r6_1'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import panels
import textutil

R61_PANEL = textutil.ROOT / 'r38-r6-1-panel-v1/panel.json'
MIN_CAP, HEADROOM, MAX_CAP = 64, 48, 384      # the cap rule of the R38-R6 final comparison
NATIVE_CONTEXT = 2048
POOL_FILE = 'public-candidate-pool.json'       # the only earlier file that may name a candidate


def generation_cap(reference_tokens):
    return min(MAX_CAP, max(MIN_CAP, reference_tokens + HEADROOM))


def candidate_texts(labels):
    """(source, reference) of every adequate candidate from the pinned CSV, checked by sha256."""
    raw = (textutil.ROOT / panels.CSV[0]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != panels.CSV[1]:
        raise RuntimeError('OmniL2L CSV drift')
    lines = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    texts = {}
    for label in labels:
        if label['reference_quality'] != 'adequate':
            continue
        line = lines[label['row'] - 1]
        first, second = label['direction'].split('-')
        source, reference = line[panels.COLUMN[first]].strip(), line[panels.COLUMN[second]].strip()
        if (textutil.sha(source) != label['source_sha256']
                or textutil.sha(reference) != label['reference_sha256']):
            raise RuntimeError('candidate text does not match its label: row %d' % label['row'])
        texts[label['row']] = (source, reference)
    return texts


def isolated(labels, texts):
    """Candidates that are an exact or near-duplicate of an ALT train sentence."""
    zh, my, split_of = textutil.load_alt()
    index = textutil.NearDuplicates(
        [('%s:%s' % (lang, key), textutil.normalize(text))
         for lang, data in (('zh', zh), ('my', my))
         for key, text in data.items() if split_of[key] == 'train'])
    hits = {}
    for label in labels:
        found = []
        for text in texts.get(label['row'], ()):
            found.extend(index.matches(textutil.normalize(text)))
        if found:
            hits[label['row']] = sorted(found)
    return hits, len(zh)


def exposure(path):
    """The result of the cache-wide scan: no file but the candidate pool names a candidate."""
    if path is None:
        raise RuntimeError('the exposure scan is required')
    lines = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    foreign = [line for line in lines if not line.endswith('/' + POOL_FILE)]
    if foreign:
        raise RuntimeError('an earlier file names a candidate: %s' % foreign[:5])
    return {'hits': len(lines), 'pool_files_only': True, 'scan': 'sha256 of group and text hashes '
            'of the 384 candidates over every json/jsonl/ndjson file of the cache, excluding '
            'the protected final-evaluation directories'}


def tokenizer_factory():
    """The prompt builder of the pinned corpus module and the tokenizer of the R5 panel."""
    import transformers
    import b01_worker
    _, preflight = b01_worker.load_panel()
    eos = b01_worker.EOS
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        preflight['evidence']['tokenizer_host_path'], local_files_only=True, trust_remote_code=False)
    sys.path.insert(0, str(Path.home() / 'mt-pruning-platform'))
    from mtpruning.corpus import build_prompt

    def prompt_row(direction, source, reference):
        first, second = direction.split('-')
        prompt, _ = build_prompt(first, second, source)
        messages = [{'role': 'user', 'content': prompt}]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded['input_ids']
        direct = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=True,
                                               return_tensors='pt')['input_ids'][0].tolist()
        if ids != direct:
            raise RuntimeError('offset and direct chat tokenization differ')
        span = locate_span(rendered, source, encoded['offset_mapping'])
        response = tokenizer.encode(reference, add_special_tokens=False) + [eos]
        return {'ids': ids, 'start': len(ids), 'source_span': span, 'source': source,
                'reference': reference, 'response_ids': response, 'reference_tokens': len(response),
                'generation_cap': generation_cap(len(response)),
                'token_record_sha256': textutil.sha(textutil.canon(ids)),
                'prompt_token_sha256': textutil.sha(textutil.canon(ids))}

    return prompt_row


def locate_span(rendered, source, offsets):
    """The half-open token span of the exact source inside the rendered chat prompt (as R6.1)."""
    if not source or rendered.count(source) != 1:
        raise ValueError('the source is not exactly once in the rendered prompt')
    first, last = rendered.index(source), rendered.index(source) + len(source)
    tokens = [index for index, (start, end) in enumerate(offsets)
              if start < last and end > first and end > start]
    if not tokens or tokens != list(range(tokens[0], tokens[-1] + 1)):
        raise ValueError('the source does not map to one contiguous token span')
    return tokens[0], tokens[-1] + 1


def prove_tokenizer(prompt_row):
    """Rebuild four R6.1 rows and require the same prompt ids: one tokenizer for R6.1 and R7."""
    reference = json.loads(R61_PANEL.read_bytes())['rows']
    checked = 0
    for panel in ('dev-k', 'dev-c'):
        for direction in panels.DIRECTIONS:
            row = next(r for r in reference if r['panel'] == panel and r['direction'] == direction)
            built = prompt_row(direction, row['source'], row['reference'])
            if (built['ids'] != row['ids'][:row['start']]
                    or list(built['source_span']) != list(row['source_span'])):
                raise RuntimeError('the tokenizer path does not reproduce the R6.1 panel: %s %s'
                                   % (panel, direction))
            checked += 1
    return checked


def build(args):
    os.umask(0o077)
    labels = panels.load_labels()
    texts = candidate_texts(labels)
    hits, alt_train = isolated(labels, texts)
    selected = panels.select(labels, excluded=sorted(hits))
    scan = exposure(args.exposure_hits)
    prompt_row = tokenizer_factory()
    proved = prove_tokenizer(prompt_row)
    rows = []
    for label in selected:
        source, reference = texts[label['row']]
        built = prompt_row(label['direction'], source, reference)
        if built['start'] + built['generation_cap'] > NATIVE_CONTEXT:
            raise RuntimeError('a row exceeds the native context: %s' % label['group'])
        rows.append(dict(label, **built))
    rows = panels.validate(rows)
    out = textutil.ROOT / (panels.PANEL_BATCH % args.version)
    out.mkdir(mode=0o700, exist_ok=False)
    payload = {'rows': rows, 'r7': {'scope': panels.SCOPE, 'rule': 'panels.py select()'}}
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode('utf-8')
    (out / 'panels.json').write_bytes(raw)
    preflight = {
        'status': panels.PANEL_STATUS, 'source_commit': args.source_commit,
        'panel_batch': out.name, 'panel_sha256': hashlib.sha256(raw).hexdigest(),
        'labels_sha256': panels.LABELS[1], 'csv_sha256': panels.CSV[1],
        'source_hashes': {name: textutil.sha256_file(HERE.parent / name) for name in panels.SOURCES},
        'summary': panels.summarize(rows),
        'isolation': {'alt_train_sentences': alt_train, 'rule': 'normalized exact or character '
                       'trigram Jaccard >= %.2f in either language' % textutil.NEAR_DUPLICATE_JACCARD,
                       'adequate_candidates': len(texts), 'isolated_candidates': len(hits),
                       'isolated': hits, 'family_dropped': 'a family label shared by two adequate '
                       'candidates keeps the lower source hash'},
        'exposure': scan, 'tokenizer_proven_on_r61_rows': proved,
        'generation_requests': 0, 'optimizer_updates': 0, 'promotion_eligible': False}
    (out / 'preflight.json').write_bytes(json.dumps(preflight, sort_keys=True, indent=1).encode())
    (out / 'manifest.json').write_bytes(
        json.dumps(panels.manifest(rows, preflight), sort_keys=True, indent=1).encode('utf-8'))
    return preflight


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--version', type=int, required=True)
    parser.add_argument('--exposure-hits')
    args = parser.parse_args()
    print(json.dumps(build(args), sort_keys=True, indent=1))


if __name__ == '__main__':
    main()
