"""P01: are the HF weights, the GGUF files and the tokenizers what they are said to be, and what do
the two runtimes disagree on. CPU only; hashes about 34 GB.

  python -I -B scripts/r39_specialization/p01_baseline/p01_identity.py [--out NAME]

- HF weights: every file of the two directories against what Hugging Face lists at the pinned
  revision (sha256 of the LFS object, or the git blob id), read again here; the listing is retried,
  and if it cannot be read the pins the download of P02 wrote are used and named.
- Tokenizer: the six tokenizer files beside the HF weights against the files R39-D01 used for its
  GGUF arms (byte for byte) and against the pins of its plan.
- GGUF: the three official files against the sha256 and bytes of the R39-D01 plan, and their header
  against what that plan required of the server (architecture, token count, start and end token,
  nothing added around a prompt).
- Context, vocabulary and decoding as the HF config, the GGUF header and the native protocol each
  state them.
- The native runtime of R39-D01 (server binary, libraries, protocol) against its pins.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
SCRIPTS = NODES.parent
REPO = SCRIPTS.parent
for _p in (NODES, HERE.parent / 'p02_prepare', SCRIPTS / 'r39_dense', REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import dense_plan as plan  # noqa: E402
import verify_hf  # noqa: E402

NODE = 'P01'
PART = 'identity'
DOWNLOAD_PINS = '/home/cc/mt-ops/r39-r1/hf-pins.json'
TOKENIZER_FILES = plan.TOKENIZER_FILES
HEADER_OF_MODEL = {  # GGUF header keys read beside the ones the plan required
    'hy-mt3-1.8b': 'D18Q8', 'hy-mt3-7b': 'D7Q8'}
NATIVE_PROTOCOL = {'decoding': 'temperature 0, top-k 1, top-p 1, seed 0, prefix cache off, no penalty',
                   'context': plan.CONTEXT, 'eos': {arm: spec['eos'] for arm, spec in plan.ARMS.items()},
                   'vocabulary': {arm: plan.vocabulary(arm) for arm in plan.ARMS}}


def check_file(path, expected):
    """A local file against what the listing names: bytes, then the sha256 of an LFS file or the blob id."""
    path = Path(path)
    if not path.is_file():
        return {'status': 'MISSING'}
    row = {'bytes': path.stat().st_size}
    if expected.get('sha256'):
        row['sha256'] = common.sha256_file(path)
        good = row['sha256'] == expected['sha256']
    else:
        row['git_blob_sha1'] = verify_hf.blob_sha1(path)
        good = row['git_blob_sha1'] == expected.get('git_blob_sha1')
    row['status'] = 'VERIFIED' if good and row['bytes'] == expected['bytes'] else 'MISMATCH'
    return row


def hf_listing(repo, revision, attempts=6, pause=10):
    for attempt in range(attempts):
        try:
            return verify_hf.listing(repo, revision), None, attempt + 1
        except Exception as error:                     # the network to the hub resets at times
            last = '%s: %s' % (type(error).__name__, str(error)[:120])
            time.sleep(pause)
    return None, last, attempts


def hf_weights(base, model, repo, revision, fallback):
    listing, error, tries = hf_listing(repo, revision)
    source = 'the listing of the pinned revision, read now'
    if listing is None and Path(fallback).is_file():
        pins = common.read_json(fallback)
        listing, source = pins.get(model, {}).get('files'), 'the pins of the P02 download (%s)' % error
        if listing:
            listing = {path: dict(row, size=row['bytes']) for path, row in listing.items()}
    files = {}
    for name in verify_hf.WANTED:
        if listing is not None and name not in listing:
            files[name] = {'status': 'NOT_IN_REVISION'}      # a file of the other capacity only
            continue
        expected = None
        if listing and name in listing:
            row = listing[name]
            expected = {'bytes': row.get('size'), 'sha256': (row.get('lfs') or {}).get('oid'),
                        'git_blob_sha1': None if row.get('lfs') else row.get('oid')}
        files[name] = dict(check_file(Path(base) / model / name, expected or {}), expected_bytes=(expected or {}).get('bytes'),
                           pin_read=True if expected else False)
    in_revision = {name: row for name, row in files.items() if row['status'] != 'NOT_IN_REVISION'}
    weights = {name: row for name, row in in_revision.items() if name.endswith('.safetensors')}
    others = {name: row for name, row in in_revision.items() if not name.endswith('.safetensors')}
    return {'repo': repo, 'revision': revision, 'pins_from': source, 'listing_error': error if listing is None else None,
            'listing_tries': tries, 'not_in_revision': sorted(n for n, r in files.items() if r['status'] == 'NOT_IN_REVISION'),
            'weights': {name: {'status': row['status'], 'bytes': row.get('bytes'), 'sha256': row.get('sha256')} for name, row in weights.items()},
            'weights_status': 'VERIFIED' if weights and all(r['status'] == 'VERIFIED' for r in weights.values()) else 'NOT_VERIFIED',
            'weights_bytes': sum(r.get('bytes') or 0 for r in weights.values()),
            'tokenizer_files': {name: {'status': row['status'], 'sha256': row.get('sha256'), 'git_blob_sha1': row.get('git_blob_sha1')}
                                for name, row in others.items()},
            'tokenizer_files_status': 'VERIFIED' if others and all(r['status'] == 'VERIFIED' for r in others.values()) else 'NOT_VERIFIED'}


def tokenizer_identity(base, model, arm):
    """The tokenizer files beside the HF weights against those R39-D01 pinned and used for the GGUF arms."""
    spec = plan.ARMS[arm]
    native, pins, same = Path(plan.MODELS) / spec['tokenizer'], plan.TOKENIZER_PINS[model], {}
    for name in TOKENIZER_FILES:
        mine, theirs = Path(base) / model / name, native / name
        if not mine.is_file() or not theirs.is_file():
            same[name] = 'MISSING'
            continue
        mine_bytes, theirs_bytes = mine.read_bytes(), theirs.read_bytes()
        size, sha256, blob = pins[name]
        pinned = mine_bytes == theirs_bytes and len(theirs_bytes) == size and (
            plan.sha256_file(theirs) == sha256 if sha256 else verify_hf.blob_sha1(theirs) == blob)
        same[name] = 'IDENTICAL_AND_PINNED' if pinned else 'DIFFERENT'
    return {'native_directory': str(native), 'files': same,
            'status': 'IDENTICAL' if same and all(v == 'IDENTICAL_AND_PINNED' for v in same.values()) else 'DIFFERENT'}


def gguf_files():
    out = {}
    for arm, spec in plan.ARMS.items():
        path = plan.arm_paths(arm)['model']
        try:
            digest, size = plan.sha256_file(path), Path(path).stat().st_size
        except OSError as error:
            out[arm] = {'status': 'MISSING', 'error': str(error)[:120]}
            continue
        header = plan.gguf_metadata(path)
        expected = spec['gguf']
        agreed = {key: header.get(key) == value for key, value in expected.items()}
        scalars = {key: value for key, value in header.items()
                   if not isinstance(value, (list, dict)) and (key.startswith('general.') or 'context_length' in key
                                                               or 'block_count' in key or 'embedding_length' in key)}
        out[arm] = {'file': path, 'sha256': digest, 'bytes': size, 'repo': spec['repo'], 'revision': spec['revision'],
                    'status': 'VERIFIED' if digest == spec['model_sha256'] and size == spec['model_bytes'] else 'MISMATCH',
                    'header_agrees_with_the_plan': agreed, 'header': scalars,
                    'tokens': header.get('tokenizer.ggml.tokens')}
    return out


def runtime():
    root = Path(plan.ROOT)
    binary = {'path': plan.RUNTIME['binary']}
    try:
        binary.update(sha256=plan.sha256_file(root / plan.RUNTIME['binary']),
                      status='VERIFIED' if plan.sha256_file(root / plan.RUNTIME['binary']) == plan.RUNTIME['binary_sha256'] else 'MISMATCH')
    except OSError as error:
        binary.update(status='MISSING', error=str(error)[:100])
    libraries = {}
    for name, expected in plan.RUNTIME['libraries_sha256'].items():
        try:
            digest = plan.sha256_file(root / plan.RUNTIME['libraries'] / name)
            libraries[name] = 'VERIFIED' if digest == expected else 'MISMATCH'
        except OSError:
            libraries[name] = 'MISSING'
    protocol = Path(plan.RUNTIME['protocol'])
    try:
        protocol_status = 'VERIFIED' if plan.sha256_file(protocol) == plan.RUNTIME['protocol_sha256'] else 'MISMATCH'
    except OSError:
        protocol_status = 'MISSING'
    everything = [binary['status'], protocol_status] + list(libraries.values())
    return {'binary': binary, 'libraries': libraries, 'protocol': {'path': str(protocol), 'status': protocol_status},
            'status': 'VERIFIED' if all(v == 'VERIFIED' for v in everything) else 'NOT_VERIFIED'}


def configs(base, model, arm, gguf):
    """What the HF config, the GGUF header and the native protocol each say about the model."""
    config = common.read_json(Path(base) / model / 'config.json')
    generation = common.read_json(Path(base) / model / 'generation_config.json')
    header = gguf[arm].get('header', {})
    layers = {key: value for key, value in header.items() if 'block_count' in key}
    width = {key: value for key, value in header.items() if 'embedding_length' in key}
    context = {key: value for key, value in header.items() if 'context_length' in key}
    return {
        'hf_config': {key: config.get(key) for key in ('architectures', 'model_type', 'num_hidden_layers', 'hidden_size',
                                                       'num_attention_heads', 'num_key_value_heads', 'vocab_size',
                                                       'max_position_embeddings', 'torch_dtype', 'tie_word_embeddings')},
        'hf_rope': config.get('rope_scaling'),
        'hf_generation_config': generation,
        'gguf_header': {'layers': layers, 'width': width, 'context_length': context, 'tokens': gguf[arm].get('tokens')},
        'native_protocol': NATIVE_PROTOCOL,
        'agreement': {
            'layers': bool(layers) and all(v == config.get('num_hidden_layers') for v in layers.values()),
            'width': bool(width) and all(v == config.get('hidden_size') for v in width.values()),
            'vocabulary': gguf[arm].get('tokens') == config.get('vocab_size'),
            'context_stated': {'hf_max_position_embeddings': config.get('max_position_embeddings'),
                               'gguf_context_length': context, 'native_server_context': plan.CONTEXT},
        },
        'decoding_differences': {
            'sampling': 'the HF generation_config ships do_sample true (temperature %s, top_k %s, top_p %s); the native '
                        'protocol and the HF baseline of this node decode greedily'
                        % (generation.get('temperature'), generation.get('top_k'), generation.get('top_p')),
            'repetition_penalty': 'the HF generation_config ships %s; the native protocol has none and the HF baseline '
                                  'sets 1.0' % generation.get('repetition_penalty'),
            'end_tokens': 'HF lists %s; the native server stopped on %s' % (generation.get('eos_token_id'), plan.ARMS[arm]['eos']),
        },
    }


def run(out_name='identity.json', base='/home/cc/.cache/mt-pruning/r39-r1-hf'):
    gguf = gguf_files()
    models = {}
    for model, (repo, revision) in verify_hf.MODELS.items():
        arm = HEADER_OF_MODEL[model]
        models[model] = dict(hf_weights(base, model, repo, revision, DOWNLOAD_PINS),
                             tokenizer_against_r39_d01=tokenizer_identity(base, model, arm),
                             config=configs(base, model, arm, gguf))
    value = {
        'node': NODE, 'part': PART, 'status': 'RECORDED', 'recorded_at': common.now(), 'operator': budget_operator(),
        'code_commit': common.git('rev-parse', 'HEAD'), 'code_sha256': common.code_sha256(['p01_baseline/p01_identity.py']),
        'host': common.host_facts(), 'hf_base': base, 'models': models, 'gguf': gguf, 'native_runtime': runtime(),
        'not_established': 'that the GGUF conversion preserves the HF weights: identity is shown by the hashes of each '
                           'side against its publisher, by the header, and by what the baseline reads show',
        'scope': 'R39_DENSE_R1_P01_IDENTITY_OF_HF_GGUF_AND_TOKENIZERS',
    }
    return value, common.write_new(common.RESULTS / NODE / out_name, value)


def budget_operator():
    sys.path.insert(0, str(HERE))
    import p01_budget
    return p01_budget.OPERATOR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='identity.json')
    parser.add_argument('--base', default='/home/cc/.cache/mt-pruning/r39-r1-hf')
    args = parser.parse_args()
    value, digest = run(args.out, args.base)
    print(json.dumps({'node': NODE, 'part': PART,
                      'models': {m: {'weights': v['weights_status'], 'tokenizer_files': v['tokenizer_files_status'],
                                     'tokenizer_against_r39_d01': v['tokenizer_against_r39_d01']['status'],
                                     'agreement': v['config']['agreement']} for m, v in value['models'].items()},
                      'gguf': {a: v['status'] for a, v in value['gguf'].items()},
                      'native_runtime': value['native_runtime']['status'], 'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
