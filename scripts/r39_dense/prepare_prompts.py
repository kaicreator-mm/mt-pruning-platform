"""R39-D01: the prompts of the dense arms on the two panels. CPU only; needs transformers.

Run on the V100 with a Python that carries transformers, outside any lease:

    python -I -B scripts/r39_dense/prepare_prompts.py --version 1

For every row of both panels the prompt is the Default Translation prompt of the model card over
the source text, rendered with the chat template of the arm. Before a dense prompt is accepted
the same source text is rendered with the K128/K64 tokenizer and must reproduce the prompt token
ids the panel carries for the K128/K64 runs: both arms were asked the same thing.

Writes PROMPTS/<arm>.json (token ids, caps and hashes, no text) and PROMPTS/receipt.json, each
once; an existing directory is never replaced.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for _p in (HERE, SCRIPTS / 'r38_r8', SCRIPTS / 'r38_r7', SCRIPTS / 'r38_r7' / 'a03',
           SCRIPTS / 'r38_r6_1', SCRIPTS / 'r38_r6' / 'b01', SCRIPTS / 'r38_r5' / 'b01',
           SCRIPTS / 'r38_r4' / 'l02', SCRIPTS.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import dense_plan as plan     # noqa: E402
import panels                 # noqa: E402  the R7 panel loader

STATUS = 'R39_D01_PROMPTS_FROZEN'
CODE = ('dense_plan.py', 'prepare_prompts.py')


def sha_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def git_blob_sha1(path):
    data = Path(path).read_bytes()
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def verified_tokenizer(spec):
    """The tokenizer directory of one arm (MODELS/<tokenizer>) equals its pinned files."""
    name = spec['tokenizer'].split('/')[-1]
    directory = Path(plan.MODELS) / spec['tokenizer']
    for file, (size, sha256, blob) in plan.TOKENIZER_PINS[name].items():
        path = directory / file
        if not path.is_file() or path.stat().st_size != size:
            raise RuntimeError('tokenizer file missing or of another size: %s/%s' % (name, file))
        if sha256:
            if plan.sha256_file(path) != sha256:
                raise RuntimeError('tokenizer file drift: %s/%s' % (name, file))
        elif git_blob_sha1(path) != blob:
            raise RuntimeError('tokenizer file drift: %s/%s' % (name, file))
    return directory


def render(tokenizer, messages):
    """The prompt token ids of one conversation: the chat template text and nothing added to it.

    This is how the K128/K64 prompts of both panels were rendered and how the model card calls the
    dense models (apply_chat_template); the official GGUF files declare add_bos_token false and the
    chat template of each model carries its own start token. The tokenizing call and the text call
    must agree, and the tokenizer's own default must add nothing to the rendered text, otherwise
    the prompt sent would not be what the template says.
    """
    direct = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    if not isinstance(direct, list):
        direct = direct['input_ids']             # a BatchEncoding in newer transformers
    if direct and isinstance(direct[0], (list, tuple)):
        if len(direct) != 1:
            raise RuntimeError('the template rendered more than one sequence')
        direct = list(direct[0])
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    by_text = tokenizer(rendered, add_special_tokens=False)['input_ids']
    if isinstance(by_text, dict):
        raise RuntimeError('tokenizer returned a dictionary')
    plain = [int(x) for x in direct]
    if plain != [int(x) for x in by_text]:
        raise RuntimeError('direct and text chat tokenization differ')
    if plain != [int(x) for x in tokenizer(rendered)['input_ids']]:
        raise RuntimeError('the tokenizer adds special tokens of its own to the rendered text')
    return plain


def reference_tokens(tokenizer, reference):
    return len(tokenizer(reference, add_special_tokens=False)['input_ids'])


def identity(tokenizer):
    return {'class': type(tokenizer).__name__, 'length': len(tokenizer),
            'bos_token': tokenizer.bos_token, 'bos_token_id': tokenizer.bos_token_id,
            'eos_token': tokenizer.eos_token, 'eos_token_id': tokenizer.eos_token_id}


def native200_rows(hy, dense):
    from mtpruning.corpus import build_prompt
    path = '%s/%s' % (plan.ROOT, plan.PANEL_FILES['native200'][0])
    plan.verified(path, plan.PANEL_FILES['native200'][1])
    rows = []
    for index, row in enumerate(plan.read_json(path)['rows']):
        first, second = row['direction'].split('-')
        prompt, _ = build_prompt(first, second, row['source'])
        messages = [{'role': 'user', 'content': prompt}]
        if render(hy, messages) != list(row['prompt_ids']):
            raise RuntimeError('the K128/K64 prompt of native200 row %s is not reproduced' % row['id'])
        ids = render(dense, messages)
        cap = plan.dense_cap(plan.NATIVE200_CAP, reference_tokens(dense, row['reference']), len(ids))
        rows.append({'panel': 'native200', 'index': index, 'direction': row['direction'], 'key': row['id'],
                     'family': row['group'], 'source_sha256': sha_text(row['source']),
                     'reference_sha256': sha_text(row['reference']), 'screen': False,
                     'prompt_ids': ids, 'prompt_tokens': len(ids), 'panel_cap': plan.NATIVE200_CAP, 'cap': cap})
    return rows


def dev192_rows(hy, dense):
    from mtpruning.corpus import build_prompt
    panel, _ = panels.load_panels(1)
    rows = []
    for index, row in enumerate(panel['rows']):
        first, second = row['direction'].split('-')
        prompt, _ = build_prompt(first, second, row['source'])
        messages = [{'role': 'user', 'content': prompt}]
        if render(hy, messages) != list(row['ids'][:row['start']]):
            raise RuntimeError('the K128/K64 prompt of dev192 row %s is not reproduced' % row['token_record_sha256'][:12])
        ids = render(dense, messages)
        cap = plan.dense_cap(row['generation_cap'], reference_tokens(dense, row['reference']), len(ids))
        rows.append({'panel': 'dev192', 'index': index, 'direction': row['direction'], 'key': row['token_record_sha256'],
                     'family': row['semantic_family'], 'source_sha256': sha_text(row['source']),
                     'reference_sha256': sha_text(row['reference']), 'screen': bool(row['screen']),
                     'prompt_ids': ids, 'prompt_tokens': len(ids), 'panel_cap': row['generation_cap'], 'cap': cap})
    return rows


def counts(rows):
    out = {}
    for panel in plan.PANELS:
        for direction in plan.DIRECTIONS:
            subset = [row for row in rows if row['panel'] == panel and row['direction'] == direction]
            if subset:
                out['%s:%s' % (panel, direction)] = {
                    'rows': len(subset), 'prompt_tokens': sum(r['prompt_tokens'] for r in subset),
                    'prompt_tokens_max': max(r['prompt_tokens'] for r in subset),
                    'cap_widened': sum(r['cap'] > r['panel_cap'] for r in subset),
                    'cap_narrowed': sum(r['cap'] < r['panel_cap'] for r in subset)}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', type=int, default=1)
    args = parser.parse_args()
    import transformers
    target = Path(plan.PROMPTS % args.version)
    if target.exists():
        raise SystemExit('prompt directory exists; not repeated')
    hy = transformers.AutoTokenizer.from_pretrained(plan.HY_SNAPSHOT, local_files_only=True, trust_remote_code=False)
    receipt = {'status': STATUS, 'version': args.version, 'transformers': transformers.__version__,
               'hy_tokenizer': identity(hy), 'code_sha256': {
                   name: plan.sha256_file(HERE / name) for name in CODE}, 'arms': {}}
    rows_by_arm = {}
    for arm, spec in sorted(plan.ARMS.items()):
        directory = verified_tokenizer(spec)
        dense = transformers.AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)
        facts = identity(dense)
        if facts['bos_token_id'] != spec['bos'] or facts['eos_token_id'] != spec['eos']:
            raise SystemExit('the tokenizer of %s does not carry the planned bos/eos: %s' % (arm, facts))
        vocabulary = plan.vocabulary(arm)
        if not facts['length'] <= vocabulary:
            raise SystemExit('the tokenizer of %s holds ids outside the vocabulary of the model' % arm)
        rows = native200_rows(hy, dense) + dev192_rows(hy, dense)
        for row in rows:
            if any(not 0 <= i < vocabulary for i in row['prompt_ids']):
                raise SystemExit('a prompt id of %s is outside the vocabulary of the model' % arm)
        rows_by_arm[arm] = rows
        receipt['arms'][arm] = {'meaning': spec['meaning'], 'tokenizer': facts, 'vocabulary': vocabulary,
                                'k128_k64_prompt_reproduced': len(rows), 'counts': counts(rows)}
    target.mkdir(mode=0o700)
    for arm, rows in sorted(rows_by_arm.items()):
        plan.write_new_json(str(target / (arm + '.json')), {
            'arm': arm, 'version': args.version, 'vocabulary': plan.vocabulary(arm),
            'eos': plan.ARMS[arm]['eos'], 'rows': rows})
        receipt['arms'][arm]['file'] = '%s.json' % arm
        receipt['arms'][arm]['sha256'] = plan.sha256_file(target / (arm + '.json'))
    plan.write_new_json(str(target / 'receipt.json'), receipt)
    print(json.dumps({'status': STATUS, 'directory': str(target),
                      'arms': {arm: {'rows': len(rows), 'sha256': receipt['arms'][arm]['sha256']}
                               for arm, rows in rows_by_arm.items()}}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
