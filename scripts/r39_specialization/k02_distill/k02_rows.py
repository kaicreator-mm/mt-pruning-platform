"""K02: the rows of the two arms over the candidates K01 accepted. CPU; the tokenizer step needs transformers.

  accepted(sets)               the ids the bound teacher sets accepted, with their direction and candidate directory
  build(sets, data_root, ...)  the rows of both arms and the cal rows: the prompt and the reference come from D03,
                               checked against the snapshot the receipt pinned; the teacher sequence comes from the
                               candidate file and is tokenized the way D03 tokenizes a target (the assistant turn of
                               the chat template up to the end token). The reference of every row is tokenized again
                               here and must give the ids D03 holds, or nothing is built.

Raw text and token ids stay on the host that holds the data; a plan holds counts and hashes.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', NODES / 'p02_smoke', NODES / 'f01_sft', NODES / 'k01_teacher', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import k01_review  # noqa: E402,F401  the key of a candidate is the name of its file
import k02_common  # noqa: E402
import p01_budget  # noqa: E402

DATA_ROOT = '/home/cc/.cache/mt-pruning/r39-r1-data'


def accepted(sets):
    """The accepted candidates of the bound teacher sets by id: direction, set, candidates directory."""
    out = {}
    for path in sets:
        value = common.read_json(path)
        if value.get('node') != 'K01' or value.get('part') != 'teacher_set' or value.get('status') != 'BOUND':
            raise RuntimeError('not a bound teacher set: %s' % path)
        if value['disputes_left'] or value['undecided']:
            raise RuntimeError('%s still holds disputes or undecided rows' % path)
        for row in value['rows']:
            if row['decision'] != 'ACCEPT':
                continue
            if row['id'] in out:
                raise RuntimeError('row %s is accepted in two sets' % row['id'])
            out[row['id']] = {'direction': row['direction'], 'set': str(path),
                              'candidates_directory': value['candidates_directory'], 'plan_sha256': value['plan_sha256']}
    if not out:
        raise RuntimeError('no accepted candidate in the sets')
    return out


def render(tokenizer, messages, generate):
    """The chat template as token ids, as d03_build renders it."""
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=generate, tokenize=True)
    if not isinstance(ids, list):
        ids = ids['input_ids']
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return [int(x) for x in ids]


def user_turn(direction, source):
    """The user turn of a pair: the translation prompt of the model card, as D03 builds it."""
    from mtpruning.corpus import build_prompt
    first, second = direction.split('-')
    return [{'role': 'user', 'content': build_prompt(first, second, source)[0]}]


def turn_of(tokenizer, messages, prompt):
    """The assistant turn after the prompt, up to the end token; a template without the end token stops the build."""
    eos = tokenizer.eos_token_id
    full = render(tokenizer, messages, False)
    if full[:len(prompt)] != prompt:
        raise RuntimeError('the prompt is not a prefix of the conversation')
    response = full[len(prompt):]
    if eos not in response:
        raise RuntimeError('the template writes no end token in the assistant turn')
    return response[:response.index(eos) + 1]


def snapshot(data_root):
    """The D03 rows and the tokens of the 1.8B, each file checked against the receipt of D03."""
    receipt = common.read_json(common.RESULTS / 'D03' / 'receipt.json')
    names = ('rows.jsonl', 'tokens-%s.jsonl' % k02_common.MODEL)
    facts = {}
    for name in names:
        digest = common.sha256_file(Path(data_root) / 'd03-v2' / name)
        if digest != receipt['snapshot'][name]['sha256']:
            raise RuntimeError('D03 output changed since its receipt: %s' % name)
        facts[name] = digest
    return common.read_jsonl(Path(data_root) / 'd03-v2' / names[0]), common.read_jsonl(Path(data_root) / 'd03-v2' / names[1]), facts


def build(sets, data_root=DATA_ROOT, tokenizer=None, only=None, chosen=None):
    """(arms, cal, facts): the rows of distill and reference by id over the accepted candidates that fit the
    sequence length, the cal rows of the SFT pool for the diagnostic reading, and what the build read. `only`
    restricts the rows to a set of ids every one of which the sets accept (the common sources of the multi-teacher
    comparison); `chosen` is the accepted mapping itself, for a teacher whose candidates come from more than one
    set (the selection of K01E): id -> direction, set, candidates directory, plan sha256. A row without a
    candidates directory has no teacher sequence and builds the reference arm alone (K02D), unless it says
    distill_is_reference: the selection kept the reference of that row, and the distillation arm trains on it (K02C)."""
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(p01_budget.HF[k02_common.MODEL], local_files_only=True)
    chosen = accepted(sets) if chosen is None else dict(chosen)
    admitted = len(chosen)
    if only is not None:
        wanted = set(only)
        if wanted - set(chosen):
            raise RuntimeError('%d of the rows asked for are not accepted candidates of the sets' % len(wanted - set(chosen)))
        chosen = {key: item for key, item in chosen.items() if key in wanted}
    if not chosen:
        raise RuntimeError('no accepted candidate in the sets')
    rows_all, tokens_all, facts = snapshot(data_root)
    rows_by_id = {row['id']: row for row in rows_all}
    tokens = {row['id']: row for row in tokens_all}
    limit = k02_common.RECIPE['max_sequence']
    arms = {'distill': [], 'reference': []}
    excluded, texts, reproduced = [], {}, 0
    for row_id in sorted(chosen):
        item, row, token = chosen[row_id], rows_by_id.get(row_id), tokens.get(row_id)
        if (row is None or token is None or row['state'] != 'IN_DATASET' or row['kind'] != 'pair' or row['role'] != 'fit'
                or row['track'] not in p01_budget.SFT_TRACKS or row['direction'] != item['direction']):
            raise RuntimeError('the accepted row %s is not an SFT fit pair of the direction the set names' % row_id)
        prompt, reference = token['prompt_ids'], token['response_ids']
        if render(tokenizer, user_turn(row['direction'], row['source']), True) != prompt:
            raise RuntimeError('the prompt of %s is not what the chat template gives' % row_id)
        if turn_of(tokenizer, user_turn(row['direction'], row['source']) + [{'role': 'assistant', 'content': row['target']}], prompt) != reference:
            raise RuntimeError('the reference of %s does not tokenize to the ids D03 holds' % row_id)
        reproduced += 1
        if item.get('candidates_directory') is None:                 # no teacher sequence: the reference text is the target
            texts[row_id] = {'reference': common.text_sha(row['target']), 'reference_tokens': len(reference)}
            if item.get('distill_is_reference'):                     # the selection of K01E kept the reference of this row
                texts[row_id]['teacher'] = texts[row_id]['reference']
            if len(prompt) + len(reference) > limit:
                excluded.append(row_id)
                continue
            pair = {'id': row_id, 'track': row['track'], 'role': 'fit', 'direction': row['direction'],
                    'input_ids': prompt + reference, 'labels': [-100] * len(prompt) + list(reference),
                    'prompt': len(prompt), 'length': len(prompt) + len(reference)}
            if item.get('distill_is_reference'):                     # K02C: that row trains the distillation arm too
                arms['distill'].append(dict(pair))
            arms['reference'].append(pair)
            continue
        path = Path(item['candidates_directory']) / (common.sha(row_id) + '.json')
        candidate = common.read_json(path)
        if (candidate['id'] != row_id or candidate['plan_sha256'] != item['plan_sha256']
                or candidate['text_sha256'] != common.text_sha(candidate['text'])):
            raise RuntimeError('the accepted candidate of %s is not the file the set read' % row_id)
        teacher = turn_of(tokenizer, user_turn(row['direction'], row['source']) + [{'role': 'assistant', 'content': candidate['text']}], prompt)
        texts[row_id] = {'teacher': candidate['text_sha256'], 'reference': common.text_sha(row['target']),
                         'teacher_tokens': len(teacher), 'reference_tokens': len(reference)}
        if len(prompt) + max(len(teacher), len(reference)) > limit:
            excluded.append(row_id)
            continue
        for arm, response in (('distill', teacher), ('reference', reference)):
            arms[arm].append({'id': row_id, 'track': row['track'], 'role': 'fit', 'direction': row['direction'],
                              'input_ids': prompt + response, 'labels': [-100] * len(prompt) + list(response),
                              'prompt': len(prompt), 'length': len(prompt) + len(response)})
    cal = []
    for row in rows_all:
        token = tokens.get(row['id'])
        if (row['state'] == 'IN_DATASET' and row['kind'] == 'pair' and row['role'] == 'cal' and row['track'] in p01_budget.SFT_TRACKS
                and token is not None and len(token['prompt_ids']) + len(token['response_ids']) <= limit):
            cal.append({'id': row['id'], 'track': row['track'], 'role': 'cal', 'direction': row['direction'],
                        'input_ids': token['prompt_ids'] + token['response_ids'],
                        'labels': [-100] * len(token['prompt_ids']) + list(token['response_ids']),
                        'length': len(token['prompt_ids']) + len(token['response_ids'])})
    cal.sort(key=lambda r: r['length'])
    seen = {}
    for item in chosen.values():
        seen.setdefault(item['set'], None)
    facts.update({
        'sets': [{'file': path, 'sha256': common.sha256_file(path)} for path in sorted(seen)],
        'accepted_candidates': len(chosen), 'accepted_candidates_before_restriction': admitted,
        'restricted_to': sorted(only) if only is not None else None, 'rows_excluded_over_max_sequence': sorted(excluded),
        'reference_tokens_reproduced': reproduced,
        'token_sha256': common.sha(common.canonical(texts)),
        'rows': {arm: {d: sum(r['direction'] == d for r in rows) for d in common.DIRECTIONS} for arm, rows in arms.items()},
        'supervised_tokens': {arm: {d: sum(r['length'] - r['prompt'] for r in rows if r['direction'] == d) for d in common.DIRECTIONS}
                              for arm, rows in arms.items()},
        'cal_rows': {d: sum(r['direction'] == d for r in cal) for d in common.DIRECTIONS},
    })
    if any(facts['rows'][arm][d] < k02_common.RECIPE['rows_per_direction_per_step'] for arm in arms if arms[arm]
           for d in common.DIRECTIONS):
        raise RuntimeError('a direction has fewer rows than one step holds')
    return arms, cal, facts
