"""L02: the rows of the arms. CPU; the tokenizer step needs transformers (the distillation arms).

  build(data_root, sets=())   (groups, cal, facts): the admitted loop fit rows of the CE arms and, with teacher sets,
                              the rows of the distillation arms (the CE rows whose teacher candidate the readers
                              accepted, the teacher sequence as the target, tokenized the way D03 tokenizes a target);
                              the cal rows of the SFT pool for the diagnostic reading.

The loop rows come through admission.py: the reviewed loop manifest and its SHA256 must be in the environment.
Raw text and token ids stay on the host that holds the data; a plan holds counts and hashes.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', NODES / 'p02_smoke', NODES / 'f01_sft', NODES / 'k01_teacher', NODES / 'k02_distill',
           NODES / 'l01_loop', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import k02_rows  # noqa: E402
import l01_common  # noqa: E402
import l02_common  # noqa: E402
import p01_budget  # noqa: E402

DATA_ROOT = k02_rows.DATA_ROOT


def cal_rows(rows_all, tokens, limit):
    """The cal rows of the SFT pool with their tokens, shortest first, as F01 reads them."""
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
    return cal


def by_direction(rows):
    return {d: sum(r['direction'] == d for r in rows) for d in common.DIRECTIONS}


def build(data_root=DATA_ROOT, sets=(), tokenizer=None):
    """(groups, cal, facts): the rows of the CE arms by id and, with teacher sets, those of the distillation arms."""
    fit, facts = l01_common.loop_rows(data_root)
    rows_all, tokens_all, snapshot = k02_rows.snapshot(data_root)
    facts.update(snapshot)
    limit = l02_common.RECIPE['max_sequence']
    cal = cal_rows(rows_all, {t['id']: t for t in tokens_all}, limit)
    facts['cal_rows'] = by_direction(cal)
    facts['fit_rows'] = by_direction(fit)
    groups = {'ce': fit}
    if not sets:
        return groups, cal, facts
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(p01_budget.HF[l02_common.MODEL], local_files_only=True)
    chosen = k02_rows.accepted(sets)
    by_id = {row['id']: row for row in rows_all}
    distill, texts, excluded = [], {}, []
    for row in fit:
        item = chosen.get(row['id'])
        if item is None:
            continue
        source = by_id[row['id']]
        path = Path(item['candidates_directory']) / (common.sha(row['id']) + '.json')
        candidate = common.read_json(path)
        if (candidate['id'] != row['id'] or candidate['plan_sha256'] != item['plan_sha256']
                or candidate['text_sha256'] != common.text_sha(candidate['text'])):
            raise RuntimeError('the accepted candidate of %s is not the file the set read' % row['id'])
        prompt = row['input_ids'][:row['prompt']]
        turn = k02_rows.turn_of(tokenizer, k02_rows.user_turn(row['direction'], source['source'])
                                + [{'role': 'assistant', 'content': candidate['text']}], prompt)
        texts[row['id']] = {'teacher': candidate['text_sha256'], 'teacher_tokens': len(turn)}
        if len(prompt) + len(turn) > limit:
            excluded.append(row['id'])
            continue
        distill.append(dict(row, input_ids=prompt + turn, labels=[-100] * len(prompt) + list(turn), length=len(prompt) + len(turn)))
    seen = {}
    for item in chosen.values():
        seen.setdefault(item['set'], None)
    facts['distill'] = {'sets': [{'file': path, 'sha256': common.sha256_file(path)} for path in sorted(seen)],
                        'rows': by_direction(distill), 'rows_excluded_over_max_sequence': sorted(excluded),
                        'token_sha256': common.sha(common.canonical(texts))}
    groups['distill'] = distill
    return groups, cal, facts
