"""Review sheet: one screen per generation row with every arm's text, for the V100 only.

Usage: review_sheet.py GENERATION_BATCH[:LABEL] [GENERATION_BATCH[:LABEL] ...] [--teacher]

Prints the decoded source, the reference and each arm's text with its chrF++. Raw text goes
to standard output and is read over ssh; nothing is written anywhere.
"""
import json
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1] / 'r38_r5' / 'b01', HERE.parents[1] / 'r38_r4' / 'l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import b01_worker

TEACHER = 'r38-r6-a02-teacher-v1'


def load(path):
    return json.loads(Path(path).read_bytes())


def main():
    arguments = [a for a in sys.argv[1:] if not a.startswith('--')]
    with_teacher = '--teacher' in sys.argv
    panel, preflight = b01_worker.load_panel()
    tokenizer = b01_worker.load_tokenizer(preflight)
    rows = panel['rows']['generation']
    teacher = {}
    if with_teacher:
        records = load(ROOT / TEACHER / 'teacher-panel-v100-only.json')['records']
        # Development records cover prompt and reference; a generation row's own token
        # record covers the prompt only, so rows meet by direction and group.
        teacher = {(r['direction'], r['group']): r for r in records if r['kind'] == 'dev'}
    runs = []
    for argument in arguments:
        name, _, label = argument.partition(':')
        run = ROOT / name
        runs.append((label or name, run, load(run / 'worker_receipt.json')))
    for index, row in enumerate(rows):
        source = tokenizer.decode(row['ids'][:row['start']], skip_special_tokens=True)
        print('=' * 100)
        print('[%02d] %s  %s  %s  reference tokens %d  cap %s' % (
            index, row['direction'], row['group'], row['token_record_sha256'][:12],
            row['reference_tokens'], row.get('generation_cap')))
        # The prompt starts with the instruction template; the text to translate is its tail.
        print('  SOURCE: ' + source.replace('\n', ' ')[-220:])
        print('  REF   : ' + row['reference'].replace('\n', ' '))
        if teacher:
            record = teacher.get((row['direction'], row['group']))
            if record:
                print('  K128  : (chrF++ %.3f, %d tokens, %s) %s' % (
                    record.get('chrfpp', float('nan')), record['generated_tokens'], record['finish'],
                    record['text'].replace('\n', ' ')))
        base_text = None
        for label, run, receipt in runs:
            for arm in ('BASE', 'B01'):
                path = run / arm / ('gen-%02d.result.json' % index)
                if not path.is_file():
                    continue
                result = load(path)
                text = result['hypothesis'].replace('\n', ' ')
                note = '%s, %d tokens' % ('eos' if result['eos'] else 'CAPPED', result['generated_tokens'])
                if arm == 'B01' and base_text is not None:
                    margin = result.get('min_top2_margin')
                    note += ', %s BASE%s' % (
                        'same text as' if text == base_text else 'differs from',
                        '' if margin is None else ', min top-2 margin %.3f' % margin)
                print('  %-6s: (%s | chrF++ %.3f | %s | %s) %s' % (
                    label + ' ' + arm, receipt.get('decoder', 'full'), result['chrfpp'], note,
                    result['generated_ids_sha256'][:12], text))
                if arm == 'BASE':
                    base_text = text


if __name__ == '__main__':
    main()
