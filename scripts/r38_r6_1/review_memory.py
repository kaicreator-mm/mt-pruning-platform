"""Print an R6.1 N01/N02 review sheet on the V100 only.

Usage: review_memory.py DERIVED_DIR FROM TO
"""
import json
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_run
import b01_worker
import grapheme_memory
import memory_worker


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    out = ROOT / sys.argv[1]
    first, last = int(sys.argv[2]), int(sys.argv[3])
    result = analyze_run.load(out / 'actual-results.json')
    texts = analyze_run.load(out / 'texts-v100-only.json')['rows']
    panel, _ = memory_worker.load_panel(result['panel_version'] if 'panel_version' in result else 1)
    rows = panel['rows'] if result['experiment'] == 'n01' else [row for row in panel['rows'] if row['screen']]
    tokenizer = b01_worker.load_tokenizer(b01_worker.load_panel()[1])
    sys.path.insert(0, str(Path.home() / 'mt-pruning-platform'))
    from mtpruning.corpus import build_prompt
    arms = list(texts[0]['systems'])
    for index in range(first, min(last, len(rows))):
        row, record = rows[index], texts[index]
        if row['group'] != record['group']:
            raise SystemExit('review sheet/result row mismatch')
        source = grapheme_memory.source_from_prompt(
            tokenizer.decode(row['ids'], skip_special_tokens=False), row['direction'], build_prompt,
            render=lambda user: tokenizer.apply_chat_template(
                [{'role': 'user', 'content': user}], tokenize=False, add_generation_prompt=True))
        print('=' * 100)
        print('[%02d] %s %s %s  key %s' % (index, row['panel'], row['direction'],
                                           row['diagnosis']['category'], row['token_record_sha256'][:12]))
        print('  SOURCE: ' + source)
        print('  REF   : ' + row['reference'])
        seen = {}
        for arm in arms:
            output = analyze_run.load(ROOT / result['generation_batch'] / arm / ('gen-%02d.result.json' % index))
            text = record['systems'][arm]
            print('  %-4s: (chrF++ %.3f | %d tokens | %s | digits %d | min margin %s | %s)' % (
                arm, output['chrfpp'], output['generated_tokens'],
                'eos' if output['eos'] else ('capped' if output['capped'] else 'open'),
                output['digit_multiset_diff'], output.get('min_top2_margin'),
                output['hypothesis_sha256'][:8]))
            if text in seen:
                print('        same text as ' + seen[text])
            else:
                seen[text] = arm
                print('        ' + text)


if __name__ == '__main__':
    main()
