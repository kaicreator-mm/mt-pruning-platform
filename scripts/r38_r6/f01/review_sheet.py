"""R38-R6 F01: the review sheet of the final comparison, rows FROM..TO-1 (V100 only).

Usage: review_sheet.py OUT_DIR FROM TO

Prints, per row, an English label, the source, the reference and the output of every system
with its numbers and the first eight signs of its text hash (the key a judgement is bound
with). The source is rebuilt from the pinned public sources and checked against the contract
as the panel was. A system whose output is another system's is not printed twice.
"""
import json
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze_eval
import eval_rows
import eval_worker

RANK = {'correct': 0, 'minor': 1, 'major': 2}


def sources_of(rows):
    """{group: source text} of the panel rows, from the pinned public sources."""
    contract = json.loads((eval_worker.SOURCE / eval_rows.CONTRACT[0]).read_bytes())
    if analyze_eval.analyze_run.sha(eval_worker.SOURCE / eval_rows.CONTRACT[0]) != eval_rows.CONTRACT[1]:
        raise SystemExit('research contract drift')
    bound = {entry['group']: entry for entry in eval_rows.select(contract)}
    lines = eval_rows.csv_lines(eval_worker.pinned(eval_rows.CSV))
    projection = json.loads((ROOT / eval_rows.PROJECTION).read_bytes())
    return {row['group']: eval_rows.texts(bound[row['group']], lines, projection)[0] for row in rows}


def header(index, row):
    return '[%02d] %s %s  %s%s  prompt %d tokens  key %s' % (
        index, row['role'], row['corpus'], row['direction'], ' long' if row['long'] else '',
        row['start'], row['token_record_sha256'][:12])


def line(result, system):
    record = result['systems'][system]
    entity = '' if record['entity_ok'] is None else ' | entity %s' % ('ok' if record['entity_ok'] else 'off')
    margin = '' if record['min_top2_margin'] is None else ' | min margin %.3f' % record['min_top2_margin']
    return ('%s | %d tokens %s | digits %d%s%s | %s' % (
        ('chrF++ %.3f' % record['chrfpp']).ljust(14), record['tokens'],
        'eos' if record['eos'] else ('capped' if record['capped'] else 'open'),
        record['digit_diff'], entity, margin, record['text_sha256'][:8]))


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    out, first, last = ROOT / sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    result = analyze_eval.load(out / 'actual-results.json')
    texts = analyze_eval.load(out / 'texts-v100-only.json')['rows']
    panel, _ = eval_worker.load_panel(result['panel_version'])
    sources = sources_of(panel['rows'])
    systems = [system for system in analyze_eval.SYSTEMS if system in result['scores']]
    for index in range(first, min(last, len(result['rows']))):
        row = result['rows'][index]
        record = texts[index]
        if row['group'] != record['group'] or sources.get(row['group']) is None:
            raise SystemExit('the sheet does not line up with the result at row %d' % index)
        print('=' * 100)
        print(header(index, row))
        print('  SOURCE: ' + sources[row['group']])
        print('  REF   : ' + record['reference'])
        seen = {}
        for system in systems:
            text = record['systems'].get(system)
            if text is None:
                print('  %-5s : (the R6 best is the R5 best; the same outputs)' % system)
                continue
            print('  %-5s : (%s)' % (system, line(row, system)))
            if text in seen:
                print('          same text as %s' % seen[text])
            else:
                seen[text] = system
                print('          ' + text)


if __name__ == '__main__':
    main()
