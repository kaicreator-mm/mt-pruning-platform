"""F01: the review sheet of a candidate against its base, and the marks an author writes.
Torch-free.

  python -I -B scripts/r39_specialization/f01_sft/f01_read.py sheet --base RECORDS --candidate RECORDS --first N --last M
  python -I -B scripts/r39_specialization/f01_sft/f01_read.py bind LINES --base RECORDS --candidate RECORDS --out MARKS

The sheet is printed on the V100 only: source, reference and the text of each arm with its
chrF++ and how it ended, in the order of the panel. An author answers with one line per row:
the first twelve signs of the row key and one letter per arm in the order base, candidate
(c correct, m minor, M major as R7 defined them). One letter stands for both arms and is
accepted only when the two texts are the same. bind resolves the keys and writes the marks
with classes only, once.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import f01_gate  # noqa: E402
import p01_budget  # noqa: E402

NODE = 'F01'
LETTERS = {'c': 'correct', 'm': 'minor', 'M': 'major'}
DATA_ROOT = '/home/cc/.cache/mt-pruning/r39-r1-data'


def panel(base, candidate, data_root=DATA_ROOT):
    """The paired rows in the order of the panel, each with the source text the record hashed."""
    pairs, unpaired = f01_gate.paired(common.read_jsonl(base), common.read_jsonl(candidate))
    if unpaired:
        raise RuntimeError('%d rows are in one file only' % len(unpaired))
    sources = {row['token_record_sha256']: row['source'] for row in p01_budget.dev192(data_root)[0]}
    rows = []
    for b, c in sorted(pairs, key=lambda p: p[0]['index']):
        if common.text_sha(sources[b['key']]) != b['source_sha256']:
            raise RuntimeError('the panel source of row %d is not the text the run hashed' % b['index'])
        rows.append({'index': b['index'], 'b': b, 'c': c, 'source': sources[b['key']]})
    return rows


def sheet(base, candidate, first=0, last=10 ** 6, data_root=DATA_ROOT):
    lines = []
    for row in panel(base, candidate, data_root)[first:last]:
        b, c = row['b'], row['c']
        lines.append('=' * 100)
        lines.append('[%03d] %s %s family %s key %s budget %d end %s/%s chrF++ %.2f/%.2f new %d/%d' % (
            row['index'], b['direction'], 'screen' if b['screen'] else 'full', b['family'], b['key'][:12], b['budget'],
            b['finish'], c['finish'], b['chrfpp'], c['chrfpp'], b['new_tokens'], c['new_tokens']))
        lines.append('  SOURCE: ' + row['source'])
        lines.append('  REF   : ' + b['text_reference'])
        lines.append('  BASE  : ' + b['text'])
        lines.append('  CAND  : ' + (c['text'] if c['text'] != b['text'] else '(the text of BASE)'))
    return '\n'.join(lines)


def bind(lines, base, candidate, data_root=DATA_ROOT):
    """The authored lines as marks: by the full key, with the direction and the set of the row."""
    rows = {row['b']['key'][:12]: row for row in panel(base, candidate, data_root)}
    marks, seen = [], set()
    for number, line in enumerate(lines, 1):
        line = line.split('#')[0].strip()
        if not line:
            continue
        parts = line.split()
        if not 2 <= len(parts) <= 3 or parts[0] not in rows or any(p not in LETTERS for p in parts[1:]):
            raise RuntimeError('line %d is not a row key and one or two letters: %r' % (number, line))
        if parts[0] in seen:
            raise RuntimeError('line %d marks row %s a second time' % (number, parts[0]))
        seen.add(parts[0])
        row = rows[parts[0]]
        if len(parts) == 2 and row['b']['text'] != row['c']['text']:
            raise RuntimeError('line %d gives one class for two different texts' % number)
        classes = [LETTERS[p] for p in parts[1:]]
        marks.append({'key': row['b']['key'], 'direction': row['b']['direction'], 'screen': row['b']['screen'],
                      'base': classes[0], 'candidate': classes[-1]})
    return marks


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    one = commands.add_parser('sheet')
    one.add_argument('--base', required=True)
    one.add_argument('--candidate', required=True)
    one.add_argument('--first', type=int, default=0)
    one.add_argument('--last', type=int, default=10 ** 6)
    one.add_argument('--data-root', default=DATA_ROOT)
    two = commands.add_parser('bind')
    two.add_argument('lines')
    two.add_argument('--base', required=True)
    two.add_argument('--candidate', required=True)
    two.add_argument('--data-root', default=DATA_ROOT)
    two.add_argument('--out', required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    if args.command == 'sheet':
        print(sheet(args.base, args.candidate, args.first, args.last, args.data_root))
        return 0
    marks = bind(Path(args.lines).read_text(encoding='utf-8').splitlines(), args.base, args.candidate, args.data_root)
    path = common.RESULTS / NODE / args.out
    digest = common.write_new(path, marks)
    print(json.dumps({'marks': len(marks), 'screen': sum(m['screen'] for m in marks), 'file': path.name, 'sha256': digest}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
