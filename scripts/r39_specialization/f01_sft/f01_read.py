"""F01 and F02: the review sheet of a candidate against its base, and the marks a reader writes.
Torch-free.

  python -I -B scripts/r39_specialization/f01_sft/f01_read.py sheet --base RECORDS --candidate RECORDS [--first N] [--last M] [--blind]
  python -I -B scripts/r39_specialization/f01_sft/f01_read.py bind LINES --base RECORDS --candidate RECORDS --out MARKS [--blind]

The sheet is printed on the V100 only: source, reference and the text of each arm, in the order of
the panel. Read blind, a row shows neither which text is the candidate's nor any score: the two
texts are named FIRST and SECOND, the base first on a row whose key starts with an even hex sign and
the candidate first otherwise, the same for every reader. A reader answers with one line per row:
the first twelve signs of the row key and one letter per text (c correct, m minor, M major as R7
defined them), in the order they were shown. One letter stands for both texts and is accepted only
when the two are the same. On a zh-my row the line may end with the Burmese fluency of each text
(n natural, a awkward, b broken). bind resolves the keys, puts the letters back under their arms and
writes the marks with classes only, once.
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
FLUENCY = {'n': 'natural', 'a': 'awkward', 'b': 'broken'}     # Burmese fluency, zh-my rows only, as R7 read it
DATA_ROOT = '/home/cc/.cache/mt-pruning/r39-r1-data'


def panel(base, candidate, data_root=DATA_ROOT):
    """The paired rows in the order of the panel, each with the source text the record hashed."""
    pairs, unpaired = f01_gate.paired(f01_gate.records(base), f01_gate.records(candidate))
    if unpaired:
        raise RuntimeError('%d rows are in one file only' % len(unpaired))
    sources = {row['token_record_sha256']: row['source'] for row in p01_budget.dev192(data_root)[0]}
    rows = []
    for b, c in sorted(pairs, key=lambda p: p[0]['index']):
        if common.text_sha(sources[b['key']]) != b['source_sha256']:
            raise RuntimeError('the panel source of row %d is not the text the run hashed' % b['index'])
        rows.append({'index': b['index'], 'b': b, 'c': c, 'source': sources[b['key']]})
    return rows


def base_first(key):
    """In a blind sheet the base is the FIRST text of a row whose key starts with an even hex sign."""
    return int(key[0], 16) % 2 == 0


def shown(row, blind):
    """The two texts of a row in the order a reader sees them."""
    b, c = row['b'], row['c']
    return (b, c) if not blind or base_first(b['key']) else (c, b)


def sheet(base, candidate, first=0, last=10 ** 6, data_root=DATA_ROOT, blind=False):
    lines = []
    for row in panel(base, candidate, data_root)[first:last]:
        b, c = row['b'], row['c']
        left, right = shown(row, blind)
        lines.append('=' * 100)
        lines.append('[%03d] %s %s family %s key %s' % (
            row['index'], b['direction'], 'screen' if b['screen'] else 'full', b['family'], b['key'][:12]))
        lines.append('  SOURCE: ' + row['source'])
        lines.append('  REF   : ' + b['text_reference'])
        if blind:
            lines.append('  FIRST : ' + left['text'])
            lines.append('  SECOND: ' + right['text'])
        else:
            lines.append('  BASE  : %s  (end %s, %d new tokens, chrF++ %.2f)' % (
                b['text'], b['finish'], b['new_tokens'], b['chrfpp']))
            lines.append('  CAND  : %s  (end %s, %d new tokens, chrF++ %.2f)' % (
                c['text'], c['finish'], c['new_tokens'], c['chrfpp']))
    return '\n'.join(lines)


def bind(lines, base, candidate, data_root=DATA_ROOT, blind=False):
    """The lines a reader wrote as marks: by the full key, with the direction and the set of the row."""
    rows = {row['b']['key'][:12]: row for row in panel(base, candidate, data_root)}
    marks, seen = [], set()
    for number, line in enumerate(lines, 1):
        line = line.split('#')[0].strip()
        if not line:
            continue
        parts = line.split()
        classes = parts[1:3] if len(parts) >= 3 else parts[1:2]
        fluency = parts[3:] if len(parts) >= 3 else []
        if (not 2 <= len(parts) <= 5 or parts[0] not in rows or any(p not in LETTERS for p in classes)
                or len(fluency) not in (0, 2) or any(p not in FLUENCY for p in fluency)):
            raise RuntimeError('line %d is not a row key, one or two classes and, on zh-my, two fluencies: %r'
                               % (number, line))
        if parts[0] in seen:
            raise RuntimeError('line %d marks row %s a second time' % (number, parts[0]))
        seen.add(parts[0])
        row = rows[parts[0]]
        if len(classes) == 1 and row['b']['text'] != row['c']['text']:
            raise RuntimeError('line %d gives one class for two different texts' % number)
        if fluency and row['b']['direction'] != 'zh-my':
            raise RuntimeError('line %d gives a fluency outside zh-my' % number)
        shown_classes = [LETTERS[p] for p in classes]
        shown_fluency = [FLUENCY[p] for p in fluency]
        if blind and not base_first(row['b']['key']):           # the candidate was shown first
            shown_classes, shown_fluency = shown_classes[::-1], shown_fluency[::-1]
        mark = {'key': row['b']['key'], 'direction': row['b']['direction'], 'screen': row['b']['screen'],
                'base': shown_classes[0], 'candidate': shown_classes[-1]}
        if fluency:
            mark.update(base_fluency=shown_fluency[0], candidate_fluency=shown_fluency[1])
        marks.append(mark)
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
    one.add_argument('--blind', action='store_true')
    two = commands.add_parser('bind')
    two.add_argument('lines')
    two.add_argument('--base', required=True)
    two.add_argument('--candidate', required=True)
    two.add_argument('--data-root', default=DATA_ROOT)
    two.add_argument('--blind', action='store_true')
    two.add_argument('--out', required=True)
    two.add_argument('--node', default=NODE)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    if args.command == 'sheet':
        print(sheet(args.base, args.candidate, args.first, args.last, args.data_root, args.blind))
        return 0
    marks = bind(Path(args.lines).read_text(encoding='utf-8').splitlines(), args.base, args.candidate,
                 args.data_root, args.blind)
    path = common.RESULTS / args.node / args.out
    digest = common.write_new(path, {'base_sha256': common.sha256_file(args.base),
                                    'candidate_sha256': common.sha256_file(args.candidate),
                                    'marks_sha256': common.sha(common.canonical(marks)), 'marks': marks})
    print(json.dumps({'marks': len(marks), 'screen': sum(m['screen'] for m in marks), 'file': path.name, 'sha256': digest}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
