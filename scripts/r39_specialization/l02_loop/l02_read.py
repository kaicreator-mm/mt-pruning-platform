"""K02 and L02: the lines of two readers of one blind sheet become one set of marks, and the kinds of the errors
of a pair are bound as the marks are. CPU, torch-free; raw text stays in the record files on the V100.

  python -I -B scripts/r39_specialization/l02_loop/l02_read.py merge A.lines B.lines [--adjudicated ADJ.lines] --out FINAL.lines
  python -I -B scripts/r39_specialization/l02_loop/l02_read.py kinds LINES --base RECORDS --candidate RECORDS --out NAME
                                                  [--node L02] [--blind]

merge: a line is what f01_read.py binds, `key classes [fluency]`, or a line of kinds, `key kind kind`. Where the
two readers wrote the same line the line stands; where they differ the adjudicated file must hold the line of that
row, or the merge stops and names the rows. Nothing here judges: the adjudicator reads and writes the line.
kinds: the kind of the error of each text of a row, - for a correct text, else relation, number, entity, omission
or other (KINDS of l02_common), in the order the reader saw the texts; the binding puts them back under the arms
and writes them once, bound to the pair as the marks are.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', NODES / 'f01_sft', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import f01_read  # noqa: E402
import l02_common  # noqa: E402

NODE = l02_common.NODE


def parse(line):
    """The words of a line, without what follows a hash sign."""
    return line.split('#')[0].split()


def index(lines, name):
    """The line of every row of one reader, by key; a row marked twice stops the reading."""
    out = {}
    for number, line in enumerate(lines, 1):
        parts = parse(line)
        if not parts:
            continue
        if parts[0] in out:
            raise RuntimeError('%s marks row %s twice (line %d)' % (name, parts[0], number))
        out[parts[0]] = ' '.join(parts)
    return out


def merge(first, second, adjudicated=()):
    """One set of lines from two readers: equal lines stand, different ones come from the adjudication."""
    left, right, decided = index(first, 'the first reader'), index(second, 'the second reader'), index(adjudicated, 'the adjudication')
    if not left or set(left) != set(right):
        raise RuntimeError('the two readers do not cover the same rows: only in the first %s, only in the second %s'
                           % (sorted(set(left) - set(right))[:8], sorted(set(right) - set(left))[:8]))
    if set(decided) - set(left):
        raise RuntimeError('an adjudicated line names a row outside the sheet: %s' % sorted(set(decided) - set(left))[:8])
    final, open_rows = {}, []
    for key in left:
        if left[key] == right[key]:
            final[key] = left[key]
        elif key in decided:
            final[key] = decided[key]
        else:
            open_rows.append(key)
    if open_rows:
        raise RuntimeError('%d rows differ and are not adjudicated: %s' % (len(open_rows), ', '.join(sorted(open_rows))))
    return [final[key] for key in left], sorted(key for key in left if left[key] != right[key])


def bind_kinds(lines, base_records, candidate_records, blind=False, data_root=f01_read.DATA_ROOT):
    """`key kind kind` a row, in the order the reader saw the texts, put back under base and candidate."""
    keys = {row['b']['key'][:12]: row for row in f01_read.panel(base_records, candidate_records, data_root)}
    rows, seen = [], set()
    for number, line in enumerate(lines, 1):
        parts = parse(line)
        if not parts:
            continue
        if len(parts) != 3 or parts[0] not in keys or parts[1] not in l02_common.KINDS or parts[2] not in l02_common.KINDS:
            raise RuntimeError('line %d is not a row key and two kinds: %r' % (number, line))
        if parts[0] in seen:
            raise RuntimeError('line %d gives the kinds of row %s a second time' % (number, parts[0]))
        seen.add(parts[0])
        row = keys[parts[0]]
        first, second = parts[1], parts[2]
        if blind and not f01_read.base_first(row['b']['key']):           # the candidate was shown first
            first, second = second, first
        rows.append({'key': row['b']['key'], 'direction': row['b']['direction'], 'screen': row['b']['screen'],
                     'base': first, 'candidate': second})
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest='command', required=True)
    one = commands.add_parser('merge')
    one.add_argument('first')
    one.add_argument('second')
    one.add_argument('--adjudicated')
    one.add_argument('--out', required=True)
    two = commands.add_parser('kinds')
    two.add_argument('lines')
    two.add_argument('--base', required=True)
    two.add_argument('--candidate', required=True)
    two.add_argument('--blind', action='store_true')
    two.add_argument('--data-root', default=f01_read.DATA_ROOT)
    two.add_argument('--node', default=NODE)
    two.add_argument('--out', required=True)
    args = cli.parse_args()
    read = lambda path: Path(path).read_text(encoding='utf-8').splitlines()  # noqa: E731
    if args.command == 'merge':
        lines, adjudicated = merge(read(args.first), read(args.second), read(args.adjudicated) if args.adjudicated else ())
        with Path(args.out).open('x', encoding='utf-8', newline='\n') as handle:
            handle.write('\n'.join(lines) + '\n')
        print(json.dumps({'lines': len(lines), 'adjudicated': adjudicated, 'out': args.out, 'sha256': common.sha256_file(args.out)}))
        return 0
    rows = bind_kinds(read(args.lines), args.base, args.candidate, args.blind, args.data_root)
    value = {'base_sha256': common.sha256_file(args.base), 'candidate_sha256': common.sha256_file(args.candidate),
             'kinds_sha256': common.sha(common.canonical(rows)), 'rows': rows}
    path = common.RESULTS / args.node / args.out
    digest = common.write_new(path, value)
    print(json.dumps({'rows': len(rows), 'screen': sum(r['screen'] for r in rows), 'file': path.name, 'sha256': digest}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
