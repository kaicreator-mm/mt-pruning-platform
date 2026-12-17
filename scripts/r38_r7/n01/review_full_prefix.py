"""Print and bind the authored semantic review of the R7 N01/N02 full-prefix result.

  review_full_prefix.py sheet DERIVED_DIR FROM TO
      prints the review sheet on the V100 only: source, reference and the output of every
      arm with its mechanical marks (N01: N0, N1, N2, N3; N02: N1, N3, S2, S3, S4)
  review_full_prefix.py bind JUDGMENTS_N01 JUDGMENTS_N02 DERIVED_DIR
      binds the two authored judgments to the derived result with the R6.1 review rule
      (`bind_memory_review.derive`) and writes semantic-review.json

The review rule is the R6.1 one: a research candidate must also recover at least one more
reviewed error than it introduces and introduce no new major error; adoption is never
decided here.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent, HERE.parents[1] / 'r38_r6_1', HERE.parents[1] / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_run
import bind_memory_review
import memory_worker as mw
from full_prefix_worker import ARMS, N02_NAMES, PARTS

ROOT = mw.ROOT
EXPERIMENTS = ('n01', 'n02')


N01_ARMS = ('N0', 'N1', 'N2', 'N3')
N02_ARMS = ('N0', 'N1', 'N2', 'N3', 'N4')      # the R6.1 notation of the N02 experiment


def sheet(out, first, last):
    result = analyze_run.load(out / 'actual-results.json')
    texts = analyze_run.load(out / 'texts-v100-only.json')['rows']
    panel, _ = mw.load_panel(1)
    rows = [row for row in panel['rows'] if row['screen']]
    lines = []
    for index in range(first, min(last, len(rows))):
        row, record = rows[index], texts[index]
        if row['group'] != record['group']:
            raise SystemExit('review sheet/result row mismatch')
        lines.append('=' * 100)
        lines.append('[%02d] %s %s %s  key %s' % (index, row['panel'], row['direction'],
                                                  row['diagnosis']['category'],
                                                  row['token_record_sha256'][:12]))
        lines.append('  SOURCE: ' + row['source'])
        lines.append('  REF   : ' + row['reference'])
        for experiment, arms in (('n01', N01_ARMS), ('n02', N02_ARMS)):
            lines.append('  -- %s' % experiment)
            seen = {}
            for arm in arms:
                marks = result[experiment]['rows'][index]['systems'][arm]
                text = record['systems' if experiment == 'n01' else 'n02_systems'][arm]
                label = arm if experiment == 'n01' else '%s=%s' % (arm, N02_NAMES[arm])
                lines.append('  %-6s: (chrF++ %.3f | %d tokens | %s | digits %d | min margin %s | %s)' % (
                    label, marks['chrfpp'], marks['generated_tokens'],
                    'eos' if marks['eos'] else ('capped' if marks['capped'] else 'open'),
                    marks['digit_multiset_diff'], marks.get('min_top2_margin'),
                    marks['hypothesis_sha256'][:8]))
                if text in seen:
                    lines.append('        same text as ' + seen[text])
                else:
                    seen[text] = label
                    lines.append('        ' + text)
    return chr(10).join(lines)


def bind(judgments_path, out):
    """Bind the N01 and the N02 judgments to the derived result of the same rows."""
    results = analyze_run.load(out / 'actual-results.json')
    reviews = {}
    for experiment in EXPERIMENTS:
        path = Path(judgments_path[experiment])
        # the R6.1 binder names the generating batch; here it is the three lease parts
        result = dict(results[experiment], generation_batch='+'.join(
            results[experiment]['runtime']['lease_parts'][part] for part in sorted(PARTS)))
        reviews[experiment] = bind_memory_review.derive(result, analyze_run.load(path))
        reviews[experiment]['result_sha256'] = None
    return reviews


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    mode = sys.argv[1]
    out = ROOT / (sys.argv[-1] if mode == 'bind' else sys.argv[2])
    if mode == 'sheet':
        if len(sys.argv) != 5:
            raise SystemExit(__doc__)
        print(sheet(out, int(sys.argv[3]), int(sys.argv[4])))
        return 0
    if mode == 'bind':
        if len(sys.argv) != 5:
            raise SystemExit(__doc__)
        reviews = bind({'n01': sys.argv[2], 'n02': sys.argv[3]}, out)
        if (out / 'semantic-review.json').exists():
            raise SystemExit('semantic-review.json exists; no replay')
        analyze_run.dump(out, 'semantic-review.json', reviews)
        print(json.dumps({experiment: {'selection': review['selection'],
                                       'comparisons': {name: {key: value for key, value in groups.items()
                                                              if key.startswith('all:')}
                                                       for name, groups in review['comparisons'].items()}}
                          for experiment, review in reviews.items()}, sort_keys=True, indent=1))
        return 0
    raise SystemExit(__doc__)


if __name__ == '__main__':
    sys.exit(main())
