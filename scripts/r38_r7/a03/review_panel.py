"""Print and bind the authored semantic review of the four baselines (T0, T1, S0, S1).

  review_panel.py sheet DERIVED_DIR PANEL_VERSION FROM TO
      prints the review sheet on the V100 only: source, reference and the output of every
      system with identical outputs collapsed
  review_panel.py bind JUDGMENTS DERIVED_DIR
      binds the authored judgments (row key = first twelve signs of the token-record hash;
      one mark per system: class correct/minor/major, facts kept/lost, an English note,
      Burmese fluency natural/awkward/broken for zh-my, same_as for identical text) and
      summarizes semantic accuracy, severe error rate and class transitions for every
      ordered pair. Writes semantic-review.json; nothing is adopted here.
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
import textutil
import panels

ROOT = panels.ROOT
PAIRS = (('S1', 'S0'), ('S0', 'T1'), ('S1', 'T1'), ('S0', 'T0'), ('S1', 'T0'), ('T1', 'T0'))


def sheet(out, panel_version, first, last):
    """Rows `first` to `last` of the result; each result row names its panel row by index."""
    panel, _ = panels.load_panels(panel_version)
    texts = analyze_run.load(out / 'texts-v100-only.json')['rows']
    lines = []
    for record in texts[first:min(last, len(texts))]:
        index = record['index']
        row = panel['rows'][index]
        if row['group'] != record['group']:
            raise SystemExit('review sheet/result row mismatch')
        lines.append('=' * 100)
        lines.append('[%03d] %s %s %s/%d%s  key %s' % (
            index, row['panel'], row['direction'], row['primary_capability'], row['difficulty'],
            ' SCREEN' if row['screen'] else '', row['token_record_sha256'][:12]))
        lines.append('  SOURCE: ' + row['source'])
        lines.append('  REF   : ' + row['reference'])
        seen = {}
        for arm, text in sorted(record['systems'].items()):
            if text in seen:
                lines.append('  %-3s: same text as %s' % (arm, seen[text]))
            else:
                seen[text] = arm
                lines.append('  %-3s: %s' % (arm, text))
    return chr(10).join(lines)


def bind(judgments, result, texts, rows):
    """Bind the judgments and compare every ordered pair on the same rows."""
    shaped = {'rows': [dict(record, token_record_sha256=rows[record['index']]['token_record_sha256'],
                            group=rows[record['index']]['group'], panel=rows[record['index']]['panel'],
                            direction=rows[record['index']]['direction'],
                            family=rows[record['index']]['family'], systems={
                                arm: {'hypothesis_sha256': textutil.sha(text)}
                                for arm, text in record['systems'].items()})
                      for record in texts],
              'scores': {arm: {} for arm in texts[0]['systems']}}
    bound, systems = bind_memory_review.bind(shaped, judgments)
    summary = bind_memory_review.summarize(bound, systems)
    comparisons = {'%s-vs-%s' % (a, b): bind_memory_review.compare(bound, a, b)
                   for a, b in PAIRS if a in systems and b in systems}
    return {'status': 'R38_R7_A03_BOUND_SEMANTIC_REVIEW', 'rule': 'classes of R7-GATE-v1',
            'reviewer': judgments['reviewer'], 'limitations': judgments['limitations'],
            'rows': len(bound), 'systems': systems, 'summary': summary, 'comparisons': comparisons,
            'promotion_eligible': False}, bound


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    mode, out = sys.argv[1], ROOT / sys.argv[-1]
    if mode == 'sheet':
        if len(sys.argv) != 6:
            raise SystemExit(__doc__)
        print(sheet(out, int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])))
        return 0
    if mode == 'bind':
        if len(sys.argv) != 4:
            raise SystemExit('bind JUDGMENTS DERIVED_DIR')
        result = analyze_run.load(out / 'actual-results.json')
        texts = analyze_run.load(out / 'texts-v100-only.json')['rows']
        panel, _ = panels.load_panels(1)
        review, bound = bind(analyze_run.load(sys.argv[2]), result, texts, panel['rows'])
        if (out / 'semantic-review.json').exists():
            raise SystemExit('semantic-review.json exists; no replay')
        analyze_run.dump(out, 'semantic-review.json', review)
        print(json.dumps({'summary': {arm: {k: v for k, v in groups.items() if k.startswith('all:')}
                                     for arm, groups in review['summary'].items()},
                          'comparisons': {name: {k: v for k, v in groups.items() if k.startswith('all:')}
                                          for name, groups in review['comparisons'].items()}},
                         sort_keys=True, indent=1))
        return 0
    raise SystemExit(__doc__)


if __name__ == '__main__':
    sys.exit(main())
