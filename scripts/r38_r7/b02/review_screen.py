"""Print and bind the authored semantic review of the B02 screen (R7-GATE-v1, screen step).

  review_screen.py sheet DERIVED_DIR PANEL_VERSION FROM TO
      prints the review sheet on the V100 only: source, reference and the output of every
      generated arm with its chrF++, identical outputs collapsed
  review_screen.py bind JUDGMENTS DERIVED_DIR [DIRECTION]
      binds the authored judgments (row key = first twelve signs of the token-record hash;
      one mark per arm: class correct/minor/major, facts kept/lost, an English note, Burmese
      fluency natural/awkward/broken for zh-my, same_as for identical text) and applies the
      screen rule: paired chrF++ not negative in either direction and at most one new major
      class against the matched control that the analysis names for the arm (S0 for F2, F0
      for F3 and F4; L0 for the L01 arms; N0 for the B03 candidates). DIRECTION restricts the
      rows to one direction, as the L01 analysis holds the my-zh screen rows only. Writes
      semantic-review.json; nothing is adopted here.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent, HERE.parent / 'a03', HERE.parents[1] / 'r38_r6_1',
           HERE.parents[1] / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_run
import bind_memory_review
import textutil
import panels

ROOT = panels.ROOT
MAX_NEW_MAJOR = 1


def screen_rows(panel_version):
    panel, _ = panels.load_panels(panel_version)
    return [row for row in panel['rows'] if row['screen']]


def sheet(out, panel_version, first, last):
    rows = screen_rows(panel_version)
    texts = analyze_run.load(out / 'texts-v100-only.json')['rows']
    lines = []
    for index in range(first, min(last, len(rows))):
        row, record = rows[index], texts[index]
        if row['group'] != record['group']:
            raise SystemExit('review sheet/result row mismatch')
        lines.append('=' * 100)
        lines.append('[%02d] %s %s %s/%d  key %s' % (index, row['panel'], row['direction'],
                                                     row['primary_capability'], row['difficulty'],
                                                     row['token_record_sha256'][:12]))
        lines.append('  SOURCE: ' + row['source'])
        lines.append('  REF   : ' + row['reference'])
        seen = {}
        for arm, text in sorted(record['systems'].items()):
            if text in seen:
                lines.append('  %-6s: same text as %s' % (arm, seen[text]))
            else:
                seen[text] = arm
                lines.append('  %-6s: %s' % (arm, text))
    return chr(10).join(lines)


def bind(judgments, result):
    """The semantic screen of every candidate arm against its matched control."""
    bound, systems = bind_memory_review.bind(result, judgments)
    summary = bind_memory_review.summarize(bound, systems)
    screens = {}
    for name in systems:
        if name not in result['results']:   # the controls carry no screen of their own
            continue
        control = result['results'][name]['control']
        comparison = bind_memory_review.compare(bound, name, control)
        whole = [row for row in bound]
        new_major = sum(row['systems'][control]['class'] != 'major'
                        and row['systems'][name]['class'] == 'major' for row in whole)
        mechanical = result['results'][name]['screen_chrf_not_negative']
        screens[name] = {'control': control,
                         'new_major_errors': new_major,
                         'recovered_errors': sum(row['systems'][control]['class'] != 'correct'
                                                 and row['systems'][name]['class'] == 'correct'
                                                 for row in whole),
                         'new_errors': sum(row['systems'][control]['class'] == 'correct'
                                           and row['systems'][name]['class'] != 'correct'
                                           for row in whole),
                         'chrf_not_negative_both_directions': mechanical,
                         'screen_pass': bool(mechanical and new_major <= MAX_NEW_MAJOR),
                         'by_group': comparison}
    return {'status': 'R38_R7_%s_BOUND_SEMANTIC_SCREEN' % result.get('stage', 'B02'),
            'rule': 'R7-GATE-v1 screen step',
            'max_new_major': MAX_NEW_MAJOR, 'reviewer': judgments['reviewer'],
            'limitations': judgments['limitations'], 'summary': summary, 'screens': screens,
            'rows': bound, 'promotion_eligible': False}


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    mode = sys.argv[1]
    if mode == 'sheet':
        if len(sys.argv) != 6:
            raise SystemExit(__doc__)
        print(sheet(ROOT / sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])))
        return 0
    if mode == 'bind':
        if len(sys.argv) not in (4, 5):
            raise SystemExit('bind JUDGMENTS DERIVED_DIR [DIRECTION]')
        out, judgments = ROOT / sys.argv[3], sys.argv[2]
        result = analyze_run.load(out / 'actual-results.json')
        texts = analyze_run.load(out / 'texts-v100-only.json')['rows']
        rows = screen_rows(1)
        if len(sys.argv) == 5:
            rows = [row for row in rows if row['direction'] == sys.argv[4]]
        if len(rows) != len(texts):
            raise SystemExit('the result holds %d rows; the selection holds %d' % (len(texts), len(rows)))
        shaped = {'rows': [dict(texts[i], token_record_sha256=rows[i]['token_record_sha256'],
                                group=rows[i]['group'], panel=rows[i]['panel'], direction=rows[i]['direction'],
                                family=rows[i]['family'], systems={
                                    arm: {'hypothesis_sha256': textutil.sha(text)}
                                    for arm, text in texts[i]['systems'].items()})
                          for i in range(len(rows))], 'scores': {arm: {} for arm in texts[0]['systems']}}
        review = bind(analyze_run.load(judgments), dict(result, **shaped))
        if (out / 'semantic-review.json').exists():
            raise SystemExit('semantic-review.json exists; no replay')
        analyze_run.dump(out, 'semantic-review.json', review)
        print(json.dumps({name: {k: v for k, v in screen.items() if k != 'by_group'}
                          for name, screen in review['screens'].items()}, sort_keys=True, indent=1))
        return 0
    raise SystemExit(__doc__)


if __name__ == '__main__':
    sys.exit(main())
