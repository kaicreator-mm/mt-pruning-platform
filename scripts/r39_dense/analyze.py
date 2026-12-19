"""R39-D01: the comparison. CPU only, torch-free; runs on the V100 where the raw outputs are.

    python3 -I -B scripts/r39_dense/analyze.py --version 1 --name v1 [--marks MARKS.txt]

Reads the three dense batches (each must be CHAIN_TERMINAL), the references T0, N0 and T1 the
plan names with their hashes, and the two panels. Before a dense arm is read, T0 and N0 must
reproduce the numbers the earlier runs published, and the native200 scores the earlier runs
stored must equal what the project's chrF++ gives on the stored answers.

Writes, once, into r39-d01-analysis-<name>/: analysis.json (hashes, counts and scores, no text),
review-sheet.json (the SCREEN-64 texts for the authored classes; stays on the V100) and, with
--marks, classes.json (the authored classes of the dense outputs and what they give against N0
and T0).
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
REPO = SCRIPTS.parent
for _p in (HERE, SCRIPTS / 'r38_r8', SCRIPTS / 'r38_r7', SCRIPTS / 'r38_r7' / 'a03',
           SCRIPTS / 'r38_r6_1', SCRIPTS / 'r38_r6' / 'b01', SCRIPTS / 'r38_r5' / 'b01',
           SCRIPTS / 'r38_r4' / 'l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import compare_core as core    # noqa: E402
import dense_plan as plan      # noqa: E402
import l02_eval                # noqa: E402  the project's chrF++
import panels                  # noqa: E402
import r8_common               # noqa: E402  the terminal-chain check of the R7/R8 controller

STATUS = 'R39_D01_COMPARISON_WRITTEN'
ARMS = ('T0', 'N0', 'T1', 'D7Q8', 'D7Q4', 'D18Q8')
REFERENCES = ('T0', 'N0', 'T1')
DENSE = ('D7Q8', 'D7Q4', 'D18Q8')
DENSE_ROWS = 392                  # 200 native200 rows and 192 development rows
RESCORE_TOLERANCE = 1e-6
SPEED_KEYS = ('decode_tok_s', 'prefill_ms_per_token', 'vram_peak_mib', 'model_bytes', 'wall_seconds', 'requests')
PRIOR_REVIEW = REPO / 'docs/research/r38-r7/b03/semantic-review-v3-20261218.json'
CODE = ('dense_plan.py', 'compare_core.py', 'analyze.py')


def host(path):
    return '%s/%s' % (plan.ROOT, path)


def panel_rows():
    """The two panels at their planned hashes."""
    facts = {'native200': plan.verified(host(plan.PANEL_FILES['native200'][0]), plan.PANEL_FILES['native200'][1])}
    rows200 = plan.read_json(host(plan.PANEL_FILES['native200'][0]))['rows']
    panel, preflight = panels.load_panels(1)
    if preflight['panel_sha256'] != plan.PANEL_FILES['dev192'][1]:
        raise RuntimeError('the dev192 panel is not the planned one')
    facts['dev192'] = {'path': plan.PANEL_FILES['dev192'][0], 'sha256': preflight['panel_sha256']}
    if len(rows200) != 200 or len(panel['rows']) != 192:
        raise RuntimeError('the panels do not hold 200 and 192 rows')
    native = {'order': [r['id'] for r in rows200], 'rows': rows200,
              'family': {r['id']: r['group'] for r in rows200},
              'direction': {r['id']: r['direction'] for r in rows200}}
    dev = {'order': [r['token_record_sha256'] for r in panel['rows']],
           'family': {r['token_record_sha256']: r['semantic_family'] for r in panel['rows']},
           'direction': {r['token_record_sha256']: r['direction'] for r in panel['rows']},
           'screen': [r['token_record_sha256'] for r in panel['rows'] if r['screen']],
           'by_key': {r['token_record_sha256']: r for r in panel['rows']}}
    return facts, {'native200': native, 'dev192': dev}


def reference_scores(meta):
    """chrF++ of T0, N0 and T1 on both panels by row key, and what their files carry besides."""
    scores, facts, stored = {'native200': {}, 'dev192': {}}, {}, {}
    for arm in REFERENCES:
        name, sha, model = plan.REFERENCES[arm]['native200']
        facts['native200:' + arm] = plan.verified(host(name), sha)
        result = plan.read_json(host(name))
        rows, native = plan.reference_rows_native200(result, model), meta['native200']
        if len(rows) != 200 or set(rows) != set(native['order']):
            raise RuntimeError('the native200 scores of %s are not the 200 rows of the panel' % arm)
        flagged = set()
        for direction in plan.DIRECTIONS:
            for key, names in result['directions'][direction][model]['flag_ids'].items():
                if 'digits_differ_from_reference' in names:
                    flagged.add(key)
        scores['native200'][arm] = {
            key: {'chrfpp': value, 'family': native['family'][key], 'finish': None,
                  'digit_multiset_diff': key in flagged} for key, value in rows.items()}
        name, sha = plan.REFERENCES[arm]['dev192']
        facts['dev192:' + arm] = plan.verified(host(name), sha)
        records, dev = plan.read_json(host(name)), meta['dev192']
        if len(records) != 192 or {r['token_record_sha256'] for r in records} != set(dev['order']) \
                or any(r['arm'] != arm for r in records):
            raise RuntimeError('the dev192 records of %s are not the 192 rows of that arm' % arm)
        scores['dev192'][arm] = {
            r['token_record_sha256']: {'chrfpp': r['chrfpp'], 'family': dev['family'][r['token_record_sha256']],
                                       'finish': r['finish'], 'digit_multiset_diff': bool(r['digit_multiset_diff'])}
            for r in records}
        stored[arm] = {
            'native200_speed': {key: result['metrics'][model][key] for key in SPEED_KEYS},
            'native200_capped': {d: result['directions'][d][model]['length_finish'] for d in plan.DIRECTIONS},
            'native200_dir': name.rsplit('/', 1)[0] + '/' + model,
            'dev192_records': records, 'dev192_dir': name.rsplit('/', 1)[0]}
    return scores, facts, stored


def rescore_native200(rows, directory):
    """The stored answers of one native200 run scored again with the project's chrF++, matched to
    the panel rows through the prompt token ids. A row answered twice must score the same."""
    by_prompt = {}
    for row in rows:
        by_prompt.setdefault(tuple(row['prompt_ids']), []).append(row)
    scores = {}
    for item in sorted(p for p in Path(directory).iterdir() if p.is_dir() and p.name.startswith('request-')):
        request, response = plan.read_json(item / 'request.json'), plan.read_json(item / 'response.json')
        matched = by_prompt.get(tuple(request['prompt']), [])
        if len(matched) != 1:
            continue
        scores.setdefault(matched[0]['id'], set()).add(
            l02_eval.chrfpp(response['content'].strip(), matched[0]['reference']))
    return {key: sorted(values) for key, values in scores.items()}


def dense_scores(version, meta):
    """The dense batches: every one a terminal chain whose worker receipt matches its chain receipt
    (r8_common.terminal), run on the frozen prompts with this plan, the planned model, protocol
    and server, over the rows of the two panels."""
    scores, facts, kept = {'native200': {}, 'dev192': {}}, {}, {}
    frozen_path = Path(plan.PROMPTS % version) / 'receipt.json'
    frozen = plan.read_json(frozen_path)
    for arm in DENSE:
        batch = plan.batch_name('native', arm, version)
        source, receipt = r8_common.terminal(batch)
        room = source / arm
        records = plan.read_json(room / 'records.json')
        identity = receipt['identity']
        if receipt.get('arm') != arm or receipt.get('rows') != DENSE_ROWS or len(records) != DENSE_ROWS:
            raise RuntimeError('%s holds %s rows of %s' % (batch, receipt.get('rows'), receipt.get('arm')))
        if identity['model']['sha256'] != plan.ARMS[arm]['model_sha256'] \
                or identity['protocol']['sha256'] != plan.RUNTIME['protocol_sha256'] \
                or identity['binary']['sha256'] != plan.RUNTIME['binary_sha256']:
            raise RuntimeError('%s ran another model, protocol or server than the plan names' % batch)
        if identity['prompts']['sha256'] != frozen['arms'][arm]['sha256'] \
                or identity['prompts_receipt_sha256'] != plan.sha256_file(frozen_path):
            raise RuntimeError('%s ran on prompts other than the frozen ones' % batch)
        if receipt['code_sha256']['dense_plan.py'] != plan.sha256_file(HERE / 'dense_plan.py'):
            raise RuntimeError('%s ran another plan than this analysis reads' % batch)
        for panel_name in plan.PANELS:
            rows = [r for r in records if r['panel'] == panel_name]
            if {r['key'] for r in rows} != set(meta[panel_name]['order']):
                raise RuntimeError('%s: the %s rows are not the rows of the panel' % (batch, panel_name))
            scores[panel_name][arm] = {
                r['key']: {'chrfpp': r['chrfpp'], 'family': meta[panel_name]['family'][r['key']],
                           'finish': r['finish'], 'digit_multiset_diff': bool(r['digit_multiset_diff'])}
                for r in rows}
        facts[arm] = {'batch': batch, 'source_commit': receipt['source_commit'],
                      'chain_receipt_sha256': plan.sha256_file(source.with_name(batch + '.chain_receipt.json')),
                      'records_sha256': plan.sha256_file(room / 'records.json'),
                      'worker_receipt_sha256': plan.sha256_file(source / 'worker_receipt.json')}
        kept[arm] = {'receipt': receipt, 'records': records,
                     'raw': plan.read_json(room / 'raw-v100-only.json')}
    return scores, facts, kept


def direction_keys(meta, panel_name, direction):
    return [key for key in meta[panel_name]['order'] if meta[panel_name]['direction'][key] == direction]


def anchor_check(scores, meta):
    """T0 and N0 reproduce the numbers the earlier runs published, panel by panel and direction."""
    out = {}
    for panel_name in plan.PANELS:
        for direction in plan.DIRECTIONS:
            keys = direction_keys(meta, panel_name, direction)
            for arm in (plan.TEACHER, plan.RETAINED):
                value = core.mean([scores[panel_name][arm][key]['chrfpp'] for key in keys])
                expected = plan.ANCHORS[panel_name][arm][direction]
                out['%s:%s:%s' % (panel_name, direction, arm)] = {
                    'value': value, 'published': expected,
                    'within_tolerance': core.within(value, expected, plan.ANCHOR_TOLERANCE)}
    return out


def tables(scores, meta, stored):
    """Mean chrF++, end counts and digit flags of every arm, by panel and direction."""
    out = {}
    for panel_name in plan.PANELS:
        for direction in plan.DIRECTIONS:
            keys, item = direction_keys(meta, panel_name, direction), {}
            for arm in ARMS:
                rows = [scores[panel_name][arm][key] for key in keys if key in scores[panel_name][arm]]
                if not rows:
                    continue
                entry = {'rows': len(rows), 'chrfpp_mean': core.mean([r['chrfpp'] for r in rows]),
                         'number_errors': sum(bool(r['digit_multiset_diff']) for r in rows)}
                if rows[0]['finish'] is not None:
                    entry.update(eos=sum(r['finish'] == 'eos' for r in rows),
                                 capped=sum(r['finish'] == 'length' for r in rows))
                else:
                    entry.update(capped=stored[arm]['native200_capped'][direction])
                item[arm] = entry
            out['%s:%s' % (panel_name, direction)] = item
    for direction in plan.DIRECTIONS:
        keys = [key for key in meta['dev192']['screen'] if meta['dev192']['direction'][key] == direction]
        out['screen64:%s' % direction] = {
            arm: {'rows': sum(key in scores['dev192'][arm] for key in keys),
                  'chrfpp_mean': core.mean([scores['dev192'][arm][key]['chrfpp'] for key in keys
                                            if key in scores['dev192'][arm]]),
                  'capped': sum(scores['dev192'][arm][key]['finish'] == 'length' for key in keys
                                if key in scores['dev192'][arm])}
            for arm in ARMS if any(key in scores['dev192'][arm] for key in keys)}
    return out


def paired_deltas(scores, meta):
    """Every dense arm against N0 and T0, by panel and direction."""
    out = {}
    for panel_name in plan.PANELS:
        for direction in plan.DIRECTIONS:
            keys = direction_keys(meta, panel_name, direction)
            for arm in DENSE:
                for control in (plan.RETAINED, plan.TEACHER):
                    value = core.paired(scores[panel_name][arm], scores[panel_name][control], keys)
                    if value:
                        out['%s:%s:%s_minus_%s' % (panel_name, direction, arm, control)] = value
    return out


def speed_table(stored, kept):
    """Decode speed, prefill time, model bytes and GPU memory, as each measurement recorded them."""
    out = {}
    for arm in REFERENCES:
        out[arm] = {'native200': dict(stored[arm]['native200_speed'], source='the earlier native200 run of this arm'),
                    'dev192': dict(core.speed_from_records(stored[arm]['dev192_records']),
                                   model_bytes=plan.REFERENCES[arm]['model_bytes'], source='the R7 native batch')}
    out['T0']['note'] = 'K128 does not fit the card: 40 expert layers ran on the CPU, so its speed is not GPU-resident'
    for arm in DENSE:
        receipt, records = kept[arm]['receipt'], kept[arm]['records']
        out[arm] = {panel_name: dict(core.speed_from_records([r for r in records if r['panel'] == panel_name]),
                                     model_bytes=plan.ARMS[arm]['model_bytes'], source='R39-D01')
                    for panel_name in plan.PANELS}
        out[arm]['vram_mib_after_load'] = receipt['vram_mib_after_load']
        out[arm]['vram_mib_peak_sampled'] = receipt['vram_mib_peak_sampled']
        out[arm]['layers_on_gpu'] = receipt['layers_on_gpu']
    return out


def prior_classes():
    """The classes the R7 review authored for T0, N0 and the other arms of SCREEN-64."""
    out = {}
    if PRIOR_REVIEW.is_file():
        for row in plan.read_json(PRIOR_REVIEW)['rows']:
            for arm, item in row['systems'].items():
                out[(row['key'], arm)] = item['class']
    return out


def class_tables(classes, screen, direction):
    """Classes of every arm on SCREEN-64 and the transitions of each dense arm against N0 and T0."""
    keys = [key[:12] for key in screen]
    by_arm = {arm: {key: classes[(key, arm)] for key in keys if (key, arm) in classes} for arm in ARMS}
    out = {'all': {arm: core.class_counts(by_arm[arm]) for arm in ARMS if by_arm[arm]}, 'transitions': {}}
    for name in plan.DIRECTIONS:
        chosen = [key[:12] for key in screen if direction[key] == name]
        out[name] = {arm: core.class_counts({k: v for k, v in by_arm[arm].items() if k in chosen})
                     for arm in ARMS if by_arm[arm]}
    for arm in DENSE:
        for control in (plan.RETAINED, plan.TEACHER):
            if by_arm[arm] and by_arm[control]:
                out['transitions']['%s_vs_%s' % (arm, control)] = core.transitions(by_arm[control], by_arm[arm])
    return out


def reference_text(stored, meta):
    """The stored text of T0, N0 and T1 on the development rows, by row key."""
    out = {}
    for arm in REFERENCES:
        raw = plan.read_json(host(stored[arm]['dev192_dir'] + '/raw-v100-only.json'))
        out[arm] = {meta['dev192']['order'][item['index']]: item['text'] for item in raw}
    return out


def review_sheet(meta, scores, texts, kept):
    """The SCREEN-64 rows with the text of every arm, for the authored classes. Text stays on the V100."""
    dense_text = {arm: {item['key']: item['text'] for item in kept[arm]['raw']} for arm in DENSE}
    sheet = []
    for key in meta['dev192']['screen']:
        row = meta['dev192']['by_key'][key]
        outputs = {}
        for arm in ARMS:
            if key not in scores['dev192'][arm]:
                continue
            text = dense_text[arm][key] if arm in DENSE else texts[arm].get(key)
            outputs[arm] = {'text': text, 'text_sha256': plan.hash_text(text), 'finish': scores['dev192'][arm][key]['finish'],
                            'chrfpp': scores['dev192'][arm][key]['chrfpp']}
        sheet.append({'key': key[:12], 'panel': row['panel'], 'direction': row['direction'],
                      'family': row['semantic_family'], 'source': row['source'], 'reference': row['reference'],
                      'outputs': outputs})
    return sheet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', type=int, default=1)
    parser.add_argument('--name', required=True)
    parser.add_argument('--marks', default='')
    args = parser.parse_args()
    target = Path(plan.ROOT, 'r39-d01-analysis-%s' % args.name)
    if target.exists():
        raise SystemExit('the analysis directory exists; not repeated')

    facts, meta = panel_rows()
    scores, reference_facts, stored = reference_scores(meta)
    check = anchor_check(scores, meta)
    failed = {name: item for name, item in check.items() if not item['within_tolerance']}
    if failed:
        raise SystemExit('a reference does not reproduce its published number: ' + json.dumps(failed, sort_keys=True))
    rescored = {}
    for arm in (plan.TEACHER, plan.RETAINED):
        values = rescore_native200(meta['native200']['rows'], host(stored[arm]['native200_dir']))
        worst = max((abs(v[0] - scores['native200'][arm][key]['chrfpp']) for key, v in values.items()), default=None)
        if len(values) != 200 or any(len(v) != 1 for v in values.values()) \
                or worst is None or worst > RESCORE_TOLERANCE:
            raise SystemExit('the stored native200 scores of %s do not reproduce under the project chrF++ '
                             '(rows %d, largest difference %s)' % (arm, len(values), worst))
        rescored[arm] = {'rows': len(values), 'max_abs_difference': worst}
    dense, dense_facts, kept = dense_scores(args.version, meta)
    for panel_name in plan.PANELS:
        scores[panel_name].update(dense[panel_name])

    classes = prior_classes()
    marks = core.parse_marks(Path(args.marks).read_text(encoding='utf-8')) if args.marks else {}
    classes.update({key: mark['class'] for key, mark in marks.items()})
    report = {
        'status': STATUS, 'version': args.version, 'name': args.name, 'scope': plan.SCOPE, 'rules': plan.RULES,
        'anchors': check, 'native200_rescored': rescored,
        'inputs': {'panels': facts, 'references': reference_facts, 'dense_batches': dense_facts},
        'tables': tables(scores, meta, stored), 'paired': paired_deltas(scores, meta),
        'speed': speed_table(stored, kept),
        'screen64_classes': class_tables(classes, meta['dev192']['screen'], meta['dev192']['direction']),
        'dense_classes_authored': bool(marks),
        'marks_sha256': plan.sha256_file(args.marks) if args.marks else None,
        'code_sha256': {name: plan.sha256_file(HERE / name) for name in CODE},
        'limitations': [
            'one author reads the classes on 64 screening rows of an exposed development panel',
            'the cap of a dense arm on a development row is never below the cap the K128/K64 arms had',
            'native200 is an exposed research panel and the development rows are exposed: nothing here is an '
            'independent qualification',
            'the references were produced by earlier runs with their own batches; only the dense arms were run here']}
    sheet = review_sheet(meta, scores, reference_text(stored, meta), kept)
    target.mkdir(mode=0o700)
    with (target / 'review-sheet.json').open('x', encoding='utf-8') as handle:
        json.dump(sheet, handle, ensure_ascii=False, indent=1)
    plan.write_new_json(str(target / 'analysis.json'), report)
    if args.marks:
        plan.write_new_json(str(target / 'classes.json'), {
            'marks_sha256': report['marks_sha256'],
            'marks': {'%s %s' % key: value for key, value in sorted(marks.items())}})
    print(json.dumps({'status': STATUS, 'directory': str(target), 'anchors_reproduced': True,
                      'native200_rescored': rescored, 'dense_classes_authored': bool(marks)}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
