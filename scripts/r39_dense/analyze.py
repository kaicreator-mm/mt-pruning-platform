"""R39-D01: the comparison. CPU only, torch-free; runs on the V100 where the raw outputs are.

    python3 -I -B scripts/r39_dense/analyze.py --version 3 --name v2 [--marks MARKS.txt]

Two readings of chrF++, both through the project implementation (char 6, word 2, beta 2): the
corpus-level score of a direction (the per-sentence match statistics summed over its rows: the
statistic the native200 results publish) and the mean of the per-sentence scores (the statistic
the R7 development panel publishes). Reads the three dense batches (each a terminal chain that
ran on the frozen prompts with this plan), the references T0, N0 and T1 the plan names with
their hashes, and the two panels. Before a dense arm is read, T0 and N0 must reproduce the
numbers the earlier runs published, with the statistic each of those runs used, scored again on
the answers those runs stored.

Writes, once, into r39-d01-analysis-<name>/: analysis.json (hashes, counts and scores, no text),
review-sheet.json (the SCREEN-64 texts for the authored classes; stays on the V100) and, with
--marks, classes.json (the class of every dense output on SCREEN-64: the mark it was read with,
else the class of the classified output of the row with the same text; no text).
"""
import argparse
import collections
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
SCORE_TOLERANCE = 1e-6            # a score scored again on a stored text against the stored score
SPEED_KEYS = ('decode_tok_s', 'prefill_ms_per_token', 'vram_peak_mib', 'model_bytes', 'wall_seconds', 'requests')
STATISTIC = {'native200': 'corpus_level_chrfpp', 'dev192': 'sentence_mean_chrfpp'}   # what each panel published
PRIOR_REVIEW = REPO / 'docs/research/r38-r7/b03/semantic-review-v3-20261218.json'
CLASS_FIELDS = ('class', 'facts', 'fluency', 'note')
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


def direction_keys(meta, panel_name, direction):
    return [key for key in meta[panel_name]['order'] if meta[panel_name]['direction'][key] == direction]


def reference_scores(meta):
    """chrF++ of T0, N0 and T1 on both panels by row key, and what their files carry besides."""
    scores, facts, stored = {'native200': {}, 'dev192': {}}, {}, {}
    for arm in REFERENCES:
        name, sha, model = plan.REFERENCES[arm]['native200']
        facts['native200:' + arm] = plan.verified(host(name), sha)
        result = plan.read_json(host(name))
        native_dir = name.rsplit('/', 1)[0] + '/' + model      # <run>/<model>/request-NNN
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
            'native200_corpus': {d: result['directions'][d][model]['chrf_pp'] for d in plan.DIRECTIONS},
            'native200_dir': native_dir,
            'dev192_records': records, 'dev192_dir': name.rsplit('/', 1)[0]}
    return scores, facts, stored


def reference_texts(meta):
    """The reference of every row by key, from the two panels."""
    out = {row['id']: row['reference'] for row in meta['native200']['rows']}
    out.update({key: row['reference'] for key, row in meta['dev192']['by_key'].items()})
    return out


def native200_answers(rows, directory):
    """The stored answers of one native200 run by panel row id, matched through the prompt token
    ids. The earlier runs asked every prompt more than once (three passes for K128 and K96, two
    repeats for the Fusion file): the answers to one prompt must be one text. A request whose
    prompt is not a panel row is not read."""
    by_prompt = {}
    for row in rows:
        by_prompt.setdefault(tuple(row['prompt_ids']), []).append(row)
    groups = {}
    for item in sorted(p for p in Path(directory).iterdir() if p.is_dir() and p.name.startswith('request-')):
        request, response = plan.read_json(item / 'request.json'), plan.read_json(item / 'response.json')
        matched = by_prompt.get(tuple(request['prompt']), [])
        if len(matched) == 1:
            groups.setdefault(matched[0]['id'], []).append(response['content'].strip())
    texts = {}
    for key, group in groups.items():
        if len(set(group)) != 1:
            raise RuntimeError('the stored answers to native200 row %s are not one text' % key)
        texts[key] = group[0]
    return texts


def stored_dev192_text(stored, meta):
    """The stored text of T0, N0 and T1 on the development rows, by row key."""
    out = {}
    for arm in REFERENCES:
        raw = plan.read_json(host(stored[arm]['dev192_dir'] + '/raw-v100-only.json'))
        out[arm] = {meta['dev192']['order'][item['index']]: item['text'] for item in raw}
    return out


def segment_statistics(hypothesis, reference):
    """The chrF++ match statistics of one sentence as the project implementation counts them:
    per n-gram order [hypothesis count, reference count, matches]."""
    orders = range(1, l02_eval.WORD_ORDER + 1)
    hyp = l02_eval._char_ngrams(hypothesis, l02_eval.CHAR_ORDER)
    hyp += [l02_eval._word_ngrams(l02_eval._remove_punctuation(hypothesis), n) for n in orders]
    ref = l02_eval._char_ngrams(reference, l02_eval.CHAR_ORDER)
    ref += [l02_eval._word_ngrams(l02_eval._remove_punctuation(reference), n) for n in orders]
    return [value for h, r in zip(hyp, ref) for value in l02_eval._match_statistics(h, r)]


def corpus_chrfpp(statistics):
    """The corpus-level chrF++ of summed sentence statistics (the project's corpus statistic)."""
    if not statistics:
        return None
    return l02_eval._f_score([sum(column) for column in zip(*statistics)])


def direction_stats(panel_name, direction, arm, outputs, references, meta):
    """The per-sentence statistics of one arm on one direction; None where a text is missing."""
    texts = outputs.get(arm, {})
    keys = direction_keys(meta, panel_name, direction)
    if not keys or not all(key in texts for key in keys):
        return None
    return {key: segment_statistics(texts[key], references[key]) for key in keys}


def anchor_check(scores, meta, stats):
    """T0 and N0 reproduce the numbers the earlier runs published, with the statistic each panel
    published: native200 the corpus-level score, scored again on the stored answers; the
    development panel the mean of the per-sentence scores."""
    out = {}
    for panel_name in plan.PANELS:
        for direction in plan.DIRECTIONS:
            keys = direction_keys(meta, panel_name, direction)
            for arm in (plan.TEACHER, plan.RETAINED):
                if panel_name == 'native200':
                    value = corpus_chrfpp(list(stats[(panel_name, direction, arm)].values()))
                else:
                    value = core.mean([scores[panel_name][arm][key]['chrfpp'] for key in keys])
                expected = plan.ANCHORS[panel_name][arm][direction]
                out['%s:%s:%s' % (panel_name, direction, arm)] = {
                    'statistic': STATISTIC[panel_name], 'value': value, 'published': expected,
                    'within_tolerance': core.within(value, expected, plan.ANCHOR_TOLERANCE)}
    return out


def published_corpus(stored, stats):
    """The corpus-level chrF++ of T0, N0 and T1 on native200, scored again on the stored answers,
    against the chrf_pp each result file carries."""
    out = {}
    for arm in REFERENCES:
        out[arm] = {}
        for direction in plan.DIRECTIONS:
            value = corpus_chrfpp(list(stats[('native200', direction, arm)].values()))
            expected = stored[arm]['native200_corpus'][direction]
            out[arm][direction] = {'scored_again': value, 'published': expected,
                                   'within_tolerance': core.within(value, expected, plan.ANCHOR_TOLERANCE)}
    return out


def text_score_check(scores, stats):
    """Per arm and direction, the largest difference between a stored per-sentence score and the
    score of the text that arm stored."""
    out = {}
    for (panel_name, direction, arm), segment in sorted(stats.items()):
        out['%s:%s:%s' % (panel_name, direction, arm)] = max(
            (abs(l02_eval._f_score(segment[key]) - scores[panel_name][arm][key]['chrfpp'])
             for key in segment), default=None)
    return out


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


def wrapped_in_backticks(text):
    """An answer the model wrapped in a pair of backticks, as the prompt shows the source."""
    return len(text) > 2 and text.startswith('`') and text.endswith('`')


def backtick_report(texts, keys, references):
    """Supplementary reading: how many answers carry a wrapping pair of backticks, their mean
    score as returned, and the mean with that pair removed. The tables score the answers as
    returned; nothing is stripped there."""
    wrapped = [key for key in keys if key in texts and wrapped_in_backticks(texts[key])]
    if not wrapped:
        return {'rows': 0}
    return {'rows': len(wrapped),
            'chrfpp_mean_as_returned': core.mean([l02_eval.chrfpp(texts[key], references[key]) for key in wrapped]),
            'chrfpp_mean_without_the_pair': core.mean(
                [l02_eval.chrfpp(texts[key][1:-1].strip(), references[key]) for key in wrapped])}


def tables(scores, meta, stored, stats, outputs, references):
    """Per panel and direction: mean chrF++, corpus-level chrF++, end counts and digit flags of
    every arm that has scores; how many answers are wrapped in backticks."""
    out = {}
    for panel_name in plan.PANELS:
        for direction in plan.DIRECTIONS:
            keys, item = direction_keys(meta, panel_name, direction), {}
            for arm in ARMS:
                by_key = scores[panel_name].get(arm, {})
                rows = [by_key[key] for key in keys if key in by_key]
                if not rows:
                    continue
                entry = {'rows': len(rows), 'chrfpp_mean': core.mean([r['chrfpp'] for r in rows]),
                         'number_errors': sum(bool(r['digit_multiset_diff']) for r in rows)}
                if rows[0]['finish'] is not None:
                    entry.update(eos=sum(r['finish'] == 'eos' for r in rows),
                                 capped=sum(r['finish'] == 'length' for r in rows))
                else:
                    entry.update(capped=stored[arm]['native200_capped'][direction])
                segment = stats.get((panel_name, direction, arm))
                if segment is not None:
                    entry['chrfpp_corpus'] = corpus_chrfpp(list(segment.values()))
                    entry['backtick_wrapped'] = backtick_report(outputs.get(arm, {}), keys, references)
                item[arm] = entry
            out['%s:%s' % (panel_name, direction)] = item
    for direction in plan.DIRECTIONS:
        keys = [key for key in meta['dev192']['screen'] if meta['dev192']['direction'][key] == direction]
        out['screen64:%s' % direction] = {
            arm: {'rows': sum(key in by_key for key in keys),
                  'chrfpp_mean': core.mean([by_key[key]['chrfpp'] for key in keys if key in by_key]),
                  'capped': sum(by_key[key]['finish'] == 'length' for key in keys if key in by_key)}
            for arm in ARMS for by_key in [scores['dev192'].get(arm, {})] if any(key in by_key for key in keys)}
    return out


def paired_deltas(scores, meta, stats):
    """Every dense arm against N0 and T0, by panel and direction: the paired per-sentence deltas
    with their family bootstrap, and the corpus-level difference with its paired bootstrap."""
    out = {}
    for panel_name in plan.PANELS:
        for direction in plan.DIRECTIONS:
            keys = direction_keys(meta, panel_name, direction)
            for arm in DENSE:
                for control in (plan.RETAINED, plan.TEACHER):
                    item = {}
                    value = core.paired(scores[panel_name].get(arm, {}), scores[panel_name].get(control, {}), keys)
                    if value:
                        item['sentence_mean'] = value
                    boot = core.paired_corpus_bootstrap(stats.get((panel_name, direction, control)),
                                                        stats.get((panel_name, direction, arm)), corpus_chrfpp)
                    if boot:
                        item['corpus'] = boot
                    if item:
                        out['%s:%s:%s_minus_%s' % (panel_name, direction, arm, control)] = item
    return out


def speed_table(stored, kept):
    """Decode speed, prefill time, model bytes and GPU memory, as each measurement recorded them."""
    out = {}
    for arm in REFERENCES:
        out[arm] = {'native200': dict(stored[arm]['native200_speed'], source='the earlier native200 run of this arm'),
                    'dev192': dict(core.speed_from_records(stored[arm]['dev192_records']),
                                   model_bytes=plan.REFERENCES[arm]['model_bytes'], source='the R7 native batch')}
    out['T0']['note'] = ('K128 does not fit the card: its 40 expert layers ran on the CPU in both runs, under the '
                         'older r20-r1 server (the R7 development run at 2 tokens a second), so its speed is not '
                         'that of a GPU-resident model')
    for arm in DENSE:
        receipt, records = kept[arm]['receipt'], kept[arm]['records']
        out[arm] = {panel_name: dict(core.speed_from_records([r for r in records if r['panel'] == panel_name]),
                                     model_bytes=plan.ARMS[arm]['model_bytes'], source='R39-D01')
                    for panel_name in plan.PANELS}
        out[arm]['vram_mib_after_load'] = receipt['vram_mib_after_load']
        out[arm]['vram_mib_peak_sampled'] = receipt['vram_mib_peak_sampled']
        out[arm]['layers_on_gpu'] = receipt['layers_on_gpu']
    return out


def prior_classes(sheet):
    """The classes the R7 review authored for T0, N0 and T1 on SCREEN-64, each bound to the text it
    was read on: the hash of that review must be the hash of the text the panels store."""
    out = {}
    if PRIOR_REVIEW.is_file():
        for row in plan.read_json(PRIOR_REVIEW)['rows']:
            for arm, item in row['systems'].items():
                out[(row['key'], arm)] = {name: item[name] for name in CLASS_FIELDS + ('text_sha256',)}
    for row in sheet:
        for arm, item in row['outputs'].items():
            if (row['key'], arm) in out and out[(row['key'], arm)]['text_sha256'] != item['text_sha256']:
                raise RuntimeError('the R7 review classified another text for %s %s' % (row['key'], arm))
    return out


def dense_classes(sheet, prior, marks):
    """The class of every dense output on SCREEN-64: its mark, else the class of the classified output
    with the same text. A mark may name a dense output of a row of the sheet only; with marks every
    dense output is classified, or the classes are not written."""
    outputs = {(row['key'], arm) for row in sheet for arm in row['outputs']}
    stray = sorted('%s %s' % key for key in marks if key not in outputs or key[1] not in DENSE)
    if stray:
        raise SystemExit('a mark names an output that is not a dense output of a row of SCREEN-64: %s' % stray)
    classified = dict(prior)
    classified.update(marks)
    classes, unclassified = core.inherit_classes(sheet, classified, DENSE)
    if marks and unclassified:
        raise SystemExit('a dense output on SCREEN-64 has neither a mark nor a classified output with the same '
                         'text: %s' % sorted(unclassified))
    if not marks:
        classes = {}                  # without the authored classes the dense arms are not classified
    return classes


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


def review_sheet(meta, scores, dev_texts, kept):
    """The SCREEN-64 rows with the text of every arm, for the authored classes. Text stays on the V100."""
    dense_text = {arm: {item['key']: item['text'] for item in kept[arm]['raw']} for arm in DENSE}
    sheet = []
    for key in meta['dev192']['screen']:
        row = meta['dev192']['by_key'][key]
        outputs = {}
        for arm in ARMS:
            if key not in scores['dev192'].get(arm, {}):
                continue
            text = dense_text[arm][key] if arm in DENSE else dev_texts[arm].get(key)
            outputs[arm] = {'text': text, 'text_sha256': plan.hash_text(text),
                            'finish': scores['dev192'][arm][key]['finish'],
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
    references = reference_texts(meta)
    dev_texts = stored_dev192_text(stored, meta)
    outputs = {}
    for arm in REFERENCES:
        outputs[arm] = dict(native200_answers(meta['native200']['rows'], host(stored[arm]['native200_dir'])))
        outputs[arm].update(dev_texts[arm])
    stats = {(p, d, arm): direction_stats(p, d, arm, outputs, references, meta)
             for p in plan.PANELS for d in plan.DIRECTIONS for arm in REFERENCES}
    missing = [key for key, value in stats.items() if value is None]
    if missing:
        raise SystemExit('a reference arm stored no text for %s' % (missing,))
    check = anchor_check(scores, meta, stats)
    failed = {name: item for name, item in check.items() if not item['within_tolerance']}
    if failed:
        raise SystemExit('a reference does not reproduce its published number: ' + json.dumps(failed, sort_keys=True))
    reproduced = published_corpus(stored, stats)
    failed = {'%s:%s' % (arm, d): item for arm, value in reproduced.items() for d, item in value.items()
              if not item['within_tolerance']}
    if failed:
        raise SystemExit('a published native200 corpus score is not reproduced from the stored answers: '
                         + json.dumps(failed, sort_keys=True))
    dense, dense_facts, kept = dense_scores(args.version, meta)
    for panel_name in plan.PANELS:
        scores[panel_name].update(dense[panel_name])
    for arm in DENSE:
        outputs[arm] = {item['key']: item['text'] for item in kept[arm]['raw']}
    stats.update({(p, d, arm): direction_stats(p, d, arm, outputs, references, meta)
                  for p in plan.PANELS for d in plan.DIRECTIONS for arm in DENSE})
    missing = [key for key, value in stats.items() if value is None]
    if missing:
        raise SystemExit('an arm stored no text for %s' % (missing,))
    text_scores = text_score_check(scores, stats)
    failed = {name: value for name, value in text_scores.items() if value is None or value > SCORE_TOLERANCE}
    if failed:
        raise SystemExit('a stored per-sentence score is not the score of the stored text: '
                         + json.dumps(failed, sort_keys=True))

    sheet = review_sheet(meta, scores, dev_texts, kept)
    prior = prior_classes(sheet)
    marks = core.parse_marks(Path(args.marks).read_text(encoding='utf-8')) if args.marks else {}
    authored = dense_classes(sheet, prior, marks)
    classes = {key: item['class'] for key, item in prior.items()}
    classes.update({key: item['class'] for key, item in authored.items()})
    sources = {arm: {'marks': sum(item['source'] == 'mark' for (key, name), item in authored.items() if name == arm),
                     'inherited': sorted({'%s: %d' % (source, count) for source, count in
                                          collections.Counter(item['source'] for (key, name), item in authored.items()
                                                             if name == arm and item['source'] != 'mark').items()})}
               for arm in DENSE}
    report = {
        'status': STATUS, 'version': args.version, 'name': args.name, 'scope': plan.SCOPE, 'rules': plan.RULES,
        'statistic_of_each_panel': STATISTIC,
        'anchors': check, 'native200_corpus_reproduced': reproduced,
        'text_score_max_abs_difference': text_scores,
        'inputs': {'panels': facts, 'references': reference_facts, 'dense_batches': dense_facts},
        'tables': tables(scores, meta, stored, stats, outputs, references), 'paired': paired_deltas(scores, meta, stats),
        'speed': speed_table(stored, kept),
        'screen64_classes': class_tables(classes, meta['dev192']['screen'], meta['dev192']['direction']),
        'dense_classes_authored': bool(marks),
        'dense_classes_sources': sources,
        'marks_sha256': plan.sha256_file(args.marks) if args.marks else None,
        'code_sha256': {name: plan.sha256_file(HERE / name) for name in CODE},
        'limitations': [
            'one author reads the classes on 64 screening rows of an exposed development panel',
            'a dense output with the text of a classified output of the same row carries that class; '
            'classes.json says of each output whether it was read or inherited',
            'the cap of a dense arm on a development row is never below the cap the K128/K64 arms had',
            'native200 is an exposed research panel and the development rows are exposed: nothing here is an '
            'independent qualification',
            'the corpus-level bootstrap of this analysis resamples rows with the standard library generator; it '
            'follows the paired bootstrap of the project in method and seed, not in its random stream',
            'answers are scored as the server returned them; an arm that wraps answers in backticks loses a little '
            'chrF++ to them, which the backtick_wrapped counts and their supplementary reading show',
            'the references were produced by earlier runs with their own batches; only the dense arms were run here']}
    target.mkdir(mode=0o700)
    with (target / 'review-sheet.json').open('x', encoding='utf-8') as handle:
        json.dump(sheet, handle, ensure_ascii=False, indent=1)
    plan.write_new_json(str(target / 'analysis.json'), report)
    if args.marks:
        plan.write_new_json(str(target / 'classes.json'), {
            'marks_sha256': report['marks_sha256'],
            'outputs': {'%s %s' % key: {name: item[name] for name in CLASS_FIELDS + ('source',)}
                        for key, item in sorted(authored.items())}})
    print(json.dumps({'status': STATUS, 'directory': str(target), 'anchors_reproduced': True,
                      'native200_corpus_reproduced': {arm: all(v['within_tolerance'] for v in value.values())
                                                      for arm, value in reproduced.items()},
                      'dense_classes_authored': bool(marks)}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
