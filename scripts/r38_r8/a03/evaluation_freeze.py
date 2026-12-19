"""R38-R8 A03: freeze the generation-evaluation protocol of the round. CPU, standard library only.

  /usr/bin/python3 -I -B scripts/r38_r8/a03/evaluation_freeze.py --output DIR --code-commit SHA

Run on the V100, where the development panels and the training dataset live. The node binds
what every quality measurement of R8 is read against: the A03 v1 panels of R7 (SCREEN-64 and
the 192 rows that contain it), their identity, the decoding configurations of the two runtimes,
the scoring, the historical baselines, the control of every strategy, the selection rule and
the blind review order. It verifies that no development text is an exact or a near duplicate of
a training text of the A01 v1 dataset (the rule of R7: 0.80 character trigram Jaccard in either
language), per fit group; it records what exists for the independent evaluation of Q01 without
reading any candidate sentence. No model is loaded and no GPU is used.

The gate thresholds are those the R00 baseline registered from the R8 README; nothing here
changes a threshold.
"""
import argparse
import datetime
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[0], HERE.parents[0] / 'a02', HERE.parents[1] / 'r38_r7', HERE.parents[1] / 'r38_r7' / 'a03',
           HERE.parents[1] / 'r38_r7' / 'a01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r8_common  # noqa: E402

import textutil  # noqa: E402

STATUS = 'R38_R8_A03_EVALUATION_PROTOCOL_FROZEN'
EXPERIMENT = 'r38-r8-a03-evaluation-freeze-20261218'
R7 = r8_common.REPO / 'docs/research/r38-r7'
RESULTS = r8_common.REPO / 'docs/research/r38-r8/results'
BASELINES = R7 / 'a03/baselines-v3-20261218.json'
DERIVED = 'r38-r7-a03-baselines-derived-v3'
DIRECTIONS = ('my-zh', 'zh-my')
ARMS = ('S0', 'S1', 'T0', 'T1')
TORCH_ARMS, NATIVE_ARMS = ('S0', 'S1'), ('T0', 'T1')
RUNTIMES = {'S0': 'torch_full_prefix', 'S1': 'torch_full_prefix', 'T0': 'native', 'T1': 'native'}
PAIRS = ('S0_minus_T0', 'S0_minus_T1', 'S1_minus_S0', 'S1_minus_T0', 'S1_minus_T1', 'T1_minus_T0')
PAIRED_KEYS = ('mean_paired_delta', 'bootstrap_95', 'improved', 'worsened', 'same_score', 'identical_outputs',
               'first_capped', 'second_capped', 'pairs', 'families')
TRANSITION_KEYS = ('recovered_errors', 'new_errors', 'new_major_errors', 'better_class', 'worse_class', 'rows')
BOOTSTRAP = {'resamples': 1000, 'unit': 'semantic family', 'interval': 0.95, 'seed': 20261217}
CLASSES = ('correct', 'minor', 'major')
CLASS_RULES = {
    'correct': 'the meaning of the source is kept, key facts included',
    'minor': 'a wrong word, an awkward phrase or a dropped detail that does not change the meaning',
    'major': 'wrong meaning, a changed key fact (number, negation, entity, role), an omitted main clause, '
             'or unintelligible output'}
PUBLISHED_SPLITS_SHA256 = 'db5cc8ba1e982f55a29fddebb263bc8fa99f24aa21685a2185c2a735170750e5'
REVIEW_SEED = 20261218                 # the permutation of the blind review sheets
CAP_RULE = (64, 48, 384)               # min, headroom over the reference, max

SCORING = {
    'primary': 'paired chrF++ of every output against its reference (sacrebleu chrF++ through l02_eval.score_texts, '
               'character order 6), the mean of the per-row paired differences, per direction',
    'semantic': 'one authored class per output: ' + '; '.join('%s: %s' % item for item in CLASS_RULES.items()),
    'naturalness': 'for zh-my only: natural, awkward or broken Burmese',
    'transitions': 'recovered and new errors by class transition against the control, minor and major counted',
    'further': 'repetition, truncation and cap rates; numbers and entities; negation and roles; omissions',
    'bootstrap': BOOTSTRAP,
    'rule': 'no single chrF++ or NLL value substitutes for the classes; a small panel or an interval that '
            'crosses zero is stated as uncertain; in my-zh the R7 screening rows disagreed in sign between '
            'chrF++ and the authored classes'}

REVIEW = {
    'author': 'one authored reviewer of the Builder session, as the R7 reviews were; the limit is stated with '
              'every result',
    'blinding': 'a review sheet shows, per row, the source, the reference and the outputs of every system of '
                'the batch under neutral labels (A, B, C ...) in the order of a seeded permutation (seed %d, '
                'one draw per row); the label-to-arm key is written beside the sheet and is not opened until '
                'every mark of the batch is authored' % REVIEW_SEED,
    'identical_outputs': 'an output equal to an earlier marked text of the same row key inherits that mark by '
                         'text hash; it is not judged again and is not counted as a new judgement',
    'order': 'rows in token-record hash order inside each panel and direction, my-zh before zh-my; every row '
             'of a batch is marked for every system; no row is skipped',
    'record': 'per output: class, facts kept or lost, an English note, Burmese fluency for zh-my; raw text '
              'stays on the V100',
    'binding': 'the marks are bound to the outputs by row key and hypothesis hash after the sheet is closed; '
               'the bound review is part of the node result'}

CONTROLS = {
    'D04': ['S0 on the same torch full-prefix path (the A03 baseline)', 'the isomorphic CE-only arm of the same '
            'structure, data order and update budget', 'the zero compensation on the training path'],
    'N02': ['S0', 'a parameter-matched adapter without memory', 'the static memory arm'],
    'L01': ['L0, the base forward', 'the direct correction of the W15_16 visit (the matched direct adapter)',
            'the bare extra shared visit', 'L5, the compute-matched non-recurrent control, registered before any '
            'training', 'the off pair of every arm'],
    'L02': ['the direct state-distillation arm of the same budget', 'the CE-only arm'],
    'B02': ['the zero intervention on the same student state'],
    'X01': ['S0 (the full gate)', 'the matched ablation of each mechanism', 'the other candidate when a '
            'combination is tried'],
    'Q01': ['S0 and T0 on the independent set', 'the retention group'],
    'Q02': ['the native S0 under the same runtime', 'the Fusion anchor for speed'],
    'rule': 'a candidate gain is computed only against controls of its own path: a torch full-prefix candidate '
            'against torch controls, a native candidate against native controls, and a cached candidate only after '
            'its qualification (README P01 and P02); the distance to T0 and the historical S0-minus-T0 pairs are '
            'reported as distances and are never read as a candidate gain; speed is compared on one runtime under '
            'one load only'}

SELECTION = {
    'screen': 'SCREEN-64 under R7-GATE-v1: paired chrF++ >= 0 in both directions and at most one new major class '
              'against the matched control; two consecutive valid screen failures close the strategy',
    'full': 'all 192 rows under R7-GATE-v1: paired chrF++ >= 0 and correct share not below the control in both '
            'directions, zero new major classes, at least one net recovery, no direction with more capped or '
            'truncated outputs',
    'pass_through': 'one candidate that passes the full gate is carried to Q01 as it is',
    'several': 'the best single and at most one complementary combination are compared; the interaction is '
               'reported per direction; when the combination fails the single is kept',
    'order': 'net recoveries, then the gain of the weaker direction, then total bytes; the smallest passing '
             'implementation is preferred to a larger one',
    'budget': 'S0 fills the delivery limit of 11,294,002,976 bytes; every added projection, index or bypass '
              'weight counts as delivery; a merge or requantization that changes behaviour is a new candidate'}

INDEPENDENT_REQUIREMENTS = [
    'new for R8: no model output, judgement or selection of this round exists on any of its rows',
    'evaluation-only source, qualified for research use, bidirectional',
    'no exact or near duplicate (0.80 trigram Jaccard) of any training row of A01 v1, of any development panel '
    'row, or of the 32 R6.1 screening rows',
    'sealed before use: the list of row identities and its sha256 committed before the first generation; the '
    'sentences are not read by the Builder before Q01',
    'never used to tune, select or build an index; a failed Q01 is not followed by another set']


class Checks:
    def __init__(self):
        self.items = []

    def add(self, name, ok, detail):
        self.items.append({'name': name, 'ok': bool(ok), 'detail': detail})
        return bool(ok)

    def failed(self):
        return [item['name'] for item in self.items if not item['ok']]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def classes_from_marks(text, direction_of):
    """Per direction the authored classes of one arm from its marks file (`KEY ARM CLASS FACTS
    [FLUENCY] : NOTE`); a line whose class or row key is unknown is counted apart."""
    counts = {d: Counter() for d in DIRECTIONS}
    unparsed = Counter()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        words = line.split(' : ')[0].split()
        direction = direction_of.get(words[0]) if len(words) >= 4 else None
        if direction is None or words[2] not in CLASSES:
            unparsed['unknown key' if direction is None else words[2]] += 1
            continue
        counts[direction][words[2]] += 1
        counts[direction]['facts_lost'] += words[3] == 'lost'
        if len(words) >= 5:
            counts[direction]['fluency_' + words[4]] += 1
    return {d: dict(counts[d]) for d in DIRECTIONS}, dict(unparsed)


def development(panel, preflight, manifest, protocol_sha256, checks):
    """The panels, the screening subset and the decoding configurations."""
    rows = panel['rows']
    screen = [row for row in rows if row['screen']]
    tree_rows = {r['token_record_sha256']: r for r in manifest['rows']}
    low, headroom, high = CAP_RULE
    checks.add('panel_identity', preflight['panel_sha256'] == manifest['panel_sha256'] and len(rows) == 192
               and len(screen) == 64 and sorted(tree_rows) == sorted(r['token_record_sha256'] for r in rows),
               'panels.json equals its in-tree manifest (%s); 192 rows, 64 screening'
               % preflight['panel_sha256'][:16])
    same = all(tree_rows[r['token_record_sha256']]['family'] == r['semantic_family'] and
               tree_rows[r['token_record_sha256']]['screen'] == r['screen'] for r in rows)
    checks.add('screen_identity', same and all(row['screen'] == (row['index'] < 8) for row in rows),
               'SCREEN-64 is the rows of index 0 to 7 of every panel and direction; every row is its own family')
    checks.add('panel_rows_not_trainable', not any(row['train_allowed'] for row in rows)
               and all(row['reference_quality'] == 'adequate' for row in rows),
               'no development row is trainable and every reference is judged adequate')
    checks.add('generation_cap_rule', all(row['generation_cap'] == min(high, max(low, row['reference_tokens'] + headroom))
                                          for row in rows),
               'the cap of every row is min(%d, max(%d, reference tokens + %d))' % (high, low, headroom))
    return {
        'panels': {'batch': preflight['panel_batch'], 'panel_sha256': preflight['panel_sha256'],
                   'labels_sha256': preflight['labels_sha256'], 'csv_sha256': preflight['csv_sha256'],
                   'status': preflight['status'], 'source_commit': preflight['source_commit'],
                   'rows': len(rows), 'families': len({row['semantic_family'] for row in rows}),
                   'rows_by_panel_direction': dict(sorted(Counter('%s:%s' % (row['panel'], row['direction'])
                                                                  for row in rows).items())),
                   'isolation_of_r7': preflight['isolation'], 'exposure_scan_of_r7': preflight['exposure']},
        'screen_64': {'rule': 'the rows of index 0 to 7 of each panel and direction',
                      'rows': len(screen),
                      'rows_by_direction': {d: sum(row['direction'] == d for row in screen) for d in DIRECTIONS},
                      'pool_role': dict(Counter(tree_rows[r['token_record_sha256']]['pool_role'] for r in screen)),
                      'token_records_sha256': digest(sorted(r['token_record_sha256'] for r in screen))},
        'full_192': {'rule': 'all 192 rows; when the 64 screened rows are identical only the other 128 are generated',
                     'rows': len(rows),
                     'difficulty': dict(Counter(str(tree_rows[r['token_record_sha256']]['difficulty']) for r in rows)),
                     'prompt_tokens_max': max(tree_rows[r['token_record_sha256']]['prompt_tokens'] for r in rows)},
        'decoding': {
            'torch': 'full-prefix greedy, one arm per lease; the cached decoder is not admitted for torch outputs '
                     '(R7 kvcheck: KV_CACHE_DIVERGENCE_DO_NOT_USE)',
            'native': 'the frozen greedy protocol of the A03 arm, sha256 %s' % protocol_sha256,
            'generation_cap': 'min(%d, max(%d, reference tokens + %d)) per row, as the panels were built'
                              % (high, low, headroom),
            'max_prompt_plus_cap': max(row['start'] + row['generation_cap'] for row in rows),
            'native_context': 2048, 'end_of_sequence': 120025}}


def isolation(dataset, development_rows, split, checks):
    """Development texts against the training texts, per fit group, and the memory rule."""
    index = textutil.NearDuplicates(
        ('dev:%s:%s' % (row['panel'], row['token_record_sha256'][:12]), textutil.normalize(text))
        for row in development_rows for text in (row['source'], row['reference']))
    hits, examples = Counter(), []
    for row in dataset:
        group = split['rows'][row['token_record_sha256']]['group']
        for text in (row['source'], row['target']):
            normalized = textutil.normalize(text)
            for label in index.matches(normalized):
                kind = 'exact' if label in index.exact.get(normalized, []) else 'near'
                hits['%s:%s' % (kind, group)] += 1
                examples.append([row['token_record_sha256'][:12], label, group])
    checks.add('development_vs_training', not hits,
               'no development text is an exact or a near duplicate of a training text (%d training texts against '
               '%d development texts)' % (2 * len(dataset), 2 * len(development_rows)))
    return {'rule': 'normalized exact or character trigram Jaccard >= %.2f in either language'
                    % textutil.NEAR_DUPLICATE_JACCARD,
            'training_rows': len(dataset), 'development_rows': len(development_rows), 'hits': dict(hits),
            'examples': examples[:8],
            'memory': {
                'rule': 'an R8 memory index is built from fit rows only; its keys are compared with the development '
                        'texts by the same rule before any memory arm is generated (N01)',
                'historical_index': 'the R4 M02 N-gram index (fitted on twelve ALT110 rows) is history and is not '
                                     'reused by R8 (R7 N01/N02 negative)'}}


def historical(panel_sha256, checks):
    """The four R7 baselines on SCREEN-64, bound to their files."""
    baselines = read(BASELINES)
    direction_of = {row['token_record_sha256'][:12]: row['direction'] for row in read(R7 / 'a03/manifest-v1.json')['rows']}
    arms, problems = {}, []
    for arm in ARMS:
        identity, facts = baselines['identity'].get(arm, {}), baselines['arms'].get(arm, {})
        marks = R7 / 'a03/review' / ('screen-%s-marks.txt' % arm.lower())
        classes, unparsed = classes_from_marks(marks.read_text(encoding='utf-8'), direction_of)
        marked = sum(classes[d].get(c, 0) for d in DIRECTIONS for c in CLASSES)
        arms[arm] = dict(identity, runtime=facts.get('runtime'), meaning=facts.get('meaning'),
                         chrfpp_mean_by_group={name: g['chrfpp_mean'] for name, g in facts.get('groups', {}).items()},
                         capped_by_group={name: g['capped'] for name, g in facts.get('groups', {}).items()},
                         classes_on_screen=classes, marks_file=marks.name, marks_sha256=r8_common.sha256_file(marks),
                         outputs_inheriting_a_mark=64 - marked, unparsed_marks=unparsed)
        if identity.get('status') != 'CHAIN_TERMINAL' or facts.get('runtime') != RUNTIMES[arm]:
            problems.append('%s is not a terminal %s arm' % (arm, RUNTIMES[arm]))
        if sum(g['rows'] for g in facts.get('groups', {}).values()) != 64:
            problems.append('%s does not hold the 64 screening rows' % arm)
        if unparsed:
            problems.append('%s has unparseable marks %s' % (arm, unparsed))
    paired, transitions = {}, {}
    for name in PAIRS:
        first, second = name.split('_minus_')
        paired[name] = {'all': {d: {k: baselines['paired'][name]['all:' + d][k] for k in PAIRED_KEYS}
                                for d in DIRECTIONS},
                        'by_panel_direction': {key: {k: value[k] for k in ('mean_paired_delta', 'bootstrap_95',
                                                                           'improved', 'worsened')}
                                               for key, value in baselines['paired'][name].items()
                                               if not key.startswith('all:') and all(k in value for k in (
                                                   'mean_paired_delta', 'bootstrap_95', 'improved', 'worsened'))}}
        transitions[name] = {'all': {d: baselines['comparisons']['%s-vs-%s' % (first, second)]['all:' + d]
                                     for d in DIRECTIONS}}
    checks.add('historical_baselines_bound',
               baselines.get('derived') == DERIVED and set(baselines['identity']) == set(ARMS)
               and baselines.get('panel_sha256') == panel_sha256
               and baselines.get('bootstrap') == {k: BOOTSTRAP[k] for k in ('resamples', 'seed', 'unit')}
               and set(baselines['paired']) == set(PAIRS) and not problems,
               'the four R7 arms, each CHAIN_TERMINAL on the 64 screening rows of the bound panel, classes from '
               'their marks files, family bootstrap of 1000 resamples; files baselines-v3-20261218.json %s and '
               'four marks files' % r8_common.sha256_file(BASELINES)[:16] + ('' if not problems else '; ' + '; '.join(problems)))
    return {'file': BASELINES.name, 'sha256': r8_common.sha256_file(BASELINES), 'derived': baselines.get('derived'),
            'rows_compared': 64, 'bootstrap': baselines.get('bootstrap'), 'arms': arms,
            'paired_chrfpp': paired, 'class_transitions': transitions,
            'rows_never_generated_in_r7': baselines.get('missing_row_count'),
            'complete_panel': baselines.get('complete_panel'), 'limitations': baselines.get('limitations'),
            'note': baselines.get('note'), 'kvcheck': baselines.get('kvcheck'),
            'promotion': 'history: R7 adopted none of these as a new model'}


def independent(manifest_rows, labels, checks):
    """What exists for Q01, counted from the labels; no candidate sentence is read."""
    used = {(row['source_sha256'], row['direction']) for row in manifest_rows}
    families = {row['family'] for row in manifest_rows}
    known = {(row['source_sha256'], row['direction']) for row in labels}
    rest = [row for row in labels if row['reference_quality'] == 'adequate'
            and (row['source_sha256'], row['direction']) not in used]
    fresh = [row for row in rest if row['family'] not in families]
    checks.add('independent_set_recorded', used <= known,
               'no sealed independent research set exists at A03; of the %d labelled evaluation-only candidates '
               '%d are judged adequate, %d of them are outside the development panels and %d also outside their '
               'families' % (len(labels), sum(r['reference_quality'] == 'adequate' for r in labels), len(rest), len(fresh)))
    return {
        'status': 'NOT_SEALED_AT_A03', 'affects': 'the independent verdict of Q01 only; nothing else waits for it',
        'requirement': INDEPENDENT_REQUIREMENTS,
        'candidate_pool': {
            'source': 'the %d labelled evaluation-only OmniL2L candidates of R7 A03' % len(labels),
            'adequate': sum(r['reference_quality'] == 'adequate' for r in labels),
            'adequate_not_in_panels': len(rest), 'in_families_outside_the_panels': len(fresh),
            'rows_by_direction': {d: sum(row['direction'] == d for row in fresh) for d in DIRECTIONS},
            'families': len({row['family'] for row in fresh}),
            'caveat': 'they share the pool and the labelling of the development panels; a fresh exposure scan '
                      'outside the protected directories, the isolation check against the training rows and the '
                      'sealing of the identity list are preconditions of Q01'},
        'prohibited_sources': ['F01 rows, answers and feedback (history only)', 'Native200', '#13 FINAL_NEW',
                               'holdout rows', '#95 HOLD data']}


def experience_record(result, code_commit):
    failed = result['checks_failed']
    pool = result['independent_set']['candidate_pool']
    positive = [c['detail'] for c in result['checks'] if c['ok']]
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': 'One frozen protocol lets every candidate of the round be read against the same rows, the '
                      'same controls and the same classes, so that a gain in one place is comparable to a loss in another',
        'historical_basis': 'the evaluation rules R7 froze on 2026-12-17 (R7 README section 5, R7-GATE-v1) and the '
                            'gates of the R8 README registered by R00',
        'code_commit': code_commit,
        'model_identity': 'none loaded; the baselines are quoted: S0 %s, T0 %s' % (
            result['historical_baselines']['arms']['S0']['batch'],
            result['historical_baselines']['arms']['T0']['batch']),
        'data_identity': 'A03 v1 panels %s (192 rows, SCREEN-64) and A01 v1 %s (600 rows)' % (
            result['development']['panels']['panel_sha256'], result['training_dataset_sha256']),
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': 'none',
        'actual_generation': 'none (the historical baselines are quoted from %s)' % BASELINES.name,
        'positive_findings': positive if not failed else ['checks not passed: %s' % failed],
        'negative_findings': [
            'no sealed independent research set exists; %d labelled candidates outside the panel families could be '
            'sealed for Q01 after an exposure scan' % pool['in_families_outside_the_panels'],
            'the reviewer is one author and the panels are small: 64 screening rows, 192 in all'] + (
            ['checks not passed: %s' % failed] if failed else []),
        'root_cause': 'not a failure' if not failed else 'see checks_failed',
        'remaining_uncertainty': 'the remaining candidates share the pool of the development panels; whether they '
                                 'qualify as an independent set is decided when Q01 is reached, not here',
        'resource_usage': 'CPU only on the V100: %s s, standard library, no model, no GPU, no lease'
                          % round(result['seconds'], 1),
        'reuse_value': 'docs/research/r38-r8/results/A03/evaluation.json is the protocol every later node cites',
        'next_action': 'every candidate of D04, N02 and L01 is screened on SCREEN-64 against its registered control',
        'scope': 'R38_R8_PROTOCOL_FREEZE_NOT_A_QUALITY_RESULT'}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--output', required=True, help='a new directory for evaluation.json and the experience')
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    started = time.monotonic()
    import dataset_factory  # noqa: E402
    import panels  # noqa: E402
    import splits as split_module  # noqa: E402
    checks = Checks()
    panel, preflight = panels.load_panels(1)
    dataset, dataset_manifest = dataset_factory.load_dataset(1)
    meta = json.loads((textutil.ROOT / 'r38-r7-b01-same-state-v1/positions.json').read_bytes())
    split = split_module.build(dataset, meta)
    manifest = read(R7 / 'a03/manifest-v1.json')
    protocol = read(BASELINES)['identity']['T0']['protocol_sha256']
    checks.add('split_identity', split_module.digest(split) == PUBLISHED_SPLITS_SHA256,
               'the split rebuilt on this host is the published assignment %s' % PUBLISHED_SPLITS_SHA256[:16])
    result = {
        'schema': 'R38-R8-A03-EVALUATION-FREEZE-v1', 'node': 'A03',
        'written_at_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'code_commit': args.code_commit, 'splits_sha256': split_module.digest(split),
        'training_dataset_sha256': dataset_manifest['train_sha256'],
        'development': development(panel, preflight, manifest, protocol, checks),
        'isolation': isolation(dataset, panel['rows'], split, checks),
        'scoring': SCORING, 'review': REVIEW, 'controls_by_strategy': CONTROLS, 'selection': SELECTION,
        'gates': read(RESULTS / 'R00/baseline.json')['evaluation_gates'],
        'historical_baselines': historical(preflight['panel_sha256'], checks),
        'independent_set': independent(manifest['rows'], panels.load_labels(), checks),
        'seconds': time.monotonic() - started, 'promotion_eligible': False}
    failed = checks.failed()
    result.update(status=STATUS if not failed else 'R38_R8_A03_PROTOCOL_REFUSED', checks=checks.items, checks_failed=failed)
    out = Path(args.output)
    out.mkdir(mode=0o700, exist_ok=False)
    with (out / 'evaluation.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(result, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    r8_common.write_experience(out / (EXPERIMENT + '.yaml'), experience_record(result, args.code_commit))
    print(json.dumps({'status': result['status'], 'checks': len(result['checks']), 'failed': failed,
                      'isolation': result['isolation']['hits'],
                      'independent': result['independent_set']['candidate_pool']}, sort_keys=True, indent=1))
    return 0 if not failed else 1


if __name__ == '__main__':
    raise SystemExit(main())
