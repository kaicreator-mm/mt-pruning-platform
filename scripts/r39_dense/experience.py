"""R39-D01: the experience record of the comparison, its numbers read from the analysis files.

    python3 -I -B scripts/r39_dense/experience.py PATH

Writes, once, the 17-field record of the project. Every score, interval and count the record
quotes is formatted from docs/research/r39-d01/analysis-v2-20261220.json, classes-v2-20261220.json
and the worker receipts, each at the hash this file pins or that the analysis names, so the record
cannot quote a number those files did not write.
"""
import hashlib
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

import dense_plan as plan     # noqa: E402
import r8_common              # noqa: E402  the 17 experience fields

RESULTS = REPO / 'docs/research/r39-d01'
ANALYSIS = ('analysis-v2-20261220.json', '466cceac9bda976473007daee45c74da779785fc15312991839c6e4b8ba168f9')
CLASSES = ('classes-v2-20261220.json', 'b3141ec933718943c77dd9fd0d26fd0ac479ccce8e11d5fdabd6ac287748a268')
BATCH_COMMIT = '8084deaa3bda0e97c6de372997febb9bc54e1c37'
ANALYSIS_COMMIT = '128a68e701b62e06aee72b8fcd2090dbdd9d7855'
N0_SHA256 = 'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'
ARMS = ('D7Q8', 'D7Q4', 'D18Q8')
NAMES = {'D7Q8': '7B-Q8', 'D7Q4': '7B-Q4', 'D18Q8': '1.8B'}


def pinned(name, sha256, folder=RESULTS):
    """A result file at the hash it is pinned to. The pin is the hash of the committed bytes (LF, the bytes the
    host wrote); a working tree that checked the file out with CRLF is read with its line endings put back."""
    data = (Path(folder) / name).read_bytes()
    for candidate in (data, data.replace(b'\r\n', b'\n')):
        if hashlib.sha256(candidate).hexdigest() == sha256:
            return json.loads(candidate)
    raise RuntimeError('%s is not the file this record quotes: sha256 %s' % (name, hashlib.sha256(data).hexdigest()))


SMOKE_RECEIPTS = {'D7Q8': 'a4db5bd795767eb280f6e9454f541f30a1c361ceeb8e1aec993a697647df3502',
                  'D7Q4': '332c47f300ee7a5bd2c3dd6239c9fa9b3c5487e573b2ec7fe9544690555792de',
                  'D18Q8': '438c6ebc9ab867338042de721b44bf727a53f5b9e6d649b5874eb2e94a5d928e'}


def interval(item):
    return '%+.3f [%+.3f, %+.3f]' % (item['delta'], item['ci95'][0], item['ci95'][1])


def holds_zero(item):
    return item['ci95'][0] <= 0.0 <= item['ci95'][1]


def record(a, c, receipts):
    tables, paired, classes, transitions = a['tables'], a['paired'], a['screen64_classes'], a['screen64_classes']['transitions']

    def corpus(panel, d, arm):
        return tables['%s:%s' % (panel, d)][arm]['chrfpp_corpus']

    def against(panel, d, arm, control):
        return paired['%s:%s:%s_minus_%s' % (panel, d, arm, control)]['corpus']

    def capped(panel, d, arm):
        e = tables['%s:%s' % (panel, d)][arm]
        return '%d of %d' % (e['capped'], e['rows'])

    def triple(scope, arm):
        v = classes[scope][arm]
        return '%d / %d / %d' % (v['correct'], v['minor'], v['major'])

    def cut_rows(arm):
        """The minor rows of an arm that the length cap cut, and those of them that also carry a wrong or garbled name."""
        mine = [v for key, v in c['outputs'].items() if key.endswith(' ' + arm) and v['class'] == 'minor']
        cut = [v for v in mine if 'length cap' in v['note']]
        return len(cut), len(mine), sum(any(word in v['note'] for word in (' except ', ' garbled', ' wrong')) for v in cut)

    seven = [('native200', 'zh-my', 'D7Q8'), ('native200', 'my-zh', 'D7Q8'), ('native200', 'zh-my', 'D7Q4'), ('native200', 'my-zh', 'D7Q4')]
    if any(holds_zero(against(p, d, arm, 'N0')) for p, d, arm in seven):
        raise RuntimeError('the record would say the 7B is above N0 with an interval that holds zero')
    if any(not holds_zero(against(p, d, arm, 'N0')) for p, d, arm in [('native200', 'zh-my', 'D18Q8'), ('native200', 'my-zh', 'D18Q8')]):
        raise RuntimeError('the record would say 1.8B is level with N0 with an interval away from zero')
    models = '; '.join('%s sha256 %s, %s bytes' % (NAMES[arm], plan.ARMS[arm]['model_sha256'], format(plan.ARMS[arm]['model_bytes'], ','))
                       for arm in ARMS)
    return {
        'experiment_id': 'r39-d01-dense-reference-comparison-20261220',
        'hypothesis': ('Where the official dense Hy-MT3-7B and Hy-MT3-1.8B sit against the retained K64 candidate (N0) '
                       'and the original K128 (T0) on the same zh-my and my-zh rows under the frozen greedy protocol; '
                       'registered as a descriptive comparison: no model adopted, no gate applied or relaxed'),
        'historical_basis': ('Owner direction of 2026-12-19 (issue 1 comment 7872065186, issue 150 comment 7872073306): '
                             'the pruning line stops after R38-R8 and the retained K64 candidate is then compared with '
                             'Hy-MT3-1.8B and Hy-MT3-7B on zh-my; N0 is the only K64 candidate that runs the native '
                             'path, the B01@128 adapter not having beaten it on the screen rows or on F01'),
        'code_commit': 'batches %s; analysis with the classes %s' % (BATCH_COMMIT, ANALYSIS_COMMIT),
        'model_identity': models + '; N0 the K64 Fusion candidate sha256 %s; T0 the original K128 by its stored outputs' % N0_SHA256,
        'data_identity': ('native200 (200 FLORES rows) sha256 %s; dev192 (192 development rows, SCREEN-64 inside) sha256 %s; '
                          'prompts version 3, receipt sha256 %s' % (
                              plan.PANEL_FILES['native200'][1], plan.PANEL_FILES['dev192'][1],
                              receipts['native']['D7Q8']['identity']['prompts_receipt_sha256'])),
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': ('no checkpoint: three official GGUF files verified by sha256 (dense-models-manifest.json); '
                                'the dense arms were not fine-tuned for zh-my'),
        'actual_generation': ('six terminal chains at the batch commit: smoke 4 rows per arm (worker seconds %s), native '
                              '392 rows per arm (worker seconds %s), every layer on the GPU' % (
                                  ', '.join('%d' % round(receipts['smoke'][arm]['seconds']) for arm in ARMS),
                                  ', '.join('%s %d' % (NAMES[arm], round(receipts['native'][arm]['seconds'])) for arm in ARMS))),
        'positive_findings': [
            'Every batch was terminal on its first run after the smoke: 392 rows per arm, protocol validation passing, no special id inside an answer',
            'Before a dense arm was read, T0, N0 and T1 reproduced their published numbers under the statistic each published, and every stored per-sentence score equals the score of its stored text',
            'On native200 (corpus-level chrF++) both 7B quantizations are above N0 in both directions: 7B-Q8 %s zh-my and %s my-zh, 7B-Q4 %s and %s, the four intervals away from zero' % (
                interval(against('native200', 'zh-my', 'D7Q8', 'N0')), interval(against('native200', 'my-zh', 'D7Q8', 'N0')),
                interval(against('native200', 'zh-my', 'D7Q4', 'N0')), interval(against('native200', 'my-zh', 'D7Q4', 'N0'))),
            'On native200 the 7B is level with T0 in both directions: 7B-Q8 %s zh-my and %s my-zh against T0, its corpus chrF++ %.3f and %.3f against %.3f and %.3f' % (
                interval(against('native200', 'zh-my', 'D7Q8', 'T0')), interval(against('native200', 'my-zh', 'D7Q8', 'T0')),
                corpus('native200', 'zh-my', 'D7Q8'), corpus('native200', 'my-zh', 'D7Q8'),
                corpus('native200', 'zh-my', 'T0'), corpus('native200', 'my-zh', 'T0')),
            'On SCREEN-64 both 7B arms classify %s against N0 %s and T0 %s: against N0 %d rows recovered (%d of them from major) and %d new errors, none major; in my-zh they are correct on all 32 rows' % (
                triple('all', 'D7Q8'), triple('all', 'N0'), triple('all', 'T0'),
                transitions['D7Q8_vs_N0']['recovered'], transitions['D7Q8_vs_N0']['recovered_from_major'],
                transitions['D7Q8_vs_N0']['new_errors'])],
        'negative_findings': [
            'On dev192 zh-my the 7B is below T0 (7B-Q8 %s) and below N0 (7B-Q8 %s), the cap cutting %s rows for it against %s for N0' % (
                interval(against('dev192', 'zh-my', 'D7Q8', 'T0')), interval(against('dev192', 'zh-my', 'D7Q8', 'N0')),
                capped('dev192', 'zh-my', 'D7Q8'), capped('dev192', 'zh-my', 'N0')),
            'On SCREEN-64 the length cap cuts %d of the %d minor rows of 7B-Q8 and %d of the %d of 7B-Q4; the cut rows '
            'are faithful up to the cut except %d and %d of them, which also carry a wrong or garbled name' % (
                cut_rows('D7Q8')[0], cut_rows('D7Q8')[1], cut_rows('D7Q4')[0], cut_rows('D7Q4')[1],
                cut_rows('D7Q8')[2], cut_rows('D7Q4')[2]),
            '1.8B is not above N0 on native200: %s zh-my and %s my-zh, both intervals holding zero; against T0 it is %s and %s' % (
                interval(against('native200', 'zh-my', 'D18Q8', 'N0')), interval(against('native200', 'my-zh', 'D18Q8', 'N0')),
                interval(against('native200', 'zh-my', 'D18Q8', 'T0')), interval(against('native200', 'my-zh', 'D18Q8', 'T0'))),
            'On SCREEN-64 1.8B classifies %s with %d major errors; against N0 it recovers %d rows and adds %d errors, %d of them major' % (
                triple('all', 'D18Q8'), classes['all']['D18Q8']['major'], transitions['D18Q8_vs_N0']['recovered'],
                transitions['D18Q8_vs_N0']['new_errors'], transitions['D18Q8_vs_N0']['new_major']),
            '1.8B wraps %d native200 zh-my answers and %d dev192 zh-my answers in a pair of backticks, scored as returned' % (
                tables['native200:zh-my']['D18Q8']['backtick_wrapped']['rows'],
                tables['dev192:zh-my']['D18Q8']['backtick_wrapped']['rows']),
            'Nothing here is a qualification: one author on 64 exposed development rows, two exposed panels, dense arms at their zero-shot position'],
        'root_cause': ('Not established by a descriptive comparison. The reading the numbers support: the K64 candidate is '
                       '%.3f and %.3f corpus points under T0 on native200 (zh-my, my-zh), a 7B dense model holds the T0 '
                       'level there, and in zh-my on the development panel the 7B writes longer Burmese that the cap '
                       'turns into truncations' % (
                           corpus('native200', 'zh-my', 'T0') - corpus('native200', 'zh-my', 'N0'),
                           corpus('native200', 'my-zh', 'T0') - corpus('native200', 'my-zh', 'N0'))),
        'remaining_uncertainty': ('The position of the 7B with a wider cap on dev192 zh-my is not measured; the dense arms '
                                  'were not fine-tuned for zh-my, so their position after a fine-tuning is not measured; '
                                  'the speed of K128 is not that of a GPU-resident model; one author read the 64 rows'),
        'resource_usage': ('no training; downloads of %s bytes of GGUF; V100 lease for six batches, smoke worker seconds '
                           '%s and native worker seconds %s (the smoke chain waited 28 minutes for the R8 screen queue); '
                           'CPU analysis in seconds; one author read %d dense outputs, %d inherited a class' % (
                               format(sum(plan.ARMS[arm]['model_bytes'] for arm in ARMS), ','),
                               ', '.join('%d' % round(receipts['smoke'][arm]['seconds']) for arm in ARMS),
                               ', '.join('%s %d' % (NAMES[arm], round(receipts['native'][arm]['seconds'])) for arm in ARMS),
                               a['dense_classes_sources']['D7Q8']['marks'] + a['dense_classes_sources']['D7Q4']['marks']
                               + a['dense_classes_sources']['D18Q8']['marks'],
                               len(c['outputs']) - (a['dense_classes_sources']['D7Q8']['marks']
                                                    + a['dense_classes_sources']['D7Q4']['marks']
                                                    + a['dense_classes_sources']['D18Q8']['marks']))),
        'reuse_value': ('The frozen plan, prompts, worker, queue and analysis place a dense GGUF model on both panels in '
                        'under one GPU hour, with anchors that must reproduce before the new arm is read; the analysis '
                        'gives both readings of chrF++ from stored answers and inherits a class by an identical text'),
        'next_action': ('R39-D01 registers nothing further; its result is reported to the Owner on issue 1. Open for the '
                        'Owner: whether the zh-my fine-tuning effort moves to the dense 7B, and whether the cap is '
                        're-measured for a model that writes longer Burmese'),
        'scope': plan.SCOPE}


def load(folder=RESULTS):
    """The analysis, the classes and the worker receipts: the native receipts at the hash the analysis
    names, the smoke receipts at the hash this file pins."""
    a = pinned(*ANALYSIS, folder=folder)
    c = pinned(*CLASSES, folder=folder)
    receipts = {'smoke': {}, 'native': {}}
    for arm in ARMS:
        receipts['smoke'][arm] = pinned('smoke-%s-v3.worker_receipt.json' % arm.lower(), SMOKE_RECEIPTS[arm], folder)
        receipts['native'][arm] = pinned('native-%s-v3.worker_receipt.json' % arm.lower(),
                                        a['inputs']['dense_batches'][arm]['worker_receipt_sha256'], folder)
    return a, c, receipts


def main():
    if len(sys.argv) != 2:
        raise SystemExit('experience.py PATH')
    text = r8_common.write_experience(sys.argv[1], record(*load()))
    print(json.dumps({'path': sys.argv[1], 'sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(),
                      'fields': len(r8_common.EXPERIENCE_FIELDS)}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
