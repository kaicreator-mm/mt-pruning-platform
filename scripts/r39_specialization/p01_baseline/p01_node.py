"""P01: the receipt of the node, from the registered budget, the identity record and the baseline
runs. CPU; torch-free. Reads only what the other parts wrote.

  python -I -B scripts/r39_specialization/p01_baseline/p01_node.py [--out NAME]

The published numbers of R39-D01 on dev192 are reused as numbers (its analysis file, by hash);
no stored answer of that comparison is read, and nothing of native200 enters this node.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
SCRIPTS = NODES.parent
REPO = SCRIPTS.parent
for _p in (NODES, HERE, REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import p01_scores  # noqa: E402
import p01_budget  # noqa: E402
import common  # noqa: E402

NODE = 'P01'
ANALYSIS = REPO / 'docs' / 'research' / 'r39-d01' / 'analysis-v2-20261220.json'
ANALYSIS_SHA256 = '466cceac9bda976473007daee45c74da779785fc15312991839c6e4b8ba168f9'
GGUF_ARMS = {'hy-mt3-1.8b': ('D18Q8',), 'hy-mt3-7b': ('D7Q8', 'D7Q4')}
HF_ARMS = {'hy-mt3-1.8b': ('hf18-fp16',), 'hy-mt3-7b': ('hf7-nf4',)}
ROWS_PER_DIRECTION = 96


def published(path=ANALYSIS):
    """The dev192 numbers R39-D01 published, by arm and direction, with the speed it measured."""
    if common.sha(path.read_bytes().replace(b'\r\n', b'\n')) != ANALYSIS_SHA256:   # as committed
        raise RuntimeError('the analysis of R39-D01 is not the file its README names')
    analysis = common.read_json(path)
    arms = ('T0', 'N0', 'D18Q8', 'D7Q8', 'D7Q4')
    return {'file': path.name, 'sha256': ANALYSIS_SHA256,
            'dev192': {arm: {d: {k: analysis['tables']['dev192:%s' % d][arm][k]
                                 for k in ('rows', 'chrfpp_mean', 'chrfpp_corpus', 'eos', 'capped', 'number_errors', 'backtick_wrapped')}
                             for d in common.DIRECTIONS} for arm in arms},
            'screen64': {arm: {d: {k: analysis['tables']['screen64:%s' % d][arm][k]
                                   for k in ('rows', 'chrfpp_mean', 'capped')} for d in common.DIRECTIONS} for arm in arms},
            'speed': {arm: {'dev192': analysis['speed'][arm]['dev192'], 'vram_mib_after_load': analysis['speed'][arm]['vram_mib_after_load'],
                            'vram_mib_peak_sampled': analysis['speed'][arm]['vram_mib_peak_sampled']} for arm in ('D18Q8', 'D7Q8', 'D7Q4')}}


def checks(model, identity, runs):
    """What qualifies one model, each check on its own."""
    own = identity['models'][model]
    agreement = own['config']['agreement']
    complete = bool(runs) and all(r['panel']['rows'] == 2 * ROWS_PER_DIRECTION for r in runs.values()) and all(
        r['tables']['all'][d].get('rows') == ROWS_PER_DIRECTION for r in runs.values() for d in common.DIRECTIONS)
    return {
        'hf_weights_verified': own['weights_status'] == 'VERIFIED',
        'tokenizer_files_verified': own['tokenizer_files_status'] == 'VERIFIED',
        'tokenizer_identical_to_the_native_arms': own['tokenizer_against_r39_d01']['status'] == 'IDENTICAL',
        'gguf_files_verified': all(identity['gguf'].get(arm, {}).get('status') == 'VERIFIED' for arm in GGUF_ARMS[model]),
        'config_agrees_with_the_gguf_header': all(agreement[k] for k in ('layers', 'width', 'vocabulary')),
        'baseline_recorded_in_both_directions': complete,
    }


def truncation_control(model, runs, before):
    """The 7B question of R39-D01 in numbers: the rows the cap cut before and under the registered budget."""
    out = {}
    for arm, run in runs.items():
        out[arm] = {}
        for direction in common.DIRECTIONS:
            now, old = run['tables']['all'][direction], before['dev192'][GGUF_ARMS[model][0]][direction]
            out[arm][direction] = {
                'native_r39_d01': {'hit_the_cap': old['capped'], 'rows': old['rows'], 'chrfpp_sentence_mean': old['chrfpp_mean'],
                                   'chrfpp_corpus': old['chrfpp_corpus']},
                'hf_registered_budget': {'hit_the_budget': now['hit_the_budget'], 'ended_by_the_end_token': now['ended_by_the_end_token'],
                                         'rows': now['rows'], 'chrfpp_sentence_mean': now['chrfpp_sentence_mean'],
                                         'chrfpp_corpus': now['chrfpp_corpus'],
                                         'budget': run['budget']['slopes'][direction]['dev192_budget']},
                'sentence_mean_difference_not_paired': now['chrfpp_sentence_mean'] - old['chrfpp_mean'],
            }
    return out


def model_report(model, identity, runs, before):
    done = checks(model, identity, runs)
    arms = GGUF_ARMS[model]
    text = {arm: run['tables']['all'] for arm, run in runs.items()}
    return {
        'qualified': all(done.values()),
        'failed_checks': sorted(k for k, v in done.items() if not v),
        'checks': done,
        'identity': {k: identity['models'][model][k] for k in ('weights_status', 'weights_bytes', 'tokenizer_files_status', 'pins_from')},
        'tokenizer_against_r39_d01': identity['models'][model]['tokenizer_against_r39_d01']['status'],
        'gguf': {arm: identity['gguf'][arm]['status'] for arm in arms},
        'decoding_differences': identity['models'][model]['config']['decoding_differences'],
        'context': identity['models'][model]['config']['agreement']['context_stated'],
        'native_published_dev192': {arm: before['dev192'][arm] for arm in arms},
        'native_published_screen64': {arm: before['screen64'][arm] for arm in arms},
        'hf_runs': {arm: {'tables': run['tables'], 'speed': run['speed'], 'decoding': run['decoding'],
                          'quantization': run['quantization'], 'environment': run['environment'],
                          'records': run['records'], 'end_tokens_seen': run['panel']['end_tokens_seen']} for arm, run in runs.items()},
        'native_speed_dev192': {arm: before['speed'][arm] for arm in arms if arm in before['speed']},
        'truncation_control': truncation_control(model, runs, before) if runs else {},
        'backticks_and_stuck_words': {arm: {d: {'wrapped_in_backticks_native': before['dev192'][GGUF_ARMS[model][0]][d]['backtick_wrapped'].get('rows', 0),
                                                 'wrapped_in_backticks_hf': text[arm][d].get('wrapped_in_backticks'),
                                                 'stuck_words_hf': text[arm][d].get('stuck_words'),
                                                 'longest_run_mean_hf': text[arm][d].get('longest_run_mean'),
                                                 'reference_longest_run_mean': text[arm][d].get('reference_longest_run_mean')}
                                         for d in common.DIRECTIONS} for arm in runs},
    }


def run(out_name='receipt.json', arms=None):
    arms = list(arms) if arms else [arm for group in HF_ARMS.values() for arm in group]
    registered = common.read_json(common.RESULTS / NODE / 'budget.json')
    identity = common.read_json(common.RESULTS / NODE / 'identity.json')
    before = published()
    receipts, files = {}, {}
    for arm in arms:
        name = '%s.worker_receipt.json' % arm
        receipts[arm] = common.read_json(common.RESULTS / NODE / name)
        files[name] = common.sha256_file(common.RESULTS / NODE / name)
        if receipts[arm]['budget']['sha256'] != common.sha256_file(common.RESULTS / NODE / 'budget.json'):
            raise RuntimeError('%s ran under another budget than the registered one' % arm)
    for arm, receipt in receipts.items():                 # the tables from the stored rows when they are at hand
        records = Path(receipt['records'].get('location', '')) / 'records.json'
        if records.is_file():
            data = records.read_bytes()
            if common.sha(data) != receipt['records']['sha256']:
                raise RuntimeError('the stored rows of %s are not what its receipt hashed' % arm)
            receipt['tables'] = p01_scores.tables(common.read_jsonl(records))
    models = {model: model_report(model, identity, {arm: r for arm, r in receipts.items() if arm in HF_ARMS[model]}, before)
              for model in HF_ARMS}
    qualified = sorted(model for model, report in models.items() if report['qualified'])
    value = {
        'node': NODE, 'title': common.node(NODE)['title'], 'status': 'PASS' if qualified else 'FAILED_TECHNICAL',
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(['p01_baseline/p01_budget.py', 'p01_baseline/p01_scores.py', 'p01_baseline/p01_hf.py',
                                           'p01_baseline/p01_identity.py', 'p01_baseline/p01_node.py']),
        'host': common.host_facts(), 'qualified_models': qualified, 'models': models,
        'budget': {'file': 'budget.json', 'sha256': common.sha256_file(common.RESULTS / NODE / 'budget.json'),
                   'registered_at': registered['recorded_at'], 'registered_at_commit': registered['code_commit'], 'rule': registered['rule']},
        'identity': {'file': 'identity.json', 'sha256': common.sha256_file(common.RESULTS / NODE / 'identity.json'),
                     'native_runtime': identity['native_runtime']['status']},
        'arms': {arm: {'worker_receipt': '%s.worker_receipt.json' % arm, 'sha256': files['%s.worker_receipt.json' % arm],
                       'records_sha256': receipts[arm]['records']['sha256'], 'rows': receipts[arm]['panel']['rows']} for arm in arms},
        'native_published': before,
        'corpus_level': 'the project statistic (match statistics summed over the rows, then one score); the mean '
                       'sentence score equals sacrebleu 2.6.0 on every row read',
        'reading': 'the HF arms and the published native numbers are different runtimes and, for the 7B, different '
                   'precisions (NF4 against Q8_0 and Q4_K_M); the differences are descriptive and not paired',
        'not_proven': [
            'that a translation is correct: chrF++ against one reference on an exposed development panel',
            'anything as an independent qualification: dev192 is exposed development, SCREEN-64 is inside it',
            'stuck words in the native answers: not measured in this round (the stored answers were not read)',
        ],
        'scope': 'R39_DENSE_R1_P01_DENSE_BASELINE_NOT_A_GATE_NOT_INDEPENDENT_QUALIFICATION',
    }
    if not qualified:
        value['status'] = 'BLOCKED' if all(not m['checks']['hf_weights_verified'] for m in models.values()) else 'FAILED_TECHNICAL'
    return value, common.write_new(common.RESULTS / NODE / out_name, value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='receipt.json')
    parser.add_argument('--arms', default='')
    args = parser.parse_args()
    value, digest = run(args.out, [a for a in args.arms.split(',') if a])
    print(json.dumps({'node': NODE, 'status': value['status'], 'qualified_models': value['qualified_models'],
                      'models': {m: {'checks': r['checks']} for m, r in value['models'].items()}, 'sha256': digest}, ensure_ascii=False))
    return 0 if value['status'] == 'PASS' else 3


if __name__ == '__main__':
    raise SystemExit(main())
