"""R38-R6 R00: what R5 actually left, as one model registry built from receipts.

Usage: registry.py OUT_JSON R5_DERIVED TEACHER_COMPARE REVIEW_S128

Every number is read from a worker receipt, a derived result or a bound semantic review on
V100; candidates that do not exist are recorded as absent with the evidence that says so
(the R38-R4 status file is cited by path, not copied). No raw text is written.
"""
import json
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
DIRECTIONS = ('my-zh', 'zh-my')
TRAIN_CHAIN = ('r38-r5-b01-train-v6', 'r38-r5-b01-train-v8')
TEACHER_BATCH = 'r38-r6-a02-teacher-v1'
K64_GGUF = ROOT / 'r32-capability-recovery-v2' / 'anchor-fusion-v1' / 'k64-q4mp.gguf'
K128_GGUF = ROOT / 'r30-fast-teacher-v1' / 'k128-q4_k_m.gguf'
R4_STATUS = 'docs/research/r38-r4/actual-status-20261215.json'
R4 = {
    'best_logits_distillation': 'T01 (error-driven, teacher same-prefix distillation) ended COMPLETE_NEGATIVE '
                                'in R38-R4; the R5 distillation nodes C01 and C02 were not started.',
    'best_state_distillation': 'No hidden-state or logit distillation model exists: T01 ended COMPLETE_NEGATIVE '
                               'in R38-R4 and R5 C02 was not started.',
    'best_semantic_recovery': 'No semantic fact recovery was trained: R5 C03 was not started; the B01@32 errors '
                              'were lexical and knowledge gaps.',
    'best_loop': 'L01 (multi-layer Loop state passing) and L02 (attention-stage adaptation and state fusion) '
                 'ended COMPLETE_NEGATIVE in R38-R4: no independent Loop gain.',
    'best_engram': 'M01 (hierarchical Engram and coverage) is a positive CPU prerequisite only; M02 (graded '
                   'memory fine-tuning) ended COMPLETE_NEGATIVE in R38-R4. No Engram model with a verified gain.',
    'best_combined': 'X01 (composition of positive modules) was not run in R38-R4; no module has an independent gain.',
    'best_deployable': 'No candidate met the product gates; R5 results are development-only.'}


def load(path):
    return json.loads(Path(path).read_bytes())


def development_probe(probe_rows):
    out = {}
    for direction in DIRECTIONS:
        rows = [r for r in probe_rows if r['direction'] == direction]
        tokens = sum(r['tokens'] for r in rows)
        out[direction] = {'rows': len(rows), 'tokens': tokens,
                          'weighted_nll': sum(r['nll'] * r['tokens'] for r in rows) / tokens}
    return out


def teacher(compare_dir):
    receipt = load(ROOT / TEACHER_BATCH / 'worker_receipt.json')
    compare = load(ROOT / compare_dir / 'teacher-compare.json')
    summary = receipt['summary']
    return {
        'status': 'AVAILABLE_AS_TEACHER', 'name': 'Original K128, Q4_K_M, native llama.cpp server',
        'model': {'path': str(K128_GGUF), 'sha256': receipt['teacher']['model_sha256'],
                  'bytes': K128_GGUF.stat().st_size,
                  'server_binary_sha256': receipt['teacher']['binary_sha256'],
                  'protocol_sha256': receipt['teacher']['protocol_sha256']},
        'delta': None, 'training': None,
        'evaluation_development': {'rows_32': summary, 'rows_16': compare['development_rows']['generation_16']},
        'failure_classes': 'not reviewed row by row beyond the bound reviews of the student arms',
        'inference': {d: compare['development_rows']['all_32'][d].get('tokens_per_second') for d in DIRECTIONS},
        'deployment': 'teacher only (pinned native server); not a deployable candidate of this project',
        'batch': TEACHER_BATCH}


def base(derived, generation_name):
    result = load(ROOT / derived / 'actual-results.json')
    receipt = load(ROOT / generation_name / 'worker_receipt.json')
    paired = result['generation'][generation_name]
    return {
        'status': 'AVAILABLE_RESEARCH_ARM', 'name': 'Pruned K64 Fusion (BASE)',
        'model': {'path': str(K64_GGUF), 'sha256': result['model_sha256'], 'bytes': K64_GGUF.stat().st_size},
        'delta': None, 'training': None,
        'evaluation_development': {
            'fixed_probe_nll': development_probe(load(ROOT / TRAIN_CHAIN[0] / 'run' / 'BASE' / 'probe.json')),
            'generation_chrfpp': {d: paired[d]['base_mean_chrfpp'] for d in DIRECTIONS},
            'generation_batch': generation_name, 'decoder': receipt.get('decoder')},
        'failure_classes': 'see the bound semantic review of the 128-step checkpoint (BASE classes)',
        'inference': {'cached_decoder_tokens_per_second': receipt['arms']['BASE']['generation_tokens_per_second'],
                      'full_prefix_tokens_per_second': load(
                          ROOT / 'r38-r5-b01-generate-v1' / 'worker_receipt.json')['arms']['BASE']['generation_tokens_per_second']},
        'deployment': 'research bridge over the pinned GGUF; not promoted'}


def best_sft(derived, generation_name, review):
    result = load(ROOT / derived / 'actual-results.json')
    final = ROOT / TRAIN_CHAIN[-1]
    receipt = load(final / 'worker_receipt.json')
    checkpoint = [c for c in receipt['checkpoints'] if c['step'] == 128][0]
    path = final / 'run' / 'B01' / checkpoint['path']
    paired = result['generation'][generation_name]
    rows = load(ROOT / derived / 'paired-generation-s128.json')
    deltas = [paired[d]['mean_paired_delta'] for d in DIRECTIONS]
    rule_1 = all(d is not None and d >= 0 for d in deltas) and sum(deltas) / 2 > 0
    rule_3 = any(r['complete_pair'] and r['delta'] > 0 and r.get('first_difference')
                 and r['first_difference']['robust'] for r in rows['rows'])
    rule_2 = review['selection_rule_2_no_new_semantic_error']['both']
    return {
        'status': 'AVAILABLE_RESEARCH_ARM', 'name': 'B01 four-layer rank-8 Adapter at step 128 of the 128-step schedule',
        'model': {'path': str(K64_GGUF), 'sha256': result['model_sha256'], 'bytes': K64_GGUF.stat().st_size},
        'delta': {'checkpoint_path': str(path), 'checkpoint_sha256': checkpoint['sha256'],
                  'adapter_identity': checkpoint['adapter_identity'], 'checkpoint_bytes': path.stat().st_size,
                  'trainable_parameters': 4 * 2 * 2048 * 8},
        'training': {'data': '110 ALT110 fit rows plus 18 seeded repeats (128 samples, four epochs)',
                     'panel_sha256': result['panel_sha256'], 'training_config_sha256': result['training_config_sha256'],
                     'totals': result['totals'], 'train_seconds': result['train_seconds'],
                     'segments': result['segments'], 'peak_vram_mib': result['memory']['reserved_peak_mib']},
        'evaluation_development': {
            'fixed_probe_nll': {d: result['probe_checkpoints']['128'][d] for d in DIRECTIONS},
            'generation_chrfpp': {d: {'base': paired[d]['base_mean_chrfpp'], 'candidate': paired[d]['b01_mean_chrfpp']}
                                  for d in DIRECTIONS},
            'paired': {d: {k: paired[d][k] for k in ('mean_paired_delta', 'improved', 'worsened', 'unchanged',
                                                     'robust_differences', 'tie_level_differences',
                                                     'new_digit_errors', 'fixed_digit_errors')} for d in DIRECTIONS},
            'semantic_classes': {d: review['directions'][d]['summary'] for d in DIRECTIONS},
            'generation_batch': generation_name},
        'failure_classes': sorted({r['error_type'] for d in DIRECTIONS
                                   for r in review['directions'][d]['rows'] if r.get('error_type')}),
        'selection': {'rule_1_generation_delta': rule_1, 'rule_2_no_new_semantic_error': rule_2,
                      'rule_3_decisive_improvement': rule_3,
                      'positive_candidate': bool(rule_1 and rule_2 and rule_3),
                      'statement': 'a positive candidate needs all three rules (R5 README, fixed before the results)'},
        'inference': {'cached_decoder_tokens_per_second': load(
            ROOT / generation_name / 'worker_receipt.json')['arms']['B01']['generation_tokens_per_second']},
        'deployment': 'research arm; reloadable checkpoint; not promoted'}


def main():
    out, derived, compare_dir, review_path = sys.argv[1:5]
    out = Path(out)
    if out.exists():
        raise SystemExit('output exists; no replay')
    generation_name = [k for k in load(ROOT / derived / 'actual-results.json')['generation'] if k.endswith('s128')][0]
    review = load(review_path)
    registry = {
        'schema': 'mt-pruning/r38-r6-r00-model-registry/v1',
        'scope': 'DEVELOPMENT_RESULTS_NOT_INDEPENDENT_QUALITY',
        'sources': {'r5_derived': derived, 'teacher_compare': compare_dir, 'review_128': Path(review_path).name,
                    'r4_status': R4_STATUS},
        'models': {
            'original_teacher': teacher(compare_dir),
            'k64_base': base(derived, generation_name),
            'best_sft': best_sft(derived, generation_name, review),
            **{name: {'status': 'NONE', 'reason': reason} for name, reason in R4.items()}},
        'gap_to_k128': load(ROOT / compare_dir / 'teacher-compare.json')['generation'][generation_name],
        'promotion_eligible': False}
    with out.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(registry, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps({'best_sft_selection': registry['models']['best_sft']['selection'],
                      'gap_to_k128': {d: {k: registry['gap_to_k128'][d][k] for k in (
                          'teacher_mean_chrfpp', 'base_mean_chrfpp', 'b01_mean_chrfpp',
                          'teacher_above_base', 'teacher_above_b01')} for d in DIRECTIONS}}, sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
