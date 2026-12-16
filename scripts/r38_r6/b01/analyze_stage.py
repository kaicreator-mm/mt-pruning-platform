"""R38-R6 B01: derive the continued-training results of both arms and their checkpoints.

Usage: analyze_stage.py OUT_DIR STAGE_PANEL_VERSION BASE_PROBE_BATCH R5_BEST_GENERATION
                         TRAIN_BATCH,TRAIN_BATCH GENERATION_BATCH [...]

Every TRAIN_BATCH is one arm, as one training batch or as `first+continuation` segments of
one chain, starting from the R5 candidate; every GENERATION_BATCH evaluates one arm
checkpoint with the BASE and B01 arms in the same lease. BASE_PROBE_BATCH is an R5 batch
whose run measured the BASE probe; R5_BEST_GENERATION is the generation of the R5
candidate. Against that generation the script also pairs each arm checkpoint directly
(candidate against candidate). Raw text is written only to files named *-v100-only.json;
the output directory must not exist.
"""
import json
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1] / 'r38_r5' / 'b01',):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_run
import b01_worker

DIRECTIONS = ('my-zh', 'zh-my')


def blocks_of(start, steps):
    """Blocks of 32 updates of a stage that starts from R5 step `start` and runs `steps`."""
    return tuple((start + 1 + 32 * i, start + 32 * (i + 1)) for i in range(steps // 32))


def load(path):
    return analyze_run.load(path)


def arm(out, name, batches, base_probe, r5_best_probe, *, panel_key='stage_panel_sha256'):
    """Probe and step records of one arm's training chain, in one or more segments
    (`first+continuation`; see analyze_run.assemble). `panel_key` names the receipt field
    that holds the training panel's hash (the stage and preference receipts say
    `stage_panel_sha256`, the distillation receipts `b02_panel_sha256`)."""
    segments, checkpoints, step_rows = analyze_run.assemble(batches.split('+'))
    receipt = segments[-1]['receipt']
    if receipt.get('phase') != 'train' or receipt.get('arm') != name:
        raise ValueError('%s is not a training batch of arm %s' % (batches, name))
    target = out / name
    target.mkdir(mode=0o700)
    probes = {}
    before = load(segments[0]['dir'] / 'run' / 'B01' / 'probe-before.json')
    probes['before'] = dict(
        analyze_run.probe_summary(base_probe, before),
        max_abs_diff_to_r5_best_probe=max(abs(a['nll'] - b['nll']) for a, b in zip(before, r5_best_probe)))
    for checkpoint in checkpoints:
        step = checkpoint['step']
        if analyze_run.sha(checkpoint['path']) != checkpoint['sha256']:
            raise ValueError('checkpoint drift: %s %d' % (name, step))
        probes['%d' % step] = analyze_run.probe_summary(
            base_probe, load(ROOT / checkpoint['segment'] / 'run' / 'B01' / ('probe-%03d.json' % step)))
    steps = []
    for step in sorted(step_rows):
        row = step_rows[step]
        steps.append({k: row[k] for k in analyze_run.STEP_KEYS} | {
            k: row[k] for k in ('ce_loss', 'margin_loss', 'preference_loss', 'pairs_active',
                                'pairs', 'mean_gap', 'mean_start_gap') if k in row} | {
            'pools': [m['pool'] for m in row['micro_samples']],
            'origins': [m['origin'] for m in row['micro_samples']],
            'micro_losses': row['micro_losses']})
    # A complete chain ends its last segment at the last update of the stage.
    steps_of = receipt['segment']['last_update']
    if [s['step'] for s in steps] != list(range(receipt['start_step'] + 1,
                                                receipt['start_step'] + steps_of + 1)):
        raise ValueError('stage step records incomplete: %s' % name)
    with (target / 'training-steps.jsonl').open('x', encoding='utf-8', newline='\n') as handle:
        for row in steps:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
    blocks = {}
    for low, high in blocks_of(receipt['start_step'], steps_of):
        block = [r for r in steps if low <= r['step'] <= high]
        blocks['%d-%d' % (low, high)] = {
            'mean_loss': sum(r['train_loss'] for r in block) / len(block),
            'mean_gradient_norm': sum(r['gradient_norm'] for r in block) / len(block),
            'mean_step_seconds': sum(r['optimizer_step_seconds'] for r in block) / len(block)}
    summary = {
        'batch': batches, 'segments': [s['name'] for s in segments], 'arm': name,
        'resumed_from': receipt.get('resumed_from'),
        'source_commit': receipt['source_commit'],
        panel_key: receipt[panel_key],
        'stage_config_sha256': receipt['stage_config_sha256'],
        'start_checkpoint_sha256': receipt['start_checkpoint_sha256'],
        # All verified checkpoints of the assembled chain, not only the last segment's.
        'checkpoints': [dict(c, path=Path(c['path']).name) for c in checkpoints],
        'totals': receipt['totals'],
        'train_seconds': receipt['train_seconds'], 'schedule': receipt['schedule'],
        'loss_blocks': blocks, 'probe': probes, 'memory': receipt['memory']}
    return summary


def versus(out, name, step, reference, generation, panel_rows, *, label='r5-best', key='r5_best',
          baseline='R5 best checkpoint, same decoder family'):
    """Candidate against candidate: an arm checkpoint against the generation of an earlier
    checkpoint (the R5 candidate for the stage, the B01 result model for the distillation arms)."""
    r5_best = reference
    reference_rows = [load(r5_best / 'B01' / ('gen-%02d.result.json' % i)) for i in range(16)]
    candidate_rows = [load(generation / 'B01' / ('gen-%02d.result.json' % i)) for i in range(16)]
    receipt = load(generation / 'worker_receipt.json')
    records = []
    for index, (reference, candidate, panel) in enumerate(zip(reference_rows, candidate_rows, panel_rows)):
        if not (reference['token_record_sha256'] == candidate['token_record_sha256'] == panel['token_record_sha256']):
            raise ValueError('row identity mismatch: %d' % index)
        difference = analyze_run.first_difference(reference, candidate)
        records.append({
            'index': index, 'direction': candidate['direction'], 'group': candidate['group'],
            'token_record_sha256': candidate['token_record_sha256'],
            'reference_sha256': reference['reference_sha256'],
            'base_chrfpp': reference['chrfpp'], 'b01_chrfpp': candidate['chrfpp'],  # BASE here means R5 best
            'delta': candidate['chrfpp'] - reference['chrfpp'],
            'same_output': difference is None, 'first_difference': difference,
            'base_min_top2_margin': reference.get('min_top2_margin'),
            'b01_min_top2_margin': candidate.get('min_top2_margin'),
            'base_generated_ids_sha256': reference['generated_ids_sha256'],
            'b01_generated_ids_sha256': candidate['generated_ids_sha256'],
            'base_tokens': reference['generated_tokens'], 'b01_tokens': candidate['generated_tokens'],
            'base_digit_diff': reference['digit_multiset_diff'], 'b01_digit_diff': candidate['digit_multiset_diff'],
            'complete_pair': all(r['eos'] and not r['capped'] for r in (reference, candidate))})
    summary = {}
    for direction in DIRECTIONS:
        subset = [r for r in records if r['direction'] == direction]
        eligible = [r['delta'] for r in subset if r['complete_pair']]
        summary[direction] = {
            'pairs': len(subset),
            '%s_mean_chrfpp' % key: sum(r['base_chrfpp'] for r in subset) / len(subset),
            'arm_mean_chrfpp': sum(r['b01_chrfpp'] for r in subset) / len(subset),
            'mean_paired_delta': sum(eligible) / len(eligible) if eligible else None,
            'improved': sum(r['complete_pair'] and r['delta'] > 0 for r in subset),
            'worsened': sum(r['complete_pair'] and r['delta'] < 0 for r in subset),
            'unchanged': sum(r['complete_pair'] and r['delta'] == 0 for r in subset),
            'same_output': sum(r['same_output'] for r in subset),
            'robust_differences': sum(bool(r['first_difference'] and r['first_difference']['robust']) for r in subset)}
    analyze_run.dump(out, 'versus-%s-%s-v100-only.json' % (label, name), [
        {'index': r['index'], 'direction': r['direction'], 'token_record_sha256': r['token_record_sha256'],
         key: reference_rows[i]['hypothesis'], 'arm': candidate_rows[i]['hypothesis'],
         'reference': panel_rows[i]['reference']}
        for i, r in enumerate(records)])
    analyze_run.dump(out, 'versus-%s-%s.json' % (label, name), {
        'generation_batch': generation.name, 'checkpoint_step': receipt['checkpoint_step'],
        'checkpoint_sha256': receipt['checkpoint_sha256'], 'arm': receipt.get('arm'),
        'baseline': baseline, 'directions': summary, 'rows': records})
    return summary


def main():
    out_name, panel_version, base_probe_batch, r5_best_name, train_batches, generations = (
        sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5].split(','), sys.argv[6:])
    out = Path(ROOT / out_name)
    if out.exists():
        raise SystemExit('output exists; no replay')
    preflight = load(ROOT / ('r38-r6-b01-stage-panel-v%s' % panel_version) / 'preflight.json')
    panel, panel_preflight = b01_worker.load_panel()
    panel_rows = panel['rows']['generation']
    base_probe = load(ROOT / base_probe_batch / 'run' / 'BASE' / 'probe.json')
    r5_best = ROOT / r5_best_name
    # The R5 candidate the arms started from: the generation says which batch wrote it.
    best_receipt = load(r5_best / 'worker_receipt.json')
    if (preflight['start_checkpoint']['step'] != best_receipt['checkpoint_step']
            or preflight['start_checkpoint']['sha256'] != best_receipt['checkpoint_sha256']):
        raise SystemExit('the stage panel was built for another R5 candidate')
    r5_best_probe = load(ROOT / best_receipt['checkpoint_source'] / 'run' / 'B01'
                         / ('probe-%03d.json' % best_receipt['checkpoint_step']))
    out.mkdir(mode=0o700)
    arms = {}
    for batch in train_batches:
        # `first+continuation`: the last segment's receipt speaks for the chain.
        name = load(ROOT / batch.split('+')[-1] / 'worker_receipt.json').get('arm')
        if load(ROOT / batch.split('+')[-1] / 'worker_receipt.json')['start_step'] != best_receipt['checkpoint_step']:
            raise SystemExit('%s does not start from the R5 candidate' % batch)
        arms[name] = arm(out, name, batch, base_probe, r5_best_probe)
    generations_summary = {}
    for name in generations:
        generation = ROOT / name
        receipt = load(generation / 'worker_receipt.json')
        tag = '%s-s%03d' % (receipt['arm'], receipt['checkpoint_step'])
        if receipt['checkpoint_sha256'] not in [c['sha256'] for c in arms[receipt['arm']]['checkpoints']]:
            raise ValueError('generation checkpoint is not from the arm training batch')
        target = out / receipt['arm']
        generations_summary[tag] = {
            'generation_batch': name, 'decoder': receipt.get('decoder'),
            'versus_base': analyze_run.paired(target, generation, receipt['checkpoint_step'], panel_rows),
            'versus_r5_best': versus(target, tag, receipt['checkpoint_step'], r5_best, generation, panel_rows)}
    result = {
        'status': 'DEVELOPMENT_RESULT_SEE_PAIRED_GENERATION',
        'scope': 'R38_R6_B01_DEVELOPMENT_ONLY_NOT_INDEPENDENT_QUALITY',
        'stage_panel_version': panel_version, 'stage_panel_sha256': preflight['panel_sha256'],
        'stage_rows': preflight['rows'], 'skipped_teacher_outputs': preflight['skipped_teacher_outputs'],
        'r5_best_generation': r5_best_name, 'arms': arms, 'generation': generations_summary,
        'tie_epsilon': analyze_run.TIE_EPSILON, 'promotion_eligible': False}
    analyze_run.dump(out, 'actual-results.json', result)
    print(json.dumps({'arms': {k: {'probe': v['probe'], 'loss_blocks': v['loss_blocks']}
                               for k, v in arms.items()},
                      'generation': generations_summary}, sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
