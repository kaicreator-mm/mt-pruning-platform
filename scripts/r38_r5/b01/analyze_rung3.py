"""R38-R5 B01: a rung of the ladder, its training chain and the generation of its checkpoints.

Usage: analyze_rung3.py OUT_DIR TRAIN_BATCH[+CONTINUATION ...] START_GENERATION GENERATION_BATCH [...]

TRAIN_BATCH is a rung of the ladder (the repeat arm of the R38-R6 stage) in one or more
segments (`first+continuation`; see analyze_run.assemble). START_GENERATION is the
generation of the checkpoint the rung started from. Every GENERATION_BATCH evaluates one of
the rung's checkpoints with BASE and B01 in the same lease and decoder. Each checkpoint is
paired against BASE, under the selection rule fixed before rung 2, and candidate against
candidate against every earlier checkpoint (the start and the rung's own), which is what
the rule for the candidate of the ladder needs (select_incumbent.py). Rule 2 (no new
semantic error) is left to the bound semantic review. Raw text is written only to files
named *-v100-only.json; OUT_DIR must not exist.
"""
import json
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / 'r38_r6' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_run
import analyze_stage
import b01_worker

DIRECTIONS = analyze_run.DIRECTIONS
ROWS = 16
RULE_1 = 'rule_1_delta_not_negative_in_both_directions_and_positive_mean'
RULE_3 = 'rule_3_improved_pair_on_a_decisive_difference'


def paired_rules(directions, rows):
    """Rules 1 and 3 of the selection fixed in the R5 README on 2026-12-15."""
    deltas = [directions[d]['mean_paired_delta'] for d in DIRECTIONS]
    return {
        RULE_1: all(x is not None and x >= 0 for x in deltas) and sum(deltas) / len(deltas) > 0,
        RULE_3: any(r['complete_pair'] and r['delta'] > 0 and r['first_difference']
                    and r['first_difference']['robust'] for r in rows)}


def not_negative(directions):
    """The metric half of "loses nothing against" a checkpoint: paired chrF++ against it not
    negative in either direction."""
    return all(directions[d]['mean_paired_delta'] is not None
               and directions[d]['mean_paired_delta'] >= 0 for d in DIRECTIONS)


def pairwise(out, name, step, reference, candidate, panel_rows):
    """Candidate against candidate, row by row: the checkpoint at `step` against the
    generation of an earlier checkpoint (the reference), both under the same decoder."""
    reference_rows = [analyze_run.load(reference / 'B01' / ('gen-%02d.result.json' % i)) for i in range(ROWS)]
    candidate_rows = [analyze_run.load(candidate / 'B01' / ('gen-%02d.result.json' % i)) for i in range(ROWS)]
    receipt = analyze_run.load(candidate / 'worker_receipt.json')
    reference_receipt = analyze_run.load(reference / 'worker_receipt.json')
    if (receipt['checkpoint_step'] != step
            or receipt.get('decoder') != reference_receipt.get('decoder')):
        raise ValueError('the two generations must share the decoder family')
    records = []
    for index, (ref, cand, panel) in enumerate(zip(reference_rows, candidate_rows, panel_rows)):
        if not (ref['token_record_sha256'] == cand['token_record_sha256'] == panel['token_record_sha256']):
            raise ValueError('row identity mismatch: %d' % index)
        difference = analyze_run.first_difference(ref, cand)
        robust = bool(difference and difference['robust'])
        records.append({
            'index': index, 'direction': cand['direction'], 'group': cand['group'],
            'token_record_sha256': cand['token_record_sha256'],
            'reference_chrfpp': ref['chrfpp'], 'candidate_chrfpp': cand['chrfpp'],
            'delta': cand['chrfpp'] - ref['chrfpp'], 'same_output': difference is None,
            'first_difference': difference,
            'reference_min_top2_margin': ref.get('min_top2_margin'),
            'candidate_min_top2_margin': cand.get('min_top2_margin'),
            'reference_generated_ids_sha256': ref['generated_ids_sha256'],
            'candidate_generated_ids_sha256': cand['generated_ids_sha256'],
            'reference_tokens': ref['generated_tokens'], 'candidate_tokens': cand['generated_tokens'],
            'complete_pair': all(r['eos'] and not r['capped'] for r in (ref, cand)),
            'robust_improvement': bool(difference and robust and cand['chrfpp'] > ref['chrfpp']),
            'robust_loss': bool(difference and robust and cand['chrfpp'] < ref['chrfpp'])})
    summary = {}
    for direction in DIRECTIONS:
        subset = [r for r in records if r['direction'] == direction]
        eligible = [r['delta'] for r in subset if r['complete_pair']]
        summary[direction] = {
            'pairs': len(subset),
            'reference_mean_chrfpp': sum(r['reference_chrfpp'] for r in subset) / len(subset),
            'candidate_mean_chrfpp': sum(r['candidate_chrfpp'] for r in subset) / len(subset),
            'mean_paired_delta': sum(eligible) / len(eligible) if eligible else None,
            'improved': sum(r['complete_pair'] and r['delta'] > 0 for r in subset),
            'worsened': sum(r['complete_pair'] and r['delta'] < 0 for r in subset),
            'unchanged': sum(r['complete_pair'] and r['delta'] == 0 for r in subset),
            'same_output': sum(r['same_output'] for r in subset),
            'robust_improvements': sum(r['robust_improvement'] for r in subset),
            'robust_losses': sum(r['robust_loss'] for r in subset)}
    analyze_run.dump(out, 'pairwise-%s-v100-only.json' % name, [
        {'index': r['index'], 'direction': r['direction'], 'token_record_sha256': r['token_record_sha256'],
         'reference': reference_rows[i]['hypothesis'], 'candidate': candidate_rows[i]['hypothesis'],
         'source_text': panel_rows[i]['reference']}
        for i, r in enumerate(records)])
    analyze_run.dump(out, 'pairwise-%s.json' % name, {
        'generation_batch': candidate.name, 'checkpoint_step': step,
        'checkpoint_sha256': receipt['checkpoint_sha256'],
        'reference_generation_batch': reference.name,
        'reference_step': reference_receipt['checkpoint_step'],
        'reference_checkpoint_sha256': reference_receipt['checkpoint_sha256'],
        'directions': summary, 'rows': records})
    return summary


def main():
    out_name, train_batches, start_name, generations = (
        sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
    out = Path(ROOT / out_name)
    if out.exists():
        raise SystemExit('output exists; no replay')
    batches = train_batches.split('+')
    panel, preflight = b01_worker.load_panel()
    panel_rows = panel['rows']['generation']
    base_probe = analyze_run.load(ROOT / batches[0] / 'run' / 'BASE' / 'probe.json')
    start_step = analyze_run.load(ROOT / batches[-1] / 'worker_receipt.json')['start_step']
    start_receipt = analyze_run.load(ROOT / start_name / 'worker_receipt.json')
    if start_receipt['checkpoint_step'] != start_step:
        raise SystemExit('the start generation is not the checkpoint the rung started from')
    start_probe = analyze_run.load(ROOT / start_receipt['checkpoint_source'] / 'run' / 'B01'
                                   / ('probe-%03d.json' % start_step))
    out.mkdir(mode=0o700)
    arm = analyze_stage.arm(out, 'repeat', train_batches, base_probe, start_probe)
    target, generation, earlier = out / 'repeat', {}, {start_step: start_name}
    found = {}
    for name in generations:
        run = ROOT / name
        receipt = analyze_run.load(run / 'worker_receipt.json')
        if (receipt.get('arm') != 'repeat' or receipt['checkpoint_step'] in found
                or receipt['checkpoint_sha256'] not in [c['sha256'] for c in arm['checkpoints']]):
            raise ValueError('generation batch does not evaluate a checkpoint of the rung: ' + name)
        found[receipt['checkpoint_step']] = (name, receipt)
    for step in sorted(found):  # in step order, so that each meets every earlier checkpoint
        name, receipt = found[step]
        tag = 'repeat-s%03d' % step
        generation[tag] = {
            'generation_batch': name, 'decoder': receipt.get('decoder'),
            'versus_base': analyze_run.paired(target, ROOT / name, step, panel_rows),
            'versus_earlier': {}}
        paired = analyze_run.load(target / ('paired-generation-s%03d.json' % step))
        generation[tag]['selection_rule'] = dict(
            paired_rules(paired['directions'], paired['rows']),
            rule_2_no_new_semantic_error='see the bound semantic review')
        for other in sorted(earlier):
            summary = pairwise(target, 's%03d-vs-s%03d' % (step, other), step, ROOT / earlier[other],
                               ROOT / name, panel_rows)
            generation[tag]['versus_earlier']['%d' % other] = dict(
                summary, loses_nothing_on_the_metric=not_negative(summary))
        earlier[step] = name
    result = {
        'status': 'DEVELOPMENT_RESULT_SEE_PAIRED_GENERATION',
        'scope': 'B01_RUNG_DEVELOPMENT_ONLY_NOT_INDEPENDENT_QUALITY',
        'start_step': start_step, 'arm': arm, 'generation': generation,
        'start_generation': start_name, 'compared_against': sorted(earlier),
        'panel_sha256': preflight['panel_sha256'], 'tie_epsilon': analyze_run.TIE_EPSILON,
        'promotion_eligible': False}
    analyze_run.dump(out, 'actual-results.json', result)
    print(json.dumps({'probe': arm['probe'], 'loss_blocks': arm['loss_blocks'], 'generation': generation},
                     sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
