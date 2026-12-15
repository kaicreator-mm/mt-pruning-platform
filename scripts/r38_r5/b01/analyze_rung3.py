"""R38-R5 B01: a rung of the ladder, its training chain and the generation of its checkpoints.

Usage: analyze_rung3.py OUT_DIR TRAIN_BATCH[+CONTINUATION ...] R5_BEST_GENERATION GENERATION_BATCH [...]

TRAIN_BATCH is a rung of the ladder (the repeat arm of the R38-R6 stage) in one or more
segments (`first+continuation`; see analyze_run.assemble). Every GENERATION_BATCH evaluates
one of its checkpoints with BASE and B01 in the same lease and decoder. Each is paired
against BASE, under the selection rule fixed before rung 2, and candidate against candidate
against the incumbent (R5_BEST_GENERATION: the generation of the checkpoint the rung started
from), under the rule fixed for going on to the next rung. Rule 2 of either (no new semantic
error) is left to the bound semantic review. Raw text is written only to files named
*-v100-only.json; OUT_DIR must not exist.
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


def paired_rules(directions, rows):
    """Rules 1 and 3 of the selection fixed in the R5 README on 2026-12-15."""
    deltas = [directions[d]['mean_paired_delta'] for d in DIRECTIONS]
    return {
        'rule_1_delta_not_negative_in_both_directions_and_positive_mean':
            all(x is not None and x >= 0 for x in deltas) and sum(deltas) / len(deltas) > 0,
        'rule_3_improved_pair_on_a_decisive_difference': any(
            r['complete_pair'] and r['delta'] > 0 and r['first_difference']
            and r['first_difference']['robust'] for r in rows)}


def versus_rules(directions):
    """The metric half of the rule for going on: nothing lost against the incumbent."""
    deltas = [directions[d]['mean_paired_delta'] for d in DIRECTIONS]
    return {'paired_chrfpp_not_negative_in_both_directions':
            all(x is not None and x >= 0 for x in deltas)}


def main():
    out_name, train_batches, r5_best_name, generations = (
        sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
    out = Path(ROOT / out_name)
    if out.exists():
        raise SystemExit('output exists; no replay')
    batches = train_batches.split('+')
    panel, preflight = b01_worker.load_panel()
    base_probe = analyze_run.load(ROOT / batches[0] / 'run' / 'BASE' / 'probe.json')
    r5_best = ROOT / r5_best_name
    best_receipt = analyze_run.load(r5_best / 'worker_receipt.json')
    # The incumbent is the checkpoint the rung started from.
    best_step = analyze_run.load(ROOT / batches[-1] / 'worker_receipt.json')['start_step']
    if best_receipt['checkpoint_step'] != best_step:
        raise SystemExit('the incumbent generation is not the checkpoint the rung started from')
    r5_best_probe = analyze_run.load(ROOT / best_receipt['checkpoint_source'] / 'run' / 'B01'
                                     / ('probe-%03d.json' % best_step))
    out.mkdir(mode=0o700)
    arm = analyze_stage.arm(out, 'repeat', train_batches, base_probe, r5_best_probe)
    target, generation = out / 'repeat', {}
    for name in generations:
        run = ROOT / name
        receipt = analyze_run.load(run / 'worker_receipt.json')
        step = receipt['checkpoint_step']
        if (receipt.get('arm') != 'repeat'
                or receipt['checkpoint_sha256'] not in [c['sha256'] for c in arm['checkpoints']]):
            raise ValueError('generation batch does not evaluate a checkpoint of the rung: ' + name)
        tag = 'repeat-s%03d' % step
        generation[tag] = {
            'generation_batch': name, 'decoder': receipt.get('decoder'),
            'versus_base': analyze_run.paired(target, run, step, panel['rows']['generation']),
            'versus_r5_best': analyze_stage.versus(target, tag, step, r5_best, run,
                                                   panel['rows']['generation'])}
        paired = analyze_run.load(target / ('paired-generation-s%03d.json' % step))
        versus = analyze_run.load(target / ('versus-r5-best-%s.json' % tag))
        generation[tag]['selection_rule'] = dict(
            paired_rules(paired['directions'], paired['rows']),
            rule_2_no_new_semantic_error='see the bound semantic review')
        generation[tag]['next_rung_metric_half'] = versus_rules(versus['directions'])
        generation[tag]['next_rung_semantic_half'] = (
            'no new semantic error against step %d: see the review' % best_step)
    result = {
        'status': 'DEVELOPMENT_RESULT_SEE_PAIRED_GENERATION',
        'scope': 'B01_RUNG_DEVELOPMENT_ONLY_NOT_INDEPENDENT_QUALITY',
        'start_step': best_step, 'arm': arm, 'generation': generation,
        'r5_best_generation': r5_best_name,
        'panel_sha256': preflight['panel_sha256'], 'tie_epsilon': analyze_run.TIE_EPSILON,
        'promotion_eligible': False}
    analyze_run.dump(out, 'actual-results.json', result)
    print(json.dumps({'probe': arm['probe'], 'loss_blocks': arm['loss_blocks'], 'generation': generation},
                     sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
