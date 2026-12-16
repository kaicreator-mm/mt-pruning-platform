"""R38-R6 B02: derive the results of the distillation arms and their checkpoints.

Usage: analyze_distill.py OUT_DIR PANEL_VERSION START_GENERATION BASE_PROBE_BATCH BATCH [...]

Every BATCH is one training batch of an arm (or `first+continuation` segments of one chain)
or one generation batch of an arm checkpoint; the two are told apart by their receipts.
Every arm starts from the B01 result model S; every generation evaluates one arm checkpoint
with BASE in the same lease. START_GENERATION is the generation of S, BASE_PROBE_BATCH an R5
batch whose run measured the BASE probe. Each checkpoint is paired against BASE and, candidate
against candidate, against S; the arms are also paired with one another at equal update
counts. Raw text is written only to files named *-v100-only.json; the output directory must
not exist.
"""
import json
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / 'b01', HERE.parents[1] / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_rung3
import analyze_run
import analyze_stage
import b01_worker
import distill_rows
import distill_worker

ARMS = distill_rows.ARMS
PAIRS = 'pairs'


def arm_pair(first, second, step):
    """The name of the pairing of two arms at one update count, named in the fixed arm order.
    The second arm is the candidate: its delta is against the first."""
    if ARMS.index(first) >= ARMS.index(second):
        raise ValueError('the arms are not two different arms in their fixed order')
    return '%s-s%03d-vs-%s-s%03d' % (first, step, second, step)


PANEL_KEY = 'b02_panel_sha256'  # the field of a distillation training receipt that names its panel


def arm(out, name, batch, base_probe, start_probe):
    """The training summary of one distillation arm. Its receipt names its panel with the
    distillation field, not with the stage field the stage analysis reads by default."""
    return analyze_stage.arm(out, name, batch, base_probe, start_probe, panel_key=PANEL_KEY)


def generations_of(results):
    """{arm: {step: its generation entry}} of the analysis results."""
    found = {}
    for tag, entry in results['generation'].items():
        arm, step = tag.rsplit('-s', 1)
        if arm not in ARMS:
            raise ValueError('not a distillation arm: %s' % tag)
        if int(step) in found.get(arm, {}):
            raise ValueError('two generations of one checkpoint: %s' % tag)
        found.setdefault(arm, {})[int(step)] = entry
    return found


def main():
    if len(sys.argv) < 6:
        raise SystemExit(__doc__)
    out_name, panel_version, start_name, base_probe_batch, batches = (
        sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    out = Path(ROOT / out_name)
    if out.exists():
        raise SystemExit('output exists; no replay')
    load = analyze_run.load
    panel_dir = ROOT / (distill_worker.PANEL_BATCH % int(panel_version))
    preflight = load(panel_dir / 'preflight.json')
    if (preflight['status'] != distill_worker.PANEL_STATUS
            or analyze_run.sha(panel_dir / 'panel.json') != preflight['panel_sha256']):
        raise SystemExit('the distillation panel did not pass its preflight')
    panel = load(panel_dir / 'panel.json')
    panel_rows = panel['rows']['generation']
    fixed, _ = b01_worker.load_panel()
    if ([r['token_record_sha256'] for r in panel_rows]
            != [r['token_record_sha256'] for r in fixed['rows']['generation']]):
        raise SystemExit('the distillation panel does not carry the fixed generation rows')
    base_probe = load(ROOT / base_probe_batch / 'run' / 'BASE' / 'probe.json')
    start = ROOT / start_name
    start_receipt = load(start / 'worker_receipt.json')
    start_step = start_receipt['checkpoint_step']
    start_probe = load(ROOT / start_receipt['checkpoint_source'] / 'run' / 'B01'
                       / ('probe-%03d.json' % start_step))
    train, generations = [], []
    for name in batches:
        phase = load(ROOT / name.split('+')[-1] / 'worker_receipt.json').get('phase')
        if phase not in ('train', 'generate'):
            raise SystemExit('%s is neither a training nor a generation batch' % name)
        (train if phase == 'train' else generations).append(name)
    out.mkdir(mode=0o700)
    arms = {}
    for batch in train:
        # `first+continuation`: the last segment's receipt speaks for the chain.
        receipt = load(ROOT / batch.split('+')[-1] / 'worker_receipt.json')
        name = receipt.get('arm')
        if (name not in ARMS or name in arms or receipt['start_step'] != start_step
                or receipt['start_checkpoint_sha256'] != start_receipt['checkpoint_sha256']):
            raise SystemExit('%s is not one distillation arm from the B01 result model' % batch)
        if receipt['b02_panel_sha256'] != preflight['panel_sha256']:
            raise SystemExit('%s was trained on another distillation panel' % batch)
        arms[name] = arm(out, name, batch, base_probe, start_probe)
    generation_summary = {}
    for name in generations:
        generation = ROOT / name
        receipt = load(generation / 'worker_receipt.json')
        tag = '%s-s%03d' % (receipt['arm'], receipt['checkpoint_step'])
        if (tag in generation_summary or receipt['arm'] not in arms
                or receipt['checkpoint_sha256'] not in [c['sha256'] for c in arms[receipt['arm']]['checkpoints']]):
            raise ValueError('generation checkpoint is not from the arm training batch: %s' % name)
        target = out / receipt['arm']
        generation_summary[tag] = {
            'generation_batch': name, 'decoder': receipt.get('decoder'),
            'versus_base': analyze_run.paired(target, generation, receipt['checkpoint_step'], panel_rows),
            'versus_start': analyze_stage.versus(
                target, tag, receipt['checkpoint_step'], start, generation, panel_rows,
                label='start', key='start',
                baseline='the B01 result model S, the checkpoint every arm starts from; same decoder family')}
    # The arms against one another where they were generated at the same update count.
    found = generations_of({'generation': generation_summary})
    (out / PAIRS).mkdir(mode=0o700)
    pairs = {}
    for index, first in enumerate(ARMS):
        for second in ARMS[index + 1:]:
            for step in sorted(set(found.get(first, {})) & set(found.get(second, {}))):
                name = arm_pair(first, second, step)
                pairs['%s-vs-%s-%d' % (first, second, step)] = dict(
                    analyze_rung3.pairwise(out / PAIRS, name, step, ROOT / found[first][step]['generation_batch'],
                                           ROOT / found[second][step]['generation_batch'], panel_rows),
                    file='pairwise-%s.json' % name, first=first, second=second, step=step)
    result = {
        'status': 'DEVELOPMENT_RESULT_SEE_PAIRED_GENERATION',
        'scope': 'R38_R6_B02_DEVELOPMENT_ONLY_NOT_INDEPENDENT_QUALITY',
        'distillation_panel_version': int(panel_version),
        'distillation_panel_sha256': preflight['panel_sha256'], 'distillation_rows': preflight['b02'],
        'teacher_cache': {k: preflight['teacher'][k] for k in ('batch', 'cache_sha256', 'receipt_sha256')},
        'start_generation': start_name,
        'start_checkpoint': {'step': start_step, 'sha256': start_receipt['checkpoint_sha256'],
                             'source': start_receipt['checkpoint_source']},
        'arms': arms, 'generation': generation_summary, 'arm_pairs': pairs,
        'tie_epsilon': analyze_run.TIE_EPSILON, 'promotion_eligible': False}
    analyze_run.dump(out, 'actual-results.json', result)
    print(json.dumps({'arms': {k: {'loss_blocks': v['loss_blocks'], 'probe': v['probe']['before']}
                               for k, v in arms.items()},
                      'generation': {tag: {name: {d: against[d]['mean_paired_delta'] for d in analyze_run.DIRECTIONS}
                                           for name, against in (('versus_base', g['versus_base']),
                                                                 ('versus_start', g['versus_start']))}
                                     for tag, g in generation_summary.items()}}, sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
