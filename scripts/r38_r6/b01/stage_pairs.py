"""R38-R6 B01: the candidate-against-candidate pairings the evaluation rule needs.

Usage: stage_pairs.py OUT_DIR PLAIN_CONTINUATION_GENERATION

Runs after analyze_stage.py on its output directory and takes the generation batches from
its results. Under the same decoder it writes:
- the selection rules of each arm checkpoint against BASE (rules 1 and 3 of the R5
  selection; rule 2 is left to the bound semantic review);
- the curriculum arm against the uniform arm at every update count both were generated at;
- every arm checkpoint against the plain continuation of the R5 recipe (the end checkpoint of
  R5 rung 3), which the rule reports next to the arms.
Raw text is written only to files named *-v100-only.json. Nothing is replayed or overwritten.
"""
import json
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_rung3
import analyze_run
import b01_worker

ARMS = ('uniform', 'curriculum')
PAIRS = 'pairs'


def generations_of(results):
    """{arm: {step: generation batch}} of the analysis results."""
    found = {}
    for tag, entry in results['generation'].items():
        arm, step = tag.rsplit('-s', 1)
        if arm not in ARMS:
            raise ValueError('not a stage arm: %s' % tag)
        if int(step) in found.get(arm, {}):
            raise ValueError('two generations of one checkpoint: %s' % tag)
        found.setdefault(arm, {})[int(step)] = entry['generation_batch']
    missing = [arm for arm in ARMS if arm not in found]
    if missing:
        raise ValueError('no generated checkpoint for the arms %s' % missing)
    return found


def plain_name(arm, step, plain_step):
    return '%s-s%03d-vs-plain-s%03d' % (arm, step, plain_step)


def curriculum_name(step):
    return 'curriculum-s%03d-vs-uniform-s%03d' % (step, step)


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    out = Path(ROOT / sys.argv[1])
    if (out / 'stage-pairs.json').exists():
        raise SystemExit('output exists; no replay')
    results = analyze_run.load(out / 'actual-results.json')
    found = generations_of(results)
    plain = ROOT / sys.argv[2]
    plain_receipt = analyze_run.load(plain / 'worker_receipt.json')
    # The plain continuation and the arms must start from the same R5 checkpoint.
    plain_start = analyze_run.load(ROOT / plain_receipt['checkpoint_source'] / 'worker_receipt.json')
    for arm in ARMS:
        if results['arms'][arm]['start_checkpoint_sha256'] != plain_start['start_checkpoint_sha256']:
            raise SystemExit('the plain continuation starts from another checkpoint than %s' % arm)
    panel, _ = b01_worker.load_panel()
    panel_rows = panel['rows']['generation']
    (out / PAIRS).mkdir(mode=0o700)
    written = {'versus_base_rules': {}, 'versus_plain_continuation': {}, 'curriculum_vs_uniform': {}}
    for arm in ARMS:
        for step in sorted(found[arm]):
            paired = analyze_run.load(out / arm / ('paired-generation-s%03d.json' % step))
            written['versus_base_rules']['%s-s%03d' % (arm, step)] = dict(
                analyze_rung3.paired_rules(paired['directions'], paired['rows']),
                rule_2_no_new_semantic_error='see the bound semantic review')
            name = plain_name(arm, step, plain_receipt['checkpoint_step'])
            written['versus_plain_continuation']['%s-s%03d' % (arm, step)] = dict(
                analyze_rung3.pairwise(out / PAIRS, name, step, plain, ROOT / found[arm][step], panel_rows),
                file='pairwise-%s.json' % name)
    for step in sorted(set(found['uniform']) & set(found['curriculum'])):
        name = curriculum_name(step)
        written['curriculum_vs_uniform']['%d' % step] = dict(
            analyze_rung3.pairwise(out / PAIRS, name, step, ROOT / found['uniform'][step],
                                   ROOT / found['curriculum'][step], panel_rows),
            file='pairwise-%s.json' % name)
    analyze_run.dump(out, 'stage-pairs.json', {
        'plain_continuation_generation': sys.argv[2], 'plain_continuation_step': plain_receipt['checkpoint_step'],
        'pairings': written, 'tie_epsilon': analyze_run.TIE_EPSILON, 'promotion_eligible': False})
    print(json.dumps(written, sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
