"""K01E, the first step: the rule that selects among the teachers, registered before a candidate of the Gemini or the
30B teacher is read. CPU, torch-free.

  python -I -B scripts/r39_specialization/k01_teacher/k01e_rule.py

Writes results/K01E/selection-rule-v1.json once. The rule reads the verdicts of the two readers and the adjudication
of this repository over training-side sources only; dev192, SCREEN-64 and the holdout are never read here. The
aggregate standing of the 7B (the receipt of K01) was known when the rule was written; nothing of the Gemini or the
30B teacher was.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import p01_budget  # noqa: E402

NODE = 'K01E'
CODE = ['k01_teacher/k01e_rule.py']
VERSION = 'v1'
TEACHERS = ('gemini', 'k128', 'hy-mt3-7b')           # the order every tie falls back to
RULE = {
    'version': VERSION,
    'qualified': 'a candidate is qualified when k01_review.bind decides ACCEPT for it: no mechanical reason, two '
                 'independent readers, the adjudication where they disagreed',
    'standing': 'against the admitted reference of the same source, from the readers: teacher_better only when both '
                'readers write teacher_better and the decision is ACCEPT; teacher_worse when both write teacher_worse or '
                'the decision is REJECT; equal otherwise',
    'common_sources': 'the rows of the pack with a qualified candidate of every teacher compared (gemini, k128, hy-mt3-7b); '
                      'reported with the coverage of the pack and the distribution of direction, label and length against '
                      'the pack (the selection bias), never repaired',
    'fixed_teacher_arms': 'K02A (gemini), K02B (k128) and K02E (hy-mt3-7b) train on the qualified candidates of their '
                          'teacher over the common sources only, beside K02D on the verified references of the same rows, '
                          'with the same trainable size, steps and gate',
    'direction_threshold': 'a teacher whose acceptance rate over the common sources of a direction is below two thirds of '
                           'the acceptance rate of the references on the reviewed teacher_source units of that direction is '
                           'kept out of the selection in that direction and shown in the comparison as it is',
    'selection': 'per row of the common sources the verified reference, unless exactly the candidates that stand '
                 'teacher_better: among those the teacher with the higher acceptance rate over the common sources of the '
                 'direction, then the teacher whose qualified candidates over the common sources hold fewer supervised '
                 'tokens, then the order %s; every row of the multi-teacher arm records its source, the teacher kept and '
                 'the reason' % (TEACHERS,),
    'best_teacher': 'per direction the teacher with the most rows teacher_better less the rows teacher_worse over the '
                    'common sources, ties by the acceptance rate, then by %s; when no teacher stands above the reference '
                    '(not more rows teacher_better than teacher_worse) the reference is the best teacher of the direction' % (TEACHERS,),
    'readings': 'per teacher, direction and common sources: acceptance rate, standing shares, the failed checks of the '
                'rejected candidates by check (meaning, completeness, naturalness, numbers_units and polarity_roles, '
                'entities), mean chrF++ against the reference (recorded, a gate to nothing), capped or unfinished rows, '
                'supervised tokens of the qualified candidates',
    'never': ['dev192, SCREEN-64, the holdout or any evaluation row', 'a self-check of a teacher', 'the size of a teacher '
             'as evidence of anything', 'a threshold moved after a reading'],
    'known_when_written': 'the aggregate standing of the 7B over the four waves of K01 (weaker than the reference in both '
                          'directions); nothing of the Gemini or the 30B teacher',
    'scope': 'R39_DENSE_R1_K01E_TEACHER_SELECTION_RULE_REGISTERED_BEFORE_ANY_READING',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    node = common.node(NODE)
    value = dict(RULE, node=NODE, title=node['title'], registered_at=common.now(), operator=p01_budget.OPERATOR,
                 code_commit=common.git('rev-parse', 'HEAD'), code_sha256=common.code_sha256(CODE))
    digest = common.write_new(common.RESULTS / NODE / ('selection-rule-%s.json' % VERSION), value)
    print(json.dumps({'node': NODE, 'rule': VERSION, 'sha256': digest, 'registered_at': value['registered_at']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
