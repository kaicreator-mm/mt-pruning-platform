"""K02: sequence distillation of the 1.8B on the accepted teacher sequences of K01, against the references of
the same rows under the same number of updates. What the plan, the training and the receipt share. CPU, torch-free.

Two arms, one recipe, one budget, both fixed before any training:
  distill    the student is trained on the sequences the original 7B wrote for the source sentences and the
             readers accepted (K01): sequence distillation with hard targets, the cross-entropy of the translation
             and the end token. No token-level KL is taken across the two models; whether their tokenizers agree
             is a fact the plan records and nothing more.
  reference  the same student, the same source rows, the same steps with the same rows in each, the same recipe
             and seed, trained on the references of exactly those rows: the same-source, same-update control.
Neither arm selects a checkpoint: the adapters of the last step are the candidate of the arm. The development
gate is the one of F01, word for word. The node passes when the distillation arm passes that gate against the
base and is not weaker than the reference arm (RULE). Raw text and token ids stay on the V100.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', NODES / 'p02_smoke', NODES / 'f01_sft', NODES / 'k01_teacher'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import f01_plan  # noqa: E402
import f01_train  # noqa: E402

NODE = 'K02'
MODEL = 'hy-mt3-1.8b'
TEACHER = 'hy-mt3-7b'
ARM = 'hf18-fp16'
ARMS = {'distill': 'the accepted teacher sequences of K01 as the targets',
        'reference': 'the references of exactly the same rows as the targets'}
EPOCHS = 10                            # passes over the accepted rows; each step holds 8 rows a direction
MODULES = ('q_proj', 'k_proj', 'v_proj', 'o_proj')      # the arm `attention` of F01
CODE = ['k02_distill/k02_common.py', 'k02_distill/k02_rows.py', 'k02_distill/k02_plan.py', 'k02_distill/k02_train.py',
        'k02_distill/k02_node.py', 'f01_sft/f01_train.py', 'f01_sft/f01_gate.py', 'f01_sft/f01_read.py',
        'f01_sft/f01_node.py', 'p01_baseline/p01_hf.py']
RECIPE = dict(f01_train.RECIPE, modules=list(MODULES), lora=f01_train.LORA, loss_weighting='direction', epochs=EPOCHS,
              loss='the mean over the two directions of the token-mean cross-entropy of the direction over the '
                   'translation and the end token; every step holds both directions in equal numbers; the two arms '
                   'differ in the supervised text only')
RULE = {
    'same': 'both arms start from the same weights and train on the same source rows in the same steps in the same '
            'order under the same recipe and seed; only the supervised text differs',
    'selection': 'none: the adapters of the last step are the candidate of an arm; no checkpoint is chosen on dev192 '
                 'or on the cal rows. The cross-entropy of the cal rows against their references is read before and '
                 'after for diagnosis only: it is what the reference arm trains toward and selects nothing',
    'gate': 'the development gate of F01, word for word (plan.gate): the mechanical step on SCREEN-64 and on dev192, '
            'then the classes correct, minor and major read on the pairs, only for an arm that passes it',
    'control': 'the reference arm is a control of this node: its gate is read and recorded, and it is never the '
               'candidate of K02',
    'node': 'K02 passes when the distillation arm passes the frozen gate against the base, both steps on SCREEN-64 '
            'and on dev192, and is not weaker than the reference arm: in each direction the paired sentence-mean '
            'chrF++ of distillation against reference is not negative, and distillation turns no more rows major '
            'than reference does, counted over every marked row of both arms',
    'negative': 'when the distillation arm does not pass the gate, or passes it and is weaker than the reference '
                'arm, the node is COMPLETE_NEGATIVE: the teacher added nothing that the references of the same rows '
                'do not hold, and the original 1.8B stays the usable start of this capacity',
    'registered': 'before any training of the node',
}
GATE = dict(f01_plan.GATE)             # the gate of F01 as it was registered; nothing here lowers or raises it


def steps_of(distill, reference, recipe):
    """The steps of both arms from one draw: f01_train.steps_of over the distill rows, and the reference rows by id."""
    by_id = {row['id']: row for row in reference}
    first = f01_train.steps_of(distill, recipe)
    second = [[by_id[row['id']] for row in step] for step in first]
    return first, second
