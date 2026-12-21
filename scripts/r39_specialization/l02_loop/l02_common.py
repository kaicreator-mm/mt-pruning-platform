"""L02: the Loop trained, with its controls, on the original 1.8B. What the plan, the training and the receipt
share. CPU, torch-free.

Four arms under one recipe and one budget, each starting from the same weights and training on the same rows in
the same steps in the same order:
  off                    plain SFT: LoRA on the attention projections, the arm `attention` of F01
  direct                 the direct adapter of L01: R before the window, O after it, one pass
  equal_compute_nonloop  the control of the structure: the parameters and the compute of the Loop without the re-entry
  loop                   the shared re-entry of L01 on the window L01 qualified, one extra visit
When a teacher set of the same rows is usable, the pair of loop and equal_compute_nonloop is trained again on the
accepted teacher sequences instead of the references: the matched distillation arms, the second attempt of the
strategy. No arm selects a checkpoint. The development gate is the one of F01, word for word, read for every
arm against the base. The node passes when a loop arm passes that gate, is not weaker than its control, and
repairs at least one relation error of the base (RULE). Raw text and token ids stay on the V100.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', NODES / 'p02_smoke', NODES / 'f01_sft', NODES / 'k01_teacher', NODES / 'k02_distill'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import f01_plan  # noqa: E402
import k02_common  # noqa: E402

NODE = 'L02'
MODEL = 'hy-mt3-1.8b'
ARM = 'hf18-fp16'
LORA, STRUCTURE = 'lora', 'loop'
ARMS = {
    'off': {'kind': LORA, 'meaning': 'plain SFT: LoRA (r 16, alpha 32) on the attention projections, the arm `attention` of F01'},
    'direct': {'kind': STRUCTURE, 'mode': 'direct', 'meaning': 'the direct adapter of L01: R before the window and O after it, one pass'},
    'equal_compute_nonloop': {'kind': STRUCTURE, 'mode': 'equal_compute_nonloop',
                              'meaning': 'the control of the structure: the parameters and the compute of the Loop without the re-entry'},
    'loop': {'kind': STRUCTURE, 'mode': 'loop', 'meaning': 'the shared re-entry of L01 on the qualified window, one extra visit'},
    'loop_distill': {'kind': STRUCTURE, 'mode': 'loop', 'targets': 'teacher',
                     'meaning': 'the Loop trained on the accepted teacher sequences of the same rows: the second attempt'},
    'equal_compute_nonloop_distill': {'kind': STRUCTURE, 'mode': 'equal_compute_nonloop', 'targets': 'teacher',
                                      'meaning': 'the control of the structure under the same teacher targets'},
}
CE_ARMS = ('off', 'direct', 'equal_compute_nonloop', 'loop')
DISTILL_ARMS = ('loop_distill', 'equal_compute_nonloop_distill')
ATTEMPTS = (('loop', 'equal_compute_nonloop'), ('loop_distill', 'equal_compute_nonloop_distill'))
EPOCHS = 10                            # passes over the admitted rows; each step holds 8 rows a direction
RECIPE = dict(k02_common.RECIPE, epochs=EPOCHS, loss='the mean over the two directions of the token-mean cross-entropy '
              'of the direction over the translation and the end token; every step holds both directions in equal '
              'numbers; the arms differ in what is trained and, for the distillation arms, in the supervised text only')
CODE = ['l02_loop/l02_common.py', 'l02_loop/l02_rows.py', 'l02_loop/l02_plan.py', 'l02_loop/l02_train.py', 'l02_loop/l02_read.py',
        'l02_loop/l02_node.py', 'l01_loop/l01_model.py', 'l01_loop/l01_common.py', 'f01_sft/f01_train.py', 'f01_sft/f01_gate.py',
        'f01_sft/f01_read.py', 'f01_sft/f01_node.py', 'p01_baseline/p01_hf.py']
KINDS = ('-', 'relation', 'number', 'entity', 'omission', 'other')
RULE = {
    'window': 'the window L01 qualified, as its receipt names it: the same layers, the same arms, one extra visit',
    'same': 'every arm starts from the same weights and trains on the same rows in the same steps in the same order '
            'under the same recipe and seed; the arms differ in what is trained, and the distillation arms in the '
            'supervised text only',
    'parameters': 'LoRA on the four attention projections of every layer against two square matrices in the window: '
                  'the counts are written in the plan; equal_compute_nonloop holds exactly the parameters and the '
                  'compute of loop and is the control the Task DAG asks for',
    'selection': 'none: the state of the last step is the candidate of an arm; no checkpoint is chosen on dev192 or '
                 'on the cal rows (the cal cross-entropy against the references is read before and after for diagnosis only)',
    'gate': 'the development gate of F01, word for word (plan.gate): the mechanical step on SCREEN-64 and on dev192, '
            'then the classes correct, minor and major read on the pairs, only for an arm that passes it',
    'relation_errors': 'read by the readers of the classes on every marked row: the kind of the error of each text, '
                       'relation when it misstates who did what to whom, a negation, a condition or the direction of a '
                       'comparison, else number, entity, omission or other, and none when the text is correct',
    'node': 'L02 passes when a loop arm passes the frozen gate against the base, both steps on SCREEN-64 and on dev192, '
            'is not weaker than its equal-compute control (in each direction the paired sentence-mean chrF++ of the '
            'loop arm against the control is not negative, and the loop arm turns no more rows major), and repairs at '
            'least one relation error of the base: the marked rows where the base text carries a relation error and the '
            'loop text none, less the rows where the reverse holds, are one or more',
    'attempts': 'the CE attempt first; where a teacher set of the same rows is usable, the distillation attempt beside '
                'it; the node takes the first attempt that passes',
    'closing': 'two valid screen failures of the loop arms close the Loop strategy of this capacity',
    'negative': 'when no loop arm passes, the node is COMPLETE_NEGATIVE and the original 1.8B stays the usable start',
    'registered': 'before any training of the node',
}
GATE = dict(f01_plan.GATE)             # the gate of F01 as it was registered; nothing here lowers or raises it


def trainable_count(kind, hidden, layers, recipe, attention=None):
    """The trainable parameters of an arm, counted from the model's dimensions. LoRA holds A (r by the input of the
    projection) and B (the output by r) on every projection of every layer; the query, key and value projections read
    the hidden state, the query projection and the output projection are as wide as the attention (the heads times
    the head size), and the key and value projections end in the key/value heads, which are fewer under grouped
    queries. The Loop block is two square matrices of the hidden size."""
    if kind == LORA:
        width = hidden if attention is None else attention['heads'] * attention['head_dim']
        key_value = hidden if attention is None else attention['key_value_heads'] * attention['head_dim']
        return layers * recipe['lora']['r'] * (4 * hidden + 2 * width + 2 * key_value)
    return 2 * hidden * hidden
