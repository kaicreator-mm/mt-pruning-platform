"""R38-R8 A01: the verified reader of the R7 same-state capture. numpy only, torch-free.

The capture `r38-r7-b01-same-state-v1` holds, for 256 planned training rows and eight
positions per row (2,048 positions), at layers 3, 8, 15 and 31: the state X that K64 presented
to its MoE, the routing probabilities of both models on X (Ps, Pt), their routers and biases,
the output of every K64 expert (Ys) and of every K128 expert (Yt) on X, and the two shared
experts' outputs. Every array is checked against the worker receipt of the capture before it
is returned. The routing and reconstruction arithmetic is that of the R7 reading
(`scripts/r38_r7/b01/same_state_analyze.py`), imported unchanged so that a number read here
is the number R7 reported.

The R7 fit/validation split of the reading (rows sorted by token-record hash inside each
direction alternate between the two) is exposed because A02 keeps its roles: an R7 fit row
never becomes a validation row of R8.
"""
import hashlib
import json
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'r38_r7', HERE.parents[1] / 'r38_r7' / 'b02',
           HERE.parents[1] / 'r38_r7' / 'b01', HERE.parents[1] / 'r38_r6_1'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r8_common  # noqa: E402

import common  # noqa: E402  the R38-R7 controller, torch-free
from same_state_analyze import (DIRECTIONS, SPLITS, position_table, relative_error,  # noqa: E402
                                reconstruct, routing, selections, weights_matrix)
from same_state_worker import LAYERS as R7_LAYERS  # noqa: E402
from same_state_worker import MASK, MASK_SHA256, PER_ROW, SCALE, TOP_K  # noqa: E402

BATCH = 'r38-r7-b01-same-state-v1'
FLOAT_ARRAYS = ('Ps', 'Pt', 'Ws', 'Wt', 'bs', 'bt')
HALF_ARRAYS = ('X', 'Ys', 'Yt', 'shared_student', 'shared_teacher')
ARRAYS = FLOAT_ARRAYS + HALF_ARRAYS
FP16_UNIT_ROUNDOFF = 2.0 ** -11


def sha256_file(path):
    return common.mw.l02_worker.sha256_file(path)


def source():
    """The capture directory after the chain and receipt identity checks."""
    return r8_common.terminal(BATCH)[0]


def receipt():
    return r8_common.terminal(BATCH)[1]


def positions_meta(source_dir=None):
    """The position rows of the capture (row hash, direction, pool, positions, response flags),
    verified against the receipt hash."""
    source_dir = source_dir if source_dir is not None else source()
    path = source_dir / 'positions.json'
    expected = receipt()['positions_sha256']
    if sha256_file(path) != expected:
        raise RuntimeError('positions.json does not equal the capture receipt')
    return json.loads(path.read_bytes())


def r7_split(meta):
    """The fit/validation label of every captured position, as the R7 reading assigned it."""
    split, direction, pool, response = position_table(meta['rows'])
    return split, direction, pool, response


def retained_mask(ids):
    mask = np.asarray(ids, dtype=np.int64)
    if mask.shape != (64,) or len(set(mask.tolist())) != 64 or not ((0 <= mask) & (mask < 128)).all():
        raise ValueError('the mask does not name 64 distinct K128 experts')
    retained = np.zeros(128, dtype=bool)
    retained[mask] = True
    return mask, retained


def read_layer(layer, source_dir=None, facts=None, dtype=None):
    """The arrays of one layer in `dtype` (default float32, as the R7 reading read them), the
    retained-expert mask and the three reconstructions the reading compares. Every file is
    hashed against the worker receipt before it is loaded."""
    dtype = np.float32 if dtype is None else dtype
    source_dir = source_dir if source_dir is not None else source()
    facts = facts if facts is not None else receipt()['layers'][str(layer)]
    floats = {}
    for array in ARRAYS:
        path = source_dir / ('layer-%02d-%s.npy' % (layer, array))
        if sha256_file(path) != facts['files'][path.name]['sha256']:
            raise RuntimeError('array drift: ' + path.name)
        floats[array] = np.load(path).astype(dtype)
    if not all(np.isfinite(value).all() for value in floats.values()):
        raise RuntimeError('a nonfinite array at layer %d' % layer)
    mask, retained = retained_mask(facts['mask'])
    state = {'f': floats, 'mask': mask, 'retained': retained, 'layer': int(layer),
             'deleted': np.nonzero(~retained)[0].tolist()}
    state['student_score'] = floats['Ps'] + floats['bs'][None, :]
    state['teacher_score'] = floats['Pt'] + floats['bt'][None, :]
    state['student_ids'], _ = routing(state['student_score'], floats['Ps'], np.ones(64, bool))
    state['teacher_ids'], _ = routing(state['teacher_score'], floats['Pt'], np.ones(128, bool))
    state['student_weights'] = weights_matrix(*routing(state['student_score'], floats['Ps'], np.ones(64, bool)), 64)
    state['teacher_weights'] = weights_matrix(*routing(state['teacher_score'], floats['Pt'], np.ones(128, bool)), 128)
    state['original'] = floats['Yt'][mask]            # the K128 expert of every K64 slot
    return state


def routed(state, weights, table):
    return reconstruct(weights, table)


def target(state):
    """routed_T0(x): the K128 routing and experts on the student state."""
    return routed(state, state['teacher_weights'], state['f']['Yt'])


def student(state):
    """routed_S0(x): what the K64 layer actually computed on x, routed part only."""
    return routed(state, state['student_weights'], state['f']['Ys'])


def delta_routed(state):
    """The supervision target of the D nodes: routed_T0(x) - routed_S0(x)."""
    return target(state) - student(state)


def delta_shared(state):
    """The shared-expert difference of the two models on the same state, accounted separately."""
    return state['f']['shared_teacher'] - state['f']['shared_student']


def restricted_teacher(state):
    """The K128 routing restricted to the retained ids, with the K128 expert functions."""
    allowed = weights_matrix(*routing(state['teacher_score'], state['f']['Pt'], state['retained']), 128)
    return routed(state, allowed, state['f']['Yt'])


def student_routing_original_functions(state):
    """The K64 routing with the K128 expert functions of the retained ids."""
    return routed(state, state['student_weights'], state['original'])


def position_sha(meta):
    """A digest of the position table: which row, direction, pool and positions were captured."""
    canonical = json.dumps([[row['row'], row['direction'], row['pool'], row['positions']]
                            for row in meta['rows']], separators=(',', ':')).encode()
    return hashlib.sha256(canonical).hexdigest()


LAYERS = tuple(R7_LAYERS)
ROW_POSITIONS = tuple(PER_ROW)
