"""R38-R7 B03/B04: build the fixed-64-expert candidates of the same-state reading.

Usage: candidate_build.py OUT_NAME READING_VERSION SOURCE_COMMIT [TARGET]

TARGET names the reading: both (default), the frozen reading r38-r7-b01-same-state-derived-vN,
or zh-my, the direction-specific reading r38-r7-b01-same-state-directional-vN of the same
capture, whose swap candidate is E2.

The reading of the B01 capture (r38-r7-b01-same-state-derived-vN) may propose, under its
frozen rule, at most one validated swap per layer and two per model, and a router bias
calibration. This CPU step builds each proposed candidate as a GGUF:

  E1  a byte copy of S0 in which every swapped slot receives, from the pinned K128 teacher,
      the router row, the routing bias and the whole expert (gate, up and down) of the deleted
      teacher expert the reading names. The model keeps its 64 physical experts and its size;
      only those rows differ (the same-state reading simulated exactly this swap);
  B4  a byte copy of S0 in which the named routing biases move by +0.02 or -0.02 per named
      step; the steps on one slot add and share one row of the file.

  E2  the same, for the swaps the direction-specific reading of zh-my proposes.
Nothing else is written. The build reads its output back against S0: every byte outside the
planned rows must be the student's and every planned row must be the bytes the plan wrote.
The native load is the first check of the native worker. Weights never leave the V100; the
receipt holds ranges, hashes and counts.

Exit 3 when the reading proposes no candidate: nothing is written.
"""
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent, HERE.parent / 'a03', HERE.parent / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common
import panels
import same_state_worker

ROOT = panels.ROOT
LABEL = 'MT_PRUNING_R38_R7_B03_CANDIDATE_BUILD'
STATUS = 'BUILT_AND_VERIFIED_ON_CPU_NATIVE_LOAD_PENDING'
NO_CANDIDATE = 'NO_CANDIDATE_PROPOSED'
READINGS = {'both': ('r38-r7-b01-same-state-derived-v%d', 'E1'),
            'zh-my': ('r38-r7-b01-same-state-directional-v%d', 'E2')}
READING = READINGS['both'][0]
SWAP_ARMS = ('E1', 'E2')
CHUNK = 1 << 26                 # 64 MiB
EXPERTS, TEACHER_EXPERTS = 64, 128
SWAPS_PER_MODEL = 2
SWAP_TENSORS = ('ffn_gate_exps.weight', 'ffn_up_exps.weight', 'ffn_down_exps.weight',
                'ffn_gate_inp.weight', 'exp_probs_b')
BIAS_TENSOR = 'exp_probs_b'
ARMS = {'E1': 'K64_FIXED_64_WITH_VALIDATED_EXPERT_REPLACEMENT',
        'E2': 'K64_FIXED_64_WITH_VALIDATED_DIRECTIONAL_EXPERT_REPLACEMENT',
        'B4': 'K64_FIXED_64_WITH_CALIBRATED_ROUTER_BIAS'}


WIDTH = 2048                   # the hidden width of the model


def gguf_layout(path):
    """Offset, size, shape and kind of every tensor of a GGUF file, in absolute file bytes,
    and the dimension order of the reader: 'ggml' lists the fastest axis first, 'numpy' the
    slowest. It is read from the embedding, whose hidden axis has the model width."""
    import gguf
    reader = gguf.GGUFReader(str(path))
    try:
        layout = {'data_start': int(reader.data_offset), 'tensors': {
            tensor.name: {'offset': int(tensor.data_offset), 'nbytes': int(tensor.n_bytes),
                          'shape': [int(d) for d in tensor.shape], 'kind': tensor.tensor_type.name}
            for tensor in reader.tensors}}
    finally:
        if hasattr(reader, 'close'):
            reader.close()
    embedding = layout['tensors'].get('token_embd.weight')
    if embedding and embedding['shape'] and embedding['shape'][0] == WIDTH:
        layout['order'] = 'ggml'
    elif embedding and embedding['shape'][-1] == WIDTH:
        layout['order'] = 'numpy'
    else:
        raise RuntimeError('the dimension order of this gguf reader is unknown')
    return layout


def expert_axis(layout, name, experts):
    """The axis of one tensor that counts the experts. It must be the slowest axis, so that
    one expert is one contiguous block of the file."""
    shape = layout['tensors'][name]['shape']
    hits = [i for i, dim in enumerate(shape) if dim == experts]
    slowest = len(shape) - 1 if layout['order'] == 'ggml' else 0
    if len(hits) != 1 or hits[0] != slowest:
        raise RuntimeError('the experts are not the slowest axis of %s: %s' % (name, shape))
    return hits[0]


def row_range(layout, name, index, experts):
    """[start, size) of expert `index` of a tensor whose slowest axis counts experts."""
    tensor = layout['tensors'][name]
    rows = tensor['shape'][expert_axis(layout, name, experts)]
    if tensor['nbytes'] % rows:
        raise RuntimeError('the tensor is not a whole number of expert rows: ' + name)
    stride = tensor['nbytes'] // rows
    return [tensor['offset'] + index * stride, stride]


def without_experts(layout, name, experts):
    axis = expert_axis(layout, name, experts)
    return [dim for i, dim in enumerate(layout['tensors'][name]['shape']) if i != axis]


def swap_plan(layer, slot, expert, student, teacher):
    """The rows one swap writes, at the bytes the two files hold them: the router row, the
    bias and the three expert matrices of teacher expert `expert` over K64 slot `slot`."""
    plan = []
    prefix = 'blk.%d.' % int(layer)
    if not 0 <= slot < EXPERTS or not 0 <= expert < TEACHER_EXPERTS:
        raise RuntimeError('slot or expert outside the model')
    for name in SWAP_TENSORS:
        target, source = prefix + name, prefix + name
        if target not in student['tensors'] or source not in teacher['tensors']:
            raise RuntimeError('missing tensor %s' % target)
        if (student['tensors'][target]['kind'] != teacher['tensors'][source]['kind']
                or without_experts(student, target, EXPERTS) != without_experts(teacher, source,
                                                                                TEACHER_EXPERTS)):
            raise RuntimeError('the expert tensors of layer %s do not match: %s' % (layer, name))
        plan.append({'tensor': target, 'slot': slot, 'expert': expert,
                     'target': row_range(student, target, slot, EXPERTS),
                     'source': row_range(teacher, source, expert, TEACHER_EXPERTS)})
    return plan


def bias_plan(layer, slot, deltas, student):
    """The four bytes the bias steps on one slot write; the value is filled in when the old
    bias is read. Every step of the reading on one slot shares this one row."""
    name = 'blk.%d.%s' % (int(layer), BIAS_TENSOR)
    tensor = student['tensors'].get(name)
    if tensor is None or tensor['kind'] != 'F32' or tensor['shape'] != [EXPERTS]:
        raise RuntimeError('not an F32 bias of 64 experts: %s' % name)
    if not 0 <= slot < EXPERTS or not deltas or any(not delta for delta in deltas):
        raise RuntimeError('bias step outside the model')
    return [{'tensor': name, 'slot': slot, 'deltas': [float(delta) for delta in deltas],
             'target': row_range(student, name, slot, EXPERTS)}]


def read_at(handle, span):
    handle.seek(span[0])
    data = handle.read(span[1])
    if len(data) != span[1]:
        raise RuntimeError('short read at %d' % span[0])
    return data


def float32(value):
    """The float32 nearest to `value`."""
    return struct.unpack('<f', struct.pack('<f', value))[0]


def moved_bias(old, delta):
    """The float32 nearest to the float32 bias `old` plus one step, both taken in float32 as
    the reading added them."""
    return float32(old + float32(delta))


def expected(item, student, teacher):
    """The bytes one planned row must hold: the teacher's row, or the bias after its steps."""
    if 'source' in item:
        return read_at(teacher, item['source'])
    moved = struct.unpack('<f', read_at(student, item['target']))[0]
    item['bias'] = [moved]
    for delta in item['deltas']:
        moved = moved_bias(moved, delta)
        item['bias'].append(moved)
    return struct.pack('<f', moved)


def apply(student_path, teacher_path, output_path, plan):
    """Copy the student, then write the planned rows."""
    shutil.copyfile(student_path, output_path)
    with open(student_path, 'rb') as student, open(teacher_path, 'rb') as teacher, \
            open(output_path, 'r+b') as output:
        for item in plan:
            output.seek(item['target'][0])
            output.write(expected(item, student, teacher))
        output.flush()
        os.fsync(output.fileno())


def verify(student_path, teacher_path, output_path, plan):
    """Read the candidate back: every byte outside the planned rows equals S0 and every
    planned row holds the bytes the plan wrote. Returns the candidate sha256 and the number
    of bytes that differ from S0 (all of them inside the planned rows)."""
    size = student_path.stat().st_size
    if output_path.stat().st_size != size:
        raise RuntimeError('the candidate does not keep the size of S0')
    rows = sorted((tuple(item['target']), item) for item in plan)
    if any(second[0][0] < first[0][0] + first[0][1] for first, second in zip(rows, rows[1:])):
        raise RuntimeError('planned rows overlap')
    digest, changed, at, index = hashlib.sha256(), 0, 0, 0
    with open(student_path, 'rb') as student, open(output_path, 'rb') as output, \
            open(teacher_path, 'rb') as teacher:
        while at < size:
            end = size if index == len(rows) else rows[index][0][0]
            while at < end:                      # untouched bytes: S0 and the candidate agree
                length = min(CHUNK, end - at)
                before, after = read_at(student, [at, length]), read_at(output, [at, length])
                if before != after:
                    raise RuntimeError('a byte outside the planned rows changed at %d' % at)
                digest.update(after)
                at += length
            if index < len(rows):                # a planned row: the bytes the plan wrote
                (start, length), item = rows[index]
                before, after = read_at(student, [start, length]), read_at(output, [start, length])
                if after != expected(dict(item), student, teacher):
                    raise RuntimeError('a planned row does not hold its bytes: ' + item['tensor'])
                changed += sum(a != b for a, b in zip(before, after))
                digest.update(after)
                at, index = start + length, index + 1
    return {'sha256': digest.hexdigest(), 'bytes_compared': size, 'bytes_changed': changed}


def plan_arm(arm, swaps, bias, student, teacher, mask):
    """The rows one candidate writes, checked against the retained-expert mask."""
    plan, layers = [], []
    if arm in SWAP_ARMS:
        if len(swaps['layers']) > SWAPS_PER_MODEL:
            raise RuntimeError('the reading names more than two swaps')
        for item in swaps['layers']:
            if item['layer'] in layers:
                raise RuntimeError('two swaps in one layer')
            layers.append(item['layer'])
            if not 0 <= item['slot'] < EXPERTS:
                raise RuntimeError('slot or expert outside the model')
            if mask[int(item['layer'])][item['slot']] != item['retained_expert']:
                raise RuntimeError('the slot does not hold the retained expert the reading names')
            if item['expert'] in mask[int(item['layer'])]:
                raise RuntimeError('the swapped-in expert is retained, not deleted')
            plan += swap_plan(item['layer'], item['slot'], item['expert'], student, teacher)
    else:
        steps = {}                                      # every step on one slot shares one row
        for layer in bias['layers']:
            for shift in layer['shifts']:
                if not 0 <= shift['slot'] < EXPERTS:
                    raise RuntimeError('bias step outside the model')
                if mask[int(layer['layer'])][shift['slot']] != shift['expert']:
                    raise RuntimeError('the bias step names another retained expert')
                steps.setdefault((int(layer['layer']), shift['slot']), []).append(shift['delta'])
        for (layer, slot), deltas in steps.items():
            plan += bias_plan(layer, slot, deltas, student)
    return plan


def checks_of(plan, facts, student_bytes):
    """The build checks of one candidate: what the spec asks before a native load."""
    changed = sorted({item['tensor'] for item in plan})
    return {
        'bytes_outside_planned_rows_identical_to_s0': True,
        'planned_rows_hold_their_bytes': True,
        'header_identical': True,
        'file_size_unchanged': facts['bytes_compared'] == student_bytes,
        'shared_experts_untouched': not any('_shexp' in name for name in changed),
        'only_expert_router_and_bias_tensors_touched': all(
            name.split('.', 2)[-1] in SWAP_TENSORS for name in changed),
        'gguf_bytes_changed': facts['bytes_changed'] > 0}


def build(out_name, reading_version, source_commit, target='both'):
    """Build every proposed candidate of one reading into a new directory."""
    template, swap_arm = READINGS[target]
    reading_dir = template % reading_version
    reading_path = ROOT / reading_dir / 'actual-results.json'
    reading = json.loads(reading_path.read_bytes())
    if reading['source_commit'] != source_commit:
        raise SystemExit('the reading belongs to another commit')
    swaps, bias = reading['replacement_candidate'], reading['router_calibration']
    proposed = [arm for arm, flag in ((swap_arm, swaps['proposed']), ('B4', bias['proposed'])) if flag]
    summary = {'label': LABEL, 'reading': {'directory': reading_dir, 'version': reading_version,
                                           'target': target,
                                           'sha256': common.mw.l02_worker.sha256_file(reading_path),
                                           'source_commit': source_commit},
               'replacement_candidate': swaps, 'router_calibration': bias,
               'not_proposed': [arm for arm in (swap_arm, 'B4') if arm not in proposed]}
    if not proposed:
        return dict(summary, status=NO_CANDIDATE)
    out = ROOT / out_name
    out.mkdir(mode=0o700, exist_ok=False)
    student_path, teacher_path = common.mw.l02_worker.MODEL, same_state_worker.TEACHER
    identity = {}
    for role, path, pin in (('student', student_path, common.mw.l02_worker.MODEL_SHA256),
                            ('teacher', teacher_path, same_state_worker.TEACHER_SHA256)):
        if common.mw.l02_worker.sha256_file(path) != pin:
            raise RuntimeError('%s pin drift' % role)
        identity[role] = {'path': str(path), 'sha256': pin, 'bytes': path.stat().st_size}
    student, teacher, mask = gguf_layout(student_path), gguf_layout(teacher_path), \
        same_state_worker.load_mask()
    arms = {}
    for arm in proposed:
        plan = plan_arm(arm, swaps, bias, student, teacher, mask)
        output_path = out / (arm.lower() + '.gguf')
        apply(student_path, teacher_path, output_path, plan)
        try:
            facts = verify(student_path, teacher_path, output_path, plan)
            checks = checks_of(plan, facts, identity['student']['bytes'])
            if not all(checks.values()):
                raise RuntimeError('a build check failed: %s' % checks)
        except Exception:
            output_path.unlink()
            raise
        arms[arm] = dict(facts, file=output_path.name, meaning=ARMS[arm],
                         tensors_changed=sorted({item['tensor'] for item in plan}),
                         physical_experts_per_layer=EXPERTS, rows=plan, checks=checks,
                         native_load='PENDING: the native worker loads the candidate')
        print(json.dumps({'arm': arm, 'bytes_changed': facts['bytes_changed'],
                          'sha256': facts['sha256']}), flush=True)
    return dict(summary, status=STATUS, identity=identity, arms=arms,
                rule='Built only from a candidate the frozen reading proposed; its test is '
                     'paired native generation on SCREEN-64 against N0 under R7-GATE-v1. '
                     'Nothing is adopted here.')


def main():
    if len(sys.argv) not in (4, 5) or (len(sys.argv) == 5 and sys.argv[4] not in READINGS):
        raise SystemExit(__doc__)
    if (ROOT / sys.argv[1]).exists():
        raise SystemExit('output exists; no replay')
    result = build(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4] if len(sys.argv) == 5 else 'both')
    if result['status'] == STATUS:
        common.mw.write_new(ROOT / sys.argv[1] / 'candidate.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'arms'}, sort_keys=True, indent=1))
    return 0 if result['status'] == STATUS else 3


if __name__ == '__main__':
    sys.exit(main())
