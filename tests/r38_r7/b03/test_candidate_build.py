"""The B03 candidate build on byte files: the rows a swap or a bias step writes, and the
read-back that proves nothing else changed. Mechanism checks, not measurements."""
import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r7', 'scripts/r38_r7/a03', 'scripts/r38_r7/a01', 'scripts/r38_r7/b02',
           'scripts/r38_r7/b01', 'scripts/r38_r7/b03', 'scripts/r38_r6_1'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import candidate_build as build

MASK = {3: list(range(64)), 8: list(range(64, 128))}
LAYER = 'blk.3.'
# suffix, kind, the shape after the leading dimension, bytes per element
TENSORS = (('ffn_gate_inp.weight', 'F32', [4], 4), ('exp_probs_b', 'F32', [], 4),
           ('ffn_gate_exps.weight', 'Q4_K', [2, 4], 1), ('ffn_up_exps.weight', 'Q4_K', [2, 4], 1),
           ('ffn_down_exps.weight', 'Q6_K', [4, 2], 1), ('ffn_gate_shexp.weight', 'F16', [4], 2))


def toy_file(folder, name, experts, teacher):
    """A toy model file and its layout: layers 3 and 8 of a router, a bias, three expert
    banks and a shared expert of two rows. Every teacher byte is odd and every S0 byte is
    even, so a copied row differs from the old row in every byte."""
    layout, data, offset = {'data_start': 8, 'order': 'numpy', 'tensors': {}}, bytearray(
        name.encode().ljust(8, b'\0')), 8
    for layer in (3, 8):
        for suffix, kind, rest, size in TENSORS:
            rows = 2 if suffix == 'ffn_gate_shexp.weight' else experts
            stride = size * (rest[0] * rest[1] if len(rest) == 2 else rest[0] if rest else 1)
            layout['tensors']['blk.%d.%s' % (layer, suffix)] = {
                'offset': offset, 'nbytes': rows * stride, 'shape': [rows] + rest, 'kind': kind}
            for i in range(rows):
                data += bytes(((i * 13 + j * 3) * 2 + teacher) % 256 for j in range(stride))
            offset += rows * stride
    path = folder / (name + '.gguf')
    path.write_bytes(data)
    return path, layout


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def swap(**changes):
    return dict({'layer': '3', 'slot': 5, 'retained_expert': 5, 'expert': 100}, **changes)


class SwapTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.student_path, self.student = toy_file(self.folder, 'S0', 64, 0)
        self.teacher_path, self.teacher = toy_file(self.folder, 'K128', 128, 1)

    def build(self, plan, name='candidate.gguf'):
        output = self.folder / name
        build.apply(self.student_path, self.teacher_path, output, plan)
        return output, build.verify(self.student_path, self.teacher_path, output, plan)

    def test_a_swap_copies_five_rows_and_nothing_else(self):
        plan = build.swap_plan(3, 5, 100, self.student, self.teacher)
        self.assertEqual([item['tensor'][len(LAYER):] for item in plan], list(build.SWAP_TENSORS))
        for item in plan:
            target, source = self.student['tensors'][item['tensor']], self.teacher['tensors'][item['tensor']]
            self.assertEqual(item['target'], [target['offset'] + 5 * target['nbytes'] // 64,
                                              target['nbytes'] // 64])
            self.assertEqual(item['source'], [source['offset'] + 100 * source['nbytes'] // 128,
                                              source['nbytes'] // 128])
        output, facts = self.build(plan)
        before, after, teacher = (p.read_bytes() for p in (self.student_path, output, self.teacher_path))
        self.assertEqual(len(after), len(before))
        changed = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
        self.assertEqual(changed, sorted(item['target'][0] + j for item in plan
                                         for j in range(item['target'][1])))
        for item in plan:
            at, size = item['target']
            self.assertEqual(after[at:at + size], teacher[item['source'][0]:item['source'][0] + size])
        self.assertEqual((facts['bytes_changed'], facts['bytes_compared'], facts['sha256']),
                         (len(changed), len(before), hashlib.sha256(after).hexdigest()))
        checks = build.checks_of(plan, facts, len(before))
        self.assertTrue(all(checks.values()), checks)
        self.assertEqual(facts, build.verify(self.student_path, self.teacher_path, output, plan))

    def test_the_read_back_refuses_any_other_change(self):
        plan = build.swap_plan(3, 5, 100, self.student, self.teacher)
        output, _ = self.build(plan)
        saved = output.read_bytes()
        for at, message in ((0, 'outside the planned rows'), (plan[0]['target'][0] + 2, 'planned row'),
                            (len(saved) - 1, 'outside the planned rows')):
            output.write_bytes(saved[:at] + bytes([saved[at] ^ 0x55]) + saved[at + 1:])
            with self.assertRaisesRegex(RuntimeError, message):
                build.verify(self.student_path, self.teacher_path, output, plan)
        output.write_bytes(saved[:-1])
        with self.assertRaisesRegex(RuntimeError, 'size'):
            build.verify(self.student_path, self.teacher_path, output, plan)

    def test_a_mismatched_teacher_tensor_is_refused(self):
        for defect in ('kind', 'shape', 'experts', 'missing'):
            teacher = json.loads(json.dumps(self.teacher))
            tensor = teacher['tensors'][LAYER + 'ffn_down_exps.weight']
            if defect == 'kind':
                tensor['kind'] = 'Q4_K'
            elif defect == 'shape':
                tensor['shape'] = [128, 2, 4]
            elif defect == 'experts':
                tensor['shape'][0] = 96
            else:
                del teacher['tensors'][LAYER + 'ffn_down_exps.weight']
            with self.subTest(defect=defect), self.assertRaises(RuntimeError):
                build.swap_plan(3, 5, 100, self.student, teacher)
        for slot, expert in ((64, 100), (5, 128), (-1, 100)):
            with self.assertRaises(RuntimeError):
                build.swap_plan(3, slot, expert, self.student, self.teacher)

    def test_a_bias_step_moves_one_float32(self):
        plan = build.bias_plan(3, {'slot': 7, 'delta': 0.02}, self.student)
        bias = self.student['tensors'][LAYER + 'exp_probs_b']
        self.assertEqual(plan[0]['target'], [bias['offset'] + 28, 4])
        output, facts = self.build(plan)
        at = bias['offset'] + 28
        old = struct.unpack('<f', self.student_path.read_bytes()[at:at + 4])[0]
        after = output.read_bytes()[at:at + 4]
        self.assertEqual(after, struct.pack('<f', old + 0.02))
        self.assertEqual(plan[0]['bias'], [old, struct.unpack('<f', after)[0]])
        self.assertLessEqual(facts['bytes_changed'], 4)
        for shift in ({'slot': 64, 'delta': 0.02}, {'slot': 7, 'delta': 0.0}, {'slot': -1, 'delta': 0.02}):
            with self.assertRaises(RuntimeError):
                build.bias_plan(3, shift, self.student)


class PlanTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.student_path, self.student = toy_file(self.folder, 'S0', 64, 0)
        self.teacher_path, self.teacher = toy_file(self.folder, 'K128', 128, 1)

    def test_the_swap_plan_follows_the_mask(self):
        self.assertEqual(len(build.plan_arm('E1', {'layers': [swap()]}, {}, self.student, self.teacher,
                                      MASK)), 5)
        for bad, message in ((swap(retained_expert=6), 'retained expert the reading names'),
                             (swap(expert=10), 'retained, not deleted'),
                             (swap(slot=200), 'outside the model')):
            with self.subTest(bad=bad), self.assertRaisesRegex(RuntimeError, message):
                build.plan_arm('E1', {'layers': [bad]}, {}, self.student, self.teacher, MASK)
        second = swap(slot=6, retained_expert=6)
        with self.assertRaisesRegex(RuntimeError, 'one layer'):
            build.plan_arm('E1', {'layers': [swap(), second]}, {}, self.student, self.teacher, MASK)
        third = dict(swap(slot=9, retained_expert=73, expert=3), layer='8')
        self.assertEqual(len(build.plan_arm('E1', {'layers': [swap(), third]}, {}, self.student,
                                      self.teacher, MASK)), 10)
        with self.assertRaisesRegex(RuntimeError, 'two swaps'):
            build.plan_arm('E1', {'layers': [swap(), second, third]}, {}, self.student, self.teacher, MASK)

    def test_the_bias_plan_follows_the_mask(self):
        bias = {'layers': [{'layer': '3', 'shifts': [{'slot': 7, 'expert': 7, 'delta': -0.02}]}]}
        self.assertEqual(len(build.plan_arm('B4', {}, bias, self.student, self.teacher, MASK)), 1)
        bias['layers'][0]['shifts'][0]['expert'] = 8
        with self.assertRaisesRegex(RuntimeError, 'another retained expert'):
            build.plan_arm('B4', {}, bias, self.student, self.teacher, MASK)


class BuildTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.student_path, self.student = toy_file(self.folder, 'S0', 64, 0)
        self.teacher_path, self.teacher = toy_file(self.folder, 'K128', 128, 1)
        reading = self.folder / (build.READING % 1)
        reading.mkdir()
        self.reading = reading / 'actual-results.json'
        self.swaps = {'proposed': True, 'rule': 'r', 'layers': [
            swap(), dict(swap(slot=9, retained_expert=73, expert=3), layer='8')]}
        self.bias = {'proposed': True, 'layers': [
            {'layer': '3', 'shifts': [{'slot': 7, 'expert': 7, 'delta': 0.02}]}]}
        holder, teacher = build.common.mw.l02_worker, build.same_state_worker
        for target, values in ((build, dict(ROOT=self.folder)),
                               (holder, dict(MODEL=self.student_path, MODEL_SHA256=sha(self.student_path))),
                               (teacher, dict(TEACHER=self.teacher_path, TEACHER_SHA256=sha(self.teacher_path),
                                              load_mask=lambda: MASK)),
                               (build, dict(gguf_layout=lambda path: {self.student_path: self.student,
                                                                      self.teacher_path: self.teacher}[path]))):
            patcher = mock.patch.multiple(target, **values)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.out = self.folder / 'r38-r7-b03-candidate-v1'

    def write(self, swaps, bias, commit='abc'):
        self.reading.write_text(json.dumps({'source_commit': commit, 'replacement_candidate': swaps,
                                            'router_calibration': bias}), encoding='utf-8')

    def run_main(self, out='r38-r7-b03-candidate-v1'):
        with mock.patch.object(sys, 'argv', ['candidate_build.py', out, '1', 'abc']):
            return build.main()

    def test_every_proposed_candidate_is_built_with_its_checks(self):
        self.write(self.swaps, self.bias)
        self.assertEqual(self.run_main(), 0)
        facts = json.loads((self.out / 'candidate.json').read_bytes())
        self.assertEqual((facts['status'], sorted(facts['arms']), facts['not_proposed']),
                         (build.STATUS, ['B4', 'E1'], []))
        self.assertEqual([item['file'] for item in facts['arms'].values()], ['b4.gguf', 'e1.gguf'])
        self.assertEqual(len(facts['arms']['E1']['rows']), 10)
        for arm, item in facts['arms'].items():
            self.assertTrue(all(item['checks'].values()), (arm, item['checks']))
            self.assertEqual(sha(self.out / item['file']), item['sha256'])
            self.assertGreater(item['bytes_changed'], 0)
        with self.assertRaisesRegex(SystemExit, 'no replay'):
            self.run_main()

    def test_a_failed_check_leaves_no_candidate_file(self):
        self.write(self.swaps, dict(self.bias, proposed=False))
        with mock.patch.object(build, 'plan_arm', side_effect=RuntimeError('boom')):
            with self.assertRaisesRegex(RuntimeError, 'boom'):
                build.build(self.out.name, 1, 'abc')
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), [])

    def test_no_proposal_writes_nothing(self):
        self.write(dict(self.swaps, proposed=False), dict(self.bias, proposed=False))
        self.assertEqual(self.run_main(), 3)
        self.assertFalse(self.out.exists())
        self.write(self.swaps, dict(self.bias, proposed=False))
        self.assertEqual(self.run_main(), 0)
        facts = json.loads((self.out / 'candidate.json').read_bytes())
        self.assertEqual((sorted(facts['arms']), facts['not_proposed']), (['E1'], ['B4']))
        self.write(self.swaps, self.bias, commit='other')
        with self.assertRaisesRegex(SystemExit, 'another commit'):
            self.run_main('another-candidate')


if __name__ == '__main__':
    unittest.main()
