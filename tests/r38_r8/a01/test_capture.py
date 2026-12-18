"""R38-R8 A01: the capture reader and its audit on a toy capture.

The toy is built the way R7 found the real one: the retained experts are the K128 originals,
the K64 routing is the K128 routing restricted to them, and the whole difference of the routed
sum is the contribution of the deleted experts. The audit must reproduce a reading computed
from that toy and must refuse a reading that was altered. numpy only; the V100 paths of the
R7 modules are replaced by a temporary directory.
"""
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r7', 'scripts/r38_r7/b01', 'scripts/r38_r7/b02', 'scripts/r38_r6_1'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import r8_common  # noqa: E402


# the reader and the audit are imported under their own names so that the test, the reader and
# the audit share one module object (the audit imports the reader as `capture`)
sys.path.insert(0, str(ROOT / 'scripts/r38_r8/a01'))
import capture  # noqa: E402
import capture_audit as audit  # noqa: E402

assert audit.capture is capture

POSITIONS, WIDTH = 8, 6
MASK = sorted(np.random.default_rng(11).choice(128, 64, replace=False).tolist())


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def toy(folder):
    """A capture directory of one layer with its worker and chain receipts; returns the arrays."""
    rng = np.random.default_rng(7)
    mask, retained = capture.retained_mask(MASK)
    X = rng.normal(size=(POSITIONS, WIDTH)).astype(np.float16)
    Wt = rng.normal(size=(128, WIDTH)).astype(np.float32)
    Pt = (1 / (1 + np.exp(-(X.astype(np.float32) @ Wt.T)))).astype(np.float32)
    arrays = {'X': X, 'Yt': rng.normal(size=(128, POSITIONS, WIDTH)).astype(np.float16),
              'Wt': Wt, 'bt': np.zeros(128, np.float32), 'Pt': Pt, 'Ps': Pt[:, mask].copy(),
              'Ws': Wt[mask].copy(), 'bs': np.zeros(64, np.float32),
              'shared_student': rng.normal(size=(POSITIONS, WIDTH)).astype(np.float16),
              'shared_teacher': rng.normal(size=(POSITIONS, WIDTH)).astype(np.float16)}
    arrays['Ys'] = arrays['Yt'][mask].copy()
    source = Path(folder) / 'r38-r7-b01-same-state-v1'
    source.mkdir()
    files = {}
    for name, array in arrays.items():
        path = source / ('layer-03-%s.npy' % name)
        np.save(path, array)
        files[path.name] = {'sha256': sha256_bytes(path.read_bytes()), 'shape': list(array.shape),
                            'dtype': str(array.dtype)}
    rows = [{'row': sha256_bytes(('row%d' % i).encode()), 'direction': ['my-zh', 'zh-my'][i % 2],
             'pool': 'p%d' % i, 'positions': [2 * i, 2 * i + 1], 'predicts_response': [False, True]}
            for i in range(4)]
    positions_bytes = json.dumps({'per_row': [1, 1], 'rows': rows}, sort_keys=True).encode()
    (source / 'positions.json').write_bytes(positions_bytes)
    mask_path = Path(folder) / 'mask.json'
    mask_path.write_text(json.dumps({'kept': {'3': MASK}}))
    receipt = {'status': 'COMPLETE', 'rows': 4, 'positions': POSITIONS, 'per_row': [1, 1],
               'positions_sha256': sha256_bytes(positions_bytes), 'mask_sha256': sha256_bytes(mask_path.read_bytes()),
               'dataset_sha256': 'd' * 64, 'teacher_sha256': 't' * 64, 'model_sha256': 'a' * 64,
               'layers': {'3': {'positions': POSITIONS, 'mask': MASK, 'files': files,
                                'rebuilt_relative_gap': 0.0006}}}
    (source / 'worker_receipt.json').write_text(json.dumps(receipt, sort_keys=True))
    return source, receipt, arrays, mask_path


class ToyTestCase(unittest.TestCase):
    def setUp(self):
        self.folder = self.enterContext(tempfile.TemporaryDirectory())
        self.source, self.receipt, self.arrays, self.mask_path = toy(self.folder)
        self.chain = {'status': 'CHAIN_TERMINAL', 'source_commit': 'c' * 40, 'worker_receipt_sha256': 'w' * 64}
        for target in (capture.r8_common, r8_common):
            target.terminal = unittest.mock.patch.object(target, 'terminal', return_value=(self.source, self.receipt)).start()
            self.addCleanup(unittest.mock.patch.stopall)
            target.chain = unittest.mock.patch.object(target, 'chain', return_value=self.chain).start()
        patcher = unittest.mock.patch.object(capture, 'MASK', self.mask_path)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = unittest.mock.patch.object(capture, 'MASK_SHA256', sha256_bytes(self.mask_path.read_bytes()))
        patcher.start()
        self.addCleanup(patcher.stop)


class ReaderTests(ToyTestCase):
    def test_the_reader_returns_the_receipt_arrays_and_the_mask(self):
        state = capture.read_layer(3)
        for name, array in self.arrays.items():
            np.testing.assert_array_equal(state['f'][name], array.astype(np.float32))
        np.testing.assert_array_equal(state['mask'], MASK)
        self.assertEqual(int(state['retained'].sum()), 64)
        self.assertEqual(len(state['deleted']), 64)

    def test_a_changed_shard_is_refused(self):
        path = self.source / 'layer-03-Pt.npy'
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(bytes(data))
        with self.assertRaisesRegex(RuntimeError, 'array drift: layer-03-Pt.npy'):
            capture.read_layer(3)

    def test_the_three_reconstructions_agree_and_the_delta_is_the_deleted_contribution(self):
        state = capture.read_layer(3)
        student, target = capture.student(state), capture.target(state)
        for other in (capture.student_routing_original_functions(state), capture.restricted_teacher(state)):
            np.testing.assert_allclose(other, student, rtol=0, atol=1e-6)
        # the routed difference carries the deleted experts and the renormalised weights of the
        # retained ones; it is what the D nodes predict, never only a deleted term
        delta = capture.delta_routed(state)
        np.testing.assert_allclose(delta, target - student, rtol=0, atol=1e-6)
        self.assertGreater(float(np.abs(delta).sum()), 0.0)
        facts = audit.anomalies(state, None)
        self.assertIsInstance(facts['teacher_selection_all_deleted'], int)
        np.testing.assert_array_equal(capture.delta_shared(state),
                                      self.arrays['shared_teacher'].astype(np.float32)
                                      - self.arrays['shared_student'].astype(np.float32))

    def test_the_r7_split_alternates_by_row_hash_inside_a_direction(self):
        meta = capture.positions_meta()
        self.assertEqual(meta['rows'][0]['positions'], [0, 1])
        split, direction, pool, response = capture.r7_split(meta)
        # two rows per direction: the lower row hash is fit, the higher one validation
        self.assertEqual(sorted(split.tolist()), ['fit'] * 4 + ['validation'] * 4)
        for name in ('my-zh', 'zh-my'):
            rows = sorted((r for r in meta['rows'] if r['direction'] == name), key=lambda r: r['row'])
            self.assertEqual([set(split[r['positions']]) for r in rows], [{'fit'}, {'validation'}])
        self.assertEqual(int(response.sum()), 4)
        first = capture.position_sha(meta)
        meta['rows'][0]['positions'][0] = 9
        self.assertNotEqual(capture.position_sha(meta), first)

    def test_the_mask_must_name_sixty_four_distinct_experts(self):
        for bad in (MASK[:-1], MASK[:-1] + [MASK[0]], MASK[:-1] + [128]):
            with self.assertRaises(ValueError):
                capture.retained_mask(bad)

    def test_positions_are_verified_against_the_receipt(self):
        (self.source / 'positions.json').write_bytes(b'{}')
        with self.assertRaisesRegex(RuntimeError, 'positions.json'):
            capture.positions_meta()


class AuditTests(ToyTestCase):
    def setUp(self):
        super().setUp()
        self.reading = Path(self.folder) / 'same-state-v1.json'
        self.reading_of()
        patcher = unittest.mock.patch.object(audit, 'R7_READING', self.reading)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = unittest.mock.patch.object(audit, 'R00_BASELINE', Path(self.folder) / 'absent.json')
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = unittest.mock.patch.object(audit, 'drive_md5', return_value=(6045514304, audit.ARCHIVE_MD5))
        patcher.start()
        self.addCleanup(patcher.stop)
        # the toy has 8 positions in 4 rows and a routed difference of its own
        for name, value in (('EXPECTED_POSITIONS', POSITIONS), ('EXPECTED_PER_ROW', (2,)), ('EXPECTED_ROWS', 4),
                            ('R7_ROUTED_DIFFERENCE_BAND', (0.0, 1.0)), ('EXPECTED_PROMPT_RESPONSE', (1, 1))):
            patcher = unittest.mock.patch.object(capture, 'ROW_POSITIONS', (1, 1))
            patcher.start()
            self.addCleanup(patcher.stop)
            patcher = unittest.mock.patch.object(audit, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def reading_of(self, alter=None):
        """What the R7 reading would have published for the toy, by the audit's own arithmetic."""
        meta = capture.positions_meta()
        select = capture.selections(*capture.r7_split(meta)[:2])
        measured = audit.by_split(capture.read_layer(3), select)
        if alter:
            alter(measured)
        document = {'split_rule': 'rows alternate', 'layers': {'3': {
            'rebuilt_relative_gap': 0.0006, 'by_split': measured}}}
        self.reading.write_text(json.dumps(document))
        return measured

    def test_the_audit_passes_when_the_reading_is_reproduced(self):
        self.reading_of()
        checks = audit.Checks()
        result = audit.audit(checks, capture)
        self.assertEqual(checks.failed(), [], checks.items)
        layer = result['layers']['3']
        self.assertTrue(layer['r7_record']['reproduced'])
        self.assertEqual(layer['retained_expert_worst_relative_difference'], 0.0)
        self.assertEqual(layer['three_way_reconstruction_max_relative_difference'], 0.0)
        # with the retained experts and the routing intact, the routed difference is the share of
        # the teacher output that the deleted experts carry
        state = capture.read_layer(3)
        target = capture.target(state)
        take = capture.selections(*capture.r7_split(capture.positions_meta())[:2])['validation']['both']
        self.assertAlmostEqual(layer['routed_difference_validation_both'], capture.relative_error(
            target, capture.student(state), take), places=12)
        self.assertGreater(layer['routed_difference_validation_both'], 0.0)
        self.assertEqual(layer['usable']['positions'], POSITIONS)
        self.assertEqual(result['shards']['verified'], 11)
        self.assertTrue(result['package']['archive_bound_by_md5'])
        self.assertEqual(result['expert_ids']['layers']['3']['deleted'], 64)

    def test_a_routed_difference_outside_the_r7_band_is_flagged(self):
        with unittest.mock.patch.object(audit, 'R7_ROUTED_DIFFERENCE_BAND', (0.0, 0.1)):
            checks = audit.Checks()
            audit.audit(checks, capture)
        self.assertIn('layer_3_routed_difference', checks.failed())

    def test_a_position_without_a_difference_is_counted_and_skipped_not_divided(self):
        # the real capture holds positions whose teacher and student selections agree: no routed
        # difference there (layer 31, my-zh). They are counted and left out of the alignment
        state = capture.read_layer(3)
        select = capture.selections(*capture.r7_split(capture.positions_meta())[:2])
        zeroed = capture.delta_routed(state)
        zeroed[[0, 1, 4, 5]] = 0.0
        with unittest.mock.patch.object(capture, 'delta_routed', return_value=zeroed):
            measured = audit.shared_and_delta(state, select)
        json.dumps(measured, allow_nan=False)                     # no NaN anywhere
        for name in capture.SPLITS:
            for direction in capture.DIRECTIONS:
                item = measured[name][direction]
                # one whole row per direction was zeroed; it is the fit or the validation row
                self.assertIn(item['positions_without_routed_difference'], (0, 2))
                self.assertEqual(item['positions_alignment_read_on'],
                                 item['positions'] - item['positions_without_routed_difference'])
                if item['positions_alignment_read_on']:
                    self.assertGreaterEqual(abs(item['routed_shared_alignment']), 0.0)
                else:                   # nothing left to read the alignment on
                    self.assertIsNone(item['routed_shared_alignment'])

    def test_an_altered_reading_is_not_reproduced(self):
        self.reading_of(lambda measured: measured['validation']['both'].update(E_student=0.9))
        checks = audit.Checks()
        result = audit.audit(checks, capture)
        self.assertIn('layer_3_reproduces_r7', checks.failed())
        self.assertFalse(result['layers']['3']['r7_record']['reproduced'])

    def test_a_missing_shard_stops_before_any_rebuild(self):
        (self.source / 'layer-03-Yt.npy').unlink()
        checks = audit.Checks()
        result = audit.audit(checks, capture)
        self.assertEqual(result['shards']['missing'], ['layer-03-Yt.npy'])
        self.assertEqual(result['layers'], {})
        self.assertIn('shards', checks.failed())

    def test_an_unbound_archive_is_reported(self):
        with unittest.mock.patch.object(audit, 'drive_md5', return_value=(1, '0' * 32)):
            checks = audit.Checks()
            result = audit.audit(checks, capture)
        self.assertIn('package_md5', checks.failed())
        self.assertFalse(result['package']['archive_bound_by_md5'])

    def test_the_experience_record_names_the_audit(self):
        self.reading_of()
        checks = audit.Checks()
        result = audit.audit(checks, capture)
        result['status'] = audit.STATUS
        record = audit.experience_record(result, 'c' * 40)
        self.assertEqual(tuple(record), r8_common.EXPERIENCE_FIELDS)
        self.assertTrue(all(ord(c) < 128 for c in r8_common.experience(record)))
        self.assertIn('no torch, no GPU, no lease', record['resource_usage'])


if __name__ == '__main__':
    unittest.main()
