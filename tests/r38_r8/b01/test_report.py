"""R38-R8 B01: the layer map report on a toy receipt. Standard library only."""
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r8/b01', 'scripts/r38_r8/a01', 'scripts/r38_r7', 'scripts/r38_r7/a01',
           'scripts/r38_r7/a03', 'scripts/r38_r7/b02', 'scripts/r38_r7/b01', 'scripts/r38_r6_1', 'scripts/r38_r6/b01',
           'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

spec = importlib.util.spec_from_file_location('_r8_b01_report', str(ROOT / 'scripts/r38_r8/b01/report.py'))
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)

CLASSES = report.CLASSES + ('all',)


def cell(error):
    return {'positions': 2, 'deleted_mass': 0.1, 'selection_overlap': 0.5,
            **{'E_' + arm: error * rank for rank, arm in enumerate(report.ARMS, 1)},
            'shared_relative_difference': 0.2, 'full_delta_relative': error,
            'shared_share_of_full_delta_squared': 0.1, 'positions_without_routed_difference': 0}


def layer(error, pairs=None):
    """One measured layer of a toy receipt: the later response positions carry `error`."""
    measured = {s: {d: {c: dict(cell(error if c == 'later_response' else error / 2), positions=2)
                        for c in CLASSES} for d in report.DIRECTIONS} for s in ('fit', 'validation', 'all')}
    return {'positions': 8, 'mask': list(range(64)), 'measured': measured, 'rebuilt_relative_gap': 0.0,
            'pairs': pairs or {'file': 'layer-01-pairs.npz', 'sha256': '0' * 64, 'bytes': 3}, 'seconds': 1.0}


def toy_rows():
    return {'1': report.layer_facts(layer(0.3)), '2': report.layer_facts(layer(0.6)),
            '3': {'measured': False, 'positions': 8, 'reason': 'the retained-expert mask has no entry'}}


class ReportTests(unittest.TestCase):
    def test_one_layer_keeps_every_class_and_the_r7_splits(self):
        facts = report.layer_facts(layer(0.4))
        self.assertEqual(sorted(facts['by_direction']), list(report.DIRECTIONS))
        self.assertEqual(sorted(facts['by_direction']['my-zh']), sorted(report.CLASSES))
        self.assertEqual(facts['by_direction']['zh-my']['later_response']['E_student'], 0.4)
        self.assertEqual(facts['by_direction']['zh-my']['first_response']['E_student'], 0.2)
        self.assertAlmostEqual(facts['by_direction']['zh-my']['later_response']['E_teacher_routing_retained'], 1.2)
        self.assertEqual(sorted(facts['r7_splits']), ['fit', 'validation'])
        self.assertEqual((facts['positions'], facts['mask'], len(facts['pairs'])), (8, 64, 3))

    def test_the_summary_ranks_the_layers_and_keeps_the_unmeasured(self):
        overview = report.summary(toy_rows())
        self.assertEqual((overview['measured_layers'], overview['unmeasured_layers']), ([1, 2], [3]))
        for d in report.DIRECTIONS:
            o = overview['by_direction'][d]
            self.assertEqual(o['largest_later_response_layers'], [2, 1])
            self.assertEqual((o['E_student_later_response']['min'], o['E_student_later_response']['max']), (0.3, 0.6))
            self.assertAlmostEqual(o['E_student_later_response']['median'], 0.45)
            self.assertEqual(o['layers_where_later_exceeds_first'], 2)
            self.assertEqual(o['positions_without_routed_difference_later_response'], [0, 4])
        self.assertEqual(overview['shortlist'], [2, 1])

    def test_the_identity_checks(self):
        receipt = {'status': 'LAYER_MAP_COMPLETE', 'model_sha256': report.r8_common.MODEL_SHA256,
                   'teacher_sha256': report.layer_map.r7.TEACHER_SHA256, 'mask_sha256': report.layer_map.r7.MASK_SHA256,
                   'positions': 2048, 'rows': 256, 'moe_layers': list(range(report.EXPECTED_MOE)),
                   'unmeasured_layers': [], 'reuse_of_the_captured_layers': {'3': 0.0}, 'reuse_tolerance': 1e-4,
                   'layers': {'%d' % n: layer(0.1, {'file': 'layer-%02d-pairs.npz' % n, 'sha256': h, 'bytes': 3})
                              for n, h in enumerate([hashlib.sha256(b'abc').hexdigest()] * report.EXPECTED_MOE)}}
        with tempfile.TemporaryDirectory() as folder:
            for n in range(report.EXPECTED_MOE):
                (Path(folder) / ('layer-%02d-pairs.npz' % n)).write_bytes(b'abc')
            self.assertEqual([c['name'] for c in report.checks(receipt, Path(folder)) if not c['ok']],
                             ['captured_layers_reused'], 'the toy reuses one captured layer only')
            (Path(folder) / 'layer-05-pairs.npz').write_bytes(b'xyz')
            receipt['unmeasured_layers'] = [46]
            self.assertEqual([c['name'] for c in report.checks(receipt, Path(folder)) if not c['ok']],
                             ['every_moe_layer', 'captured_layers_reused', 'pair_files'])

    def test_the_findings_name_the_numbers(self):
        rows = toy_rows()
        record = {'summary': report.summary(rows), 'positions': 2048, 'unmeasured_layers': [3]}
        record.update(report.findings(record))
        self.assertIn('runs from 0.300 to 0.600', record['positive_findings'][1])
        self.assertIn('[3]', record['negative_findings'][-1])
        self.assertIn('[2, 1]', record['next_action'])
        text = report.experience_record(dict(record, checks_failed=[], batch='b', worker={'seconds': 9},
                                             model_sha256='m' * 64, mask_sha256='k' * 64, teacher_sha256='t' * 64,
                                             positions_sha256='p' * 64), 'c' * 7)
        self.assertEqual(len(text), 18)
        document = report.r8_common.experience(text)
        self.assertEqual([line.split(':')[0] for line in document.splitlines() if not line.startswith('  ')],
                         list(report.r8_common.EXPERIENCE_FIELDS), 'every field passes the 17-field check')


if __name__ == '__main__':
    unittest.main()
