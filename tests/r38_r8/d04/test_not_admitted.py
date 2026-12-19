"""R38-R8 D04: the admission record on toy offline results. Standard library only."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / 'scripts/r38_r8') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts/r38_r8'))

import r8_common  # noqa: E402

spec = importlib.util.spec_from_file_location('_r8_d04_admission', str(ROOT / 'scripts/r38_r8/d04/not_admitted.py'))
admission = importlib.util.module_from_spec(spec)
spec.loader.exec_module(admission)


def write(folder, passing):
    """Three offline results whose verdicts are FAILS except for the (node, layer) pairs in `passing`."""
    for node in admission.NODES:
        layers = [{'layer': layer, 'verdict': {'layer': 'GENERALIZES' if (node, layer) in passing else 'FAILS'}}
                  for layer in (3, 8, 15, 31)]
        (Path(folder) / node).mkdir()
        (Path(folder) / node / 'proxy.json').write_text(json.dumps({
            'status': 'READ', 'generalizes': [layer['layer'] for layer in layers
                                              if layer['verdict']['layer'] == 'GENERALIZES'],
            'code_commit': 'c' * 40, 'splits_sha256': 's' * 64, 'layers': layers}), encoding='utf-8')


class AdmissionTests(unittest.TestCase):
    def test_no_passing_scheme_admits_no_candidate(self):
        with tempfile.TemporaryDirectory() as folder:
            write(folder, ())
            record = admission.admit(folder)
            self.assertEqual((record['status'], record['candidate']), (admission.NOT_ADMITTED, None))
            self.assertEqual(sorted(record['nodes']), ['D01', 'D02', 'D03'])
            self.assertEqual(record['nodes']['D02']['verdicts'], {'3': 'FAILS', '8': 'FAILS', '15': 'FAILS', '31': 'FAILS'})
            self.assertIn('empty', record['reason'])

    def test_a_passing_scheme_admits_its_first_layer(self):
        with tempfile.TemporaryDirectory() as folder:
            write(folder, (('D02', 15), ('D03', 8)))
            record = admission.admit(folder)
            self.assertEqual(record['status'], admission.ADMITTED)
            self.assertEqual((record['candidate']['node'], record['candidate']['layer']), ('D02', 15))
            self.assertEqual(record['nodes']['D03']['generalizes'], [8])

    def test_a_result_without_verdicts_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            write(folder, ())
            (Path(folder) / 'D01/proxy.json').write_text(json.dumps({'status': 'READ'}), encoding='utf-8')
            with self.assertRaises(RuntimeError):
                admission.admit(folder)

    def test_the_experience_record_holds_the_seventeen_fields(self):
        record = {'checks_failed': [], 'splits_sha256': 's' * 64, 'positive_findings': ['a'], 'negative_findings': ['b'],
                  'root_cause': 'not a failure', 'next_action': 'n'}
        text = r8_common.experience(admission.experience_record(record, 'c' * 40))
        self.assertIn('R38_R8_ADMISSION_RECORD_NOT_A_QUALITY_RESULT', text)


if __name__ == '__main__':
    unittest.main()
