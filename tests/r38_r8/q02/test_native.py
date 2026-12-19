"""R38-R8 Q02: the closing record on toy inputs. Standard library only."""
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r7', 'scripts/r38_r6_1', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01',
           'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

spec = importlib.util.spec_from_file_location('_r8_q02', str(ROOT / 'scripts/r38_r8/q02/native.py'))
q02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q02)

INDEPENDENT = {'status': 'Q01_BLOCKED', 'reason': 'candidate_passed_on_by_x01 is missing; independent_set_sealed is missing',
               'verdict': {'beats_S0': 'NOT_MEASURED'}}
COMPATIBILITY = {'status': 'P02_INTERFACE_MEASURED_NO_CANDIDATE_QUALIFIED', 'qualification_granted': False,
                 'modules': {'probe:15': {}, 'zero': {}}}
BASELINE = {'evaluation_gates': {'Q02': {'delivery_bytes_max': 11294002976, 'physical_experts_per_layer_max': 64,
                                         'prompt_processing_ratio_to_fusion_max': 1.1,
                                         'throughput_ratio_to_fusion_min': 0.95, 'vram_max_gib': 16, 'rule': 'same machine'}}}


class NativeTests(unittest.TestCase):
    def test_no_candidate_skips_the_measurement_and_leaves_every_gate_unevaluated(self):
        result = q02.decide(INDEPENDENT, COMPATIBILITY, BASELINE)
        self.assertEqual(result['status'], q02.SKIPPED)
        self.assertEqual(result['blocked_upstream'], 'Q01: ' + INDEPENDENT['reason'])
        self.assertIn('hash locked', result['recovery_condition'])
        self.assertEqual(sorted(result['gates']), ['generation_throughput_over_fusion', 'native_quality_both_directions',
                                                   'physical_experts_per_layer', 'prompt_processing_over_fusion',
                                                   'reloadability', 'rule', 'total_bytes', 'vram'])
        self.assertFalse(any(item.get('evaluated') for item in result['gates'].values() if isinstance(item, dict)))
        self.assertEqual(result['gates']['vram']['max_gib'], 16)
        self.assertFalse(result['p02_qualification_granted'])
        experience = q02.experience_record(result, 'a' * 40)
        q02.r8_common.experience(experience)
        self.assertIn('SKIPPED', experience['negative_findings'][0])

    def test_a_measured_candidate_is_needed(self):
        present = dict(INDEPENDENT, status='Q01_CANDIDATE_AND_SET_PRESENT')
        self.assertEqual(q02.decide(present, COMPATIBILITY, BASELINE)['status'], q02.SKIPPED)
        passed = dict(present, verdict={'beats_S0': True})
        self.assertEqual(q02.decide(passed, COMPATIBILITY, BASELINE)['status'], q02.READY)

    def test_every_attribute_of_the_module_resolves(self):
        sys.path.insert(0, str(ROOT / 'tests/r38_r8'))
        import test_static_names
        known = {'r8_common': q02.r8_common}
        self.assertEqual(test_static_names.attribute_errors(Path(q02.__file__).read_text(encoding='utf-8'), known), [])


if __name__ == '__main__':
    unittest.main()
