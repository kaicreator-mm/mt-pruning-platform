"""R38-R8 P02: the native path per module on the toy receipt of P01. Standard library only."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r7', 'scripts/r38_r6_1', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01',
           'scripts/r38_r4/l02', 'tests/r38_r8/p01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

spec = importlib.util.spec_from_file_location('_r8_p02', str(ROOT / 'scripts/r38_r8/p02/compatibility.py'))
p02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p02)
import test_report  # noqa: E402  the toy receipt of P01

SPEED = {'off': (100.0, 40.0), 'zero': (110.0, 44.0), 'probe:15': (120.0, 48.0), 'probe:16': (130.0, 52.0),
         'probe:15+16': (140.0, 56.0), 'server': (90.0, 35.0)}


def record(failed=()):
    with tempfile.TemporaryDirectory() as folder:
        worker, sidecar = test_report.toy(failed)
        item = p02.runtime.read(test_report.batch(folder, worker, sidecar), worker)
    item['speed'] = {name: {'prefill_ms_mean': prefill, 'prefill_ms_max': prefill + 10,
                            'decode_ms_per_step_mean': decode, 'decode_ms_per_step_max': decode + 1}
                     for name, (prefill, decode) in SPEED.items()}
    item['memory'] = {'server': {'peak_mib': 12000, 'samples': 10, 'buffers_mib': {'CUDA0 model': 11300.0}},
                      'sidecar': {'peak_mib': 12300, 'samples': 20, 'buffers_mib': {'CUDA0 model': 11300.0}}}
    item.update(batch='r38-r8-p01-runtime-v1', code_commit='c' * 40)
    return item


class CompatibilityTests(unittest.TestCase):
    def test_every_hooked_pass_is_read_with_control_difference_and_cost(self):
        result = p02.read(record())
        self.assertEqual(result['status'], p02.MEASURED)
        self.assertFalse(result['qualification_granted'])
        self.assertEqual(sorted(result['modules']), ['probe:15', 'probe:15+16', 'probe:16', 'zero'])
        additive = result['modules']['probe:15']
        self.assertAlmostEqual(additive['speed']['decode_over_off'], 1.2)
        self.assertAlmostEqual(additive['speed']['decode_over_server'], 48.0 / 35.0)
        self.assertAlmostEqual(additive['speed']['prefill_over_off'], 1.2)
        self.assertEqual(additive['same_prefix']['r0']['logit_change_max'], 2.0)
        self.assertEqual(additive['first_divergence']['r0'], 3)
        self.assertEqual(additive['covered']['logical_kv_slot'], 'NOT_IMPLEMENTED')
        self.assertEqual(additive['covered']['prefill'], 'COVERED')
        self.assertIn('NOT_GRANTED', additive['qualification'])
        self.assertIn('token-exact', additive['native_control'])
        self.assertEqual(result['modules']['zero']['kind'], 'zero')
        self.assertEqual(result['modules']['zero']['same_prefix']['r1']['logits_bitwise'], True)
        experience = p02.experience_record(result, record(), 'a' * 40)
        p02.r8_common.experience(experience)
        self.assertTrue(any('probe:15: prefill 1.20 times and decode 1.20 times' in text
                            for text in experience['positive_findings']))
        self.assertIn('K64 mmmmmmmmmmmmmmmm', experience['model_identity'])

    def test_a_failed_interface_blocks_the_reading_and_grants_nothing(self):
        result = p02.read(record(('off_equals_server',)))
        self.assertEqual(result['status'], p02.BLOCKED)
        self.assertEqual(result['modules'], {})
        self.assertIn('NOT_ESTABLISHED', result['native_control']['off_equals_server'] and
                      p02.modules(record(('off_equals_server',)))['probe:15']['native_control'])
        experience = p02.experience_record(result, record(('off_equals_server',)), 'a' * 40)
        p02.r8_common.experience(experience)
        self.assertIn('did not pass its own checks', experience['root_cause'])

    def test_the_aspects_name_what_was_not_done(self):
        self.assertIn('not implemented', p02.ASPECT_TEXT['logical_kv_slot'])
        self.assertEqual(tuple(p02.covered(record(), True)), p02.ASPECTS)

    def test_every_attribute_of_the_p02_modules_resolves(self):
        import test_static_names
        known = {'r8_common': p02.r8_common, 'runtime': p02.runtime}
        self.assertEqual(test_static_names.attribute_errors(Path(p02.__file__).read_text(encoding='utf-8'), known), [])


if __name__ == '__main__':
    unittest.main()
