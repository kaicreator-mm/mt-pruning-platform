"""The round-wide helpers of R38-R8: batch names, the lease protocol of R7 and the experience
record of seventeen fields. Torch-free; the V100 paths of the imported R7 modules are never
touched here.
"""
import importlib.util
import sys
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ('scripts/r38_r8', 'scripts/r38_r7', 'scripts/r38_r6_1', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01',
           'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


r8 = load('_r8_common', 'scripts/r38_r8/r8_common.py')


class BatchNameTests(unittest.TestCase):
    def test_every_batch_is_an_r38_r8_identity(self):
        self.assertEqual(r8.batch('A01', 'audit'), 'r38-r8-a01-audit-v1')
        self.assertEqual(r8.batch('B01', 'capture', 3), 'r38-r8-b01-capture-v3')
        # a stage unit that waits for the GPU must avoid the lease pattern ^r[0-9]+-: the lease
        # treats such a unit as an active MT wave and would refuse itself
        self.assertEqual(r8.stage_unit('a01-audit-queue'), 'a01-audit-queue')
        self.assertEqual(r8.stage_unit('r8b01-stage'), 'r8b01-stage')
        for bad in ('r38-r8-a01-audit-v1', 'R8-Stage', '', 'b01 stage', 'same_state'):
            with self.assertRaises(ValueError):
                r8.stage_unit(bad)

    def test_the_lease_names_are_those_of_r7(self):
        self.assertEqual(r8.EOS, 120025)
        self.assertEqual(r8.WIDTH, 2048)
        self.assertEqual(r8.MODEL_SHA256, 'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170')
        self.assertEqual(r8.LAYERS, (3, 8, 15, 31))
        self.assertEqual(r8.DIRECTIONS, ('my-zh', 'zh-my'))
        self.assertEqual(r8.controller.__module__, 'common')
        self.assertEqual(r8.worker_shell.__module__, 'common')

    def test_a_terminal_batch_is_checked_before_it_is_read(self):
        with unittest.mock.patch.object(r8, 'chain', return_value={'status': 'CHAIN_FAILED_NO_REPLAY'}):
            with self.assertRaisesRegex(RuntimeError, 'not a terminal chain'):
                r8.terminal('r38-r8-x-y-v1')


class ExperienceTests(unittest.TestCase):
    RECORD = dict(zip(r8.EXPERIENCE_FIELDS, ['v%d' % i for i in range(18)]))

    def test_the_record_needs_exactly_the_seventeen_fields_and_a_scope(self):
        self.assertEqual(len(r8.EXPERIENCE_FIELDS), 18)
        self.assertEqual(r8.EXPERIENCE_FIELDS[-1], 'scope')
        self.assertEqual(len(set(r8.EXPERIENCE_FIELDS)), 18)
        text = r8.experience(self.RECORD)
        self.assertEqual(text.splitlines()[0], 'experiment_id: "v0"')
        self.assertEqual(text.splitlines()[-1], 'scope: "v17"')

    def test_a_missing_or_empty_field_is_refused(self):
        for change in (lambda d: d.pop('root_cause'), lambda d: d.update(remaining_uncertainty=' '),
                       lambda d: d.update(extra='x'), lambda d: d.update(positive_findings=[]),
                       lambda d: d.update(negative_findings=None)):
            with self.subTest(change=change):
                record = dict(self.RECORD)
                change(record)
                with self.assertRaises(ValueError):
                    r8.experience(record)

    def test_lists_are_written_as_sequences_and_scalars_in_the_flow_form(self):
        record = dict(self.RECORD, positive_findings=['one "quoted"', 'two'], actual_training_updates=0,
                      checkpoint_identity=None)
        text = r8.yaml_document(record)
        self.assertIn('positive_findings:\n  - "one \\"quoted\\""\n  - "two"\n', text)
        self.assertIn('\nactual_training_updates: 0\n', text)
        self.assertIn('\ncheckpoint_identity: null\n', text)

    def test_the_document_round_trips_through_a_yaml_loader(self):
        try:
            import yaml
        except ImportError:
            self.skipTest('PyYAML is not installed')
        record = dict(self.RECORD, negative_findings=['a: b', 'c # d', '1'])
        self.assertEqual(yaml.safe_load(r8.yaml_document(record)), record)


if __name__ == '__main__':
    unittest.main()
