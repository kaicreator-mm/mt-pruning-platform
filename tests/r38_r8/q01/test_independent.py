"""R38-R8 Q01: the closing record on toy inputs. Standard library only."""
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r7', 'scripts/r38_r6_1', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01',
           'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

spec = importlib.util.spec_from_file_location('_r8_q01', str(ROOT / 'scripts/r38_r8/q01/independent.py'))
q01 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q01)

SELECTION = {'status': 'X01_SKIPPED_NO_QUALIFIED_CANDIDATE', 'reason': 'no candidate', 'selected': None}
BASELINE = {'branch_assets': {'Q': [{'asset': 'an independent research set for Q01', 'state': 'NOT_SEALED_AT_R00'},
                                    {'asset': 'native runtimes', 'state': 'PRESENT'}]}}
EVALUATION = {'independent_set': {'status': 'NOT_SEALED_AT_A03', 'requirement': ['sealed before use'],
                                  'prohibited_sources': ['holdout rows'], 'candidate_pool': {'rows': 156}}}


class IndependentTests(unittest.TestCase):
    def test_a_missing_candidate_and_an_unsealed_set_block_the_node(self):
        result = q01.decide(SELECTION, BASELINE, EVALUATION)
        self.assertEqual(result['status'], q01.BLOCKED)
        self.assertEqual(result['missing'], ['candidate_passed_on_by_x01', 'independent_set_sealed'])
        self.assertEqual(result['blocked_upstream'], ['candidate_passed_on_by_x01'])
        self.assertEqual(result['technical_block'], ['independent_set_sealed'])
        self.assertEqual(result['verdict']['beats_S0'], 'NOT_MEASURED')
        self.assertIn('development gate R7-GATE-v1', result['recovery_condition']['candidate_passed_on_by_x01'])
        experience = q01.experience_record(result, 'a' * 40)
        q01.r8_common.experience(experience)
        self.assertIn('BLOCKED', experience['scope'])

    def test_the_node_is_ready_only_with_a_candidate_and_a_sealed_set(self):
        sealed = {'independent_set': dict(EVALUATION['independent_set'], status='SEALED')}
        base = {'branch_assets': {'Q': [{'asset': 'an independent research set for Q01', 'state': 'SEALED_V1'}]}}
        still = q01.decide(SELECTION, base, sealed)
        self.assertEqual(still['missing'], ['candidate_passed_on_by_x01'])
        self.assertEqual(still['technical_block'], [])
        passed = {'status': 'X01_CANDIDATE_PASSED_ON', 'reason': 'one', 'selected': {'candidate_sha256': 'c' * 64}}
        self.assertEqual(q01.decide(passed, base, sealed)['status'], q01.READY)
        ready = q01.decide(passed, base, sealed)
        experience = q01.experience_record(ready, 'a' * 40)
        q01.r8_common.experience(experience)

    def test_every_attribute_of_the_module_resolves(self):
        sys.path.insert(0, str(ROOT / 'tests/r38_r8'))
        import test_static_names
        known = {'r8_common': q01.r8_common}
        self.assertEqual(test_static_names.attribute_errors(Path(q01.__file__).read_text(encoding='utf-8'), known), [])


if __name__ == '__main__':
    unittest.main()
