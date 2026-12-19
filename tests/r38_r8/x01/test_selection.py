"""R38-R8 X01: the closing record on toy inputs. Standard library only."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r7', 'scripts/r38_r6_1', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01',
           'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

spec = importlib.util.spec_from_file_location('_r8_x01', str(ROOT / 'scripts/r38_r8/x01/selection.py'))
x01 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(x01)

def records(l01='L01_MODULES_CARRY_ON'):
    return {'D04': {'status': 'D04_NOT_ADMITTED_NO_PASSING_D_SCHEME', 'next_action': 'none'},
            'N02': {'status': 'N02_NOT_RELEASED_NO_RETRIEVAL_GAIN'},
            'L01': {'status': l01, 'candidate': {'modules': ['direct-fixed']}, 'next_action': 'run the screen'},
            'L02': {'status': 'L02_SKIPPED_NO_LAYER_SIGNAL'}}


def handed(node, sha):
    return dict(records()[node], handoff={'candidate_sha256': sha, 'gate': 'R7-GATE-v1', 'status': 'PASS'})


class SelectionTests(unittest.TestCase):
    def test_no_handover_skips_the_selection_and_names_each_upstream(self):
        result = x01.select(records())
        self.assertEqual(result['status'], x01.SKIPPED)
        self.assertEqual(result['candidates'], {})
        self.assertEqual(result['upstream']['D04']['kind'], 'COMPLETE_NEGATIVE')
        self.assertEqual(result['upstream']['N02']['kind'], 'SKIPPED_CONDITION')
        self.assertEqual([item['node'] for item in result['missing_evidence']], ['L01'])
        self.assertEqual(sorted(result['not_negative']), ['L01', 'L02', 'N02'])
        self.assertFalse(result['promotion_eligible'])
        negative = x01.select(records('L01_NO_MODULE_IMPROVES_CAL'))
        self.assertEqual(negative['missing_evidence'], [])
        self.assertEqual(negative['upstream']['L01']['kind'], 'COMPLETE_NEGATIVE')
        experience = x01.experience_record(result, 'a' * 40)
        x01.r8_common.experience(experience)
        self.assertIn('skipped by condition', experience['negative_findings'][0])

    def test_a_handover_needs_its_gate_and_several_need_the_ablation(self):
        one = dict(records(), L01=handed('L01', 'c' * 64))
        passed = x01.select(one)
        self.assertEqual(passed['status'], x01.PASSED)
        self.assertEqual(passed['selected']['candidate_sha256'], 'c' * 64)
        two = dict(one, N02=handed('N02', 'd' * 64))
        self.assertEqual(x01.select(two)['status'], x01.NEEDED)
        with self.assertRaises(ValueError):
            x01.select(dict(records(), L01=dict(records()['L01'], handoff={'candidate_sha256': 'c' * 64})))
        with self.assertRaises(RuntimeError):
            x01.select({'D04': records()['D04']})
        with self.assertRaises(ValueError):
            x01.select(dict(records(), L01={'status': 'L01_SOMETHING_NEW'}))

    def test_the_record_of_a_node_is_its_concluding_artifact_and_the_screen_statuses_are_registered(self):
        with tempfile.TemporaryDirectory() as folder:
            results = Path(folder)
            (results / 'L01').mkdir()
            with self.assertRaises(SystemExit):
                x01.concluding(results, 'L01')
            (results / 'L01' / 'candidate.json').write_text(json.dumps(records()['L01']), encoding='utf-8')
            self.assertEqual(x01.concluding(results, 'L01').name, 'candidate.json')
            (results / 'L01' / 'screen.json').write_text(json.dumps(records('L01_NO_MODULE_CHANGES_GENERATION')['L01']),
                                                         encoding='utf-8')
            self.assertEqual(x01.concluding(results, 'L01').name, 'screen.json')
        closed = x01.select(records('L01_NO_MODULE_CHANGES_GENERATION'))
        self.assertEqual((closed['status'], closed['upstream']['L01']['kind'], closed['missing_evidence'],
                          closed['technical_failures']), (x01.SKIPPED, 'COMPLETE_NEGATIVE', [], []))
        lost = x01.select(records('L01_NO_MODULE_PASSES_SCREEN_MECHANICAL'))
        self.assertEqual((lost['upstream']['L01']['kind'], 'L01' in lost['not_negative']),
                         ('COMPLETE_NEGATIVE', False))
        pending = x01.select(records('L01_MODULES_TO_SEMANTIC_REVIEW'))
        self.assertEqual([item['node'] for item in pending['missing_evidence']], ['L01'])
        failed = x01.select(records('L01_SCREEN_OFF_PAIRING_FAILED'))
        self.assertEqual((failed['status'], failed['technical_failures'], failed['negative']),
                         (x01.SKIPPED, ['L01'], []))
        self.assertIn('L01', failed['not_negative'])
        experience = x01.experience_record(failed, 'a' * 40)
        x01.r8_common.experience(experience)
        self.assertTrue(any('upstream technical failure' in text for text in experience['negative_findings']))

    def test_every_attribute_of_the_module_resolves(self):
        sys.path.insert(0, str(ROOT / 'tests/r38_r8'))
        import test_static_names
        known = {'r8_common': x01.r8_common}
        self.assertEqual(test_static_names.attribute_errors(Path(x01.__file__).read_text(encoding='utf-8'), known), [])


if __name__ == '__main__':
    unittest.main()
