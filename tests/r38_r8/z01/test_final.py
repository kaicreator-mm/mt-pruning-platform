"""R38-R8 Z01: the closing record on a toy results tree. Standard library only."""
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

spec = importlib.util.spec_from_file_location('_r8_z01', str(ROOT / 'scripts/r38_r8/z01/final.py'))
z01 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(z01)

LAST = {'R00': 'R00_BASELINE_LOCKED', 'A01': 'R38_R8_A01_CAPTURE_AUDIT_PASS',
        'A02': 'R38_R8_A02_SPLIT_AND_DIRECTION_WEIGHTS_FIXED', 'A03': 'R38_R8_A03_EVALUATION_PROTOCOL_FROZEN',
        'P01': 'P01_INTERFACE_VERIFIED', 'B01': 'B01_LAYER_MAP_COMPLETE', 'B02': 'B02_NO_DOWNSTREAM_GAIN',
        'D01': 'R38_R8_D01_SHARED_LOW_RANK_MAP_READ', 'D02': 'R38_R8_D02_ROUTING_CONDITIONED_MAP_READ',
        'D03': 'R38_R8_D03_EXPERT_COEFFICIENT_MAP_READ', 'D04': 'D04_NOT_ADMITTED_NO_PASSING_D_SCHEME',
        'N01': 'N01_NO_RETRIEVAL_GAIN', 'N02': 'N02_NOT_RELEASED_NO_RETRIEVAL_GAIN',
        'L01': 'L01_NO_MODULE_CHANGES_GENERATION',
        'L02': 'L02_SKIPPED_NO_LAYER_SIGNAL', 'P02': 'P02_INTERFACE_MEASURED_NO_CANDIDATE_QUALIFIED',
        'X01': 'X01_SKIPPED_NO_QUALIFIED_CANDIDATE', 'Q01': 'Q01_BLOCKED', 'Q02': 'Q02_SKIPPED_NO_CANDIDATE'}
YAML = 'experiment_id: "toy-failure"\nhypothesis: "x"\nscope: "R38_R8_TECHNICAL_FAILURE_NOT_A_NEGATIVE_RESULT"\n'


def tree(folder, l01=None, screen=True):
    """A results tree; `l01` replaces the status of L01, `screen` leaves its screen record out."""
    results = Path(folder) / 'results'
    for node, names in z01.ARTIFACTS.items():
        (results / node).mkdir(parents=True)
        written = [name for name in names if not (node == 'L01' and name == 'screen.json' and not screen)]
        for name in written:
            status = (l01 or LAST[node]) if node == 'L01' else LAST[node]
            status = status if name == written[-1] else None
            (results / node / name).write_text(json.dumps({'status': status, 'code_commit': 'c' * 40,
                                                           'next_action': 'later'}), encoding='utf-8')
    (results / 'B01' / 'experience').mkdir()
    (results / 'B01' / 'experience' / 'x.yaml').write_text(YAML, encoding='utf-8')
    return results


class ClosingTests(unittest.TestCase):
    def test_every_registered_status_has_a_disposition_and_nothing_else_passes(self):
        for status, group in z01.KINDS.items():
            self.assertIn(group, z01.GROUPS)
        self.assertEqual(z01.kind(None, 'fit.json', False), 'COMPLETE')
        self.assertEqual(z01.kind(None, 'selection.json', False), 'COMPLETE')
        with self.assertRaises(ValueError):
            z01.kind(None, 'candidate.json', True)
        self.assertEqual(z01.kind('L01_MODULES_CARRY_ON', 'candidate.json', True), 'MISSING_EVIDENCE')
        self.assertEqual(z01.kind('L01_SCREEN_OFF_PAIRING_FAILED', 'screen.json', True), 'FAILED_TECHNICAL')
        self.assertEqual(z01.kind('L01_MODULES_TO_SEMANTIC_REVIEW', 'screen.json', True), 'MISSING_EVIDENCE')
        with self.assertRaises(ValueError):
            z01.kind('SOMETHING_NEW', 'candidate.json', True)

    def test_the_nodes_are_read_with_hash_status_and_disposition(self):
        with tempfile.TemporaryDirectory() as folder:
            results = tree(folder)
            nodes = z01.read_nodes(results)
            self.assertEqual(sorted(nodes), sorted(z01.ARTIFACTS))
            self.assertEqual([item['artifact'] for item in nodes['L01']['artifacts']], ['candidate.json', 'screen.json'])
            self.assertEqual(nodes['L01']['kind'], 'COMPLETE_NEGATIVE')
            without = z01.read_nodes(tree(tempfile.mkdtemp(), 'L01_MODULES_CARRY_ON', screen=False))
            self.assertEqual(([item['artifact'] for item in without['L01']['artifacts']], without['L01']['kind']),
                             (['candidate.json'], 'MISSING_EVIDENCE'))
            self.assertEqual(nodes['Q01']['kind'], 'BLOCKED')
            self.assertEqual(nodes['D01']['artifacts'][0]['kind'], 'COMPLETE')
            self.assertEqual(len(nodes['D01']['artifacts'][0]['sha256']), 64)
            experiences = z01.read_experiences(results)
            self.assertEqual((experiences[0]['node'], experiences[0]['experiment_id']), ('B01', 'toy-failure'))
            self.assertIn('TECHNICAL_FAILURE', experiences[0]['scope'])
            (results / 'B02' / 'interventions.json').unlink()
            with self.assertRaises(RuntimeError):
                z01.read_nodes(results)

    def test_the_attempts_and_the_record(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, status in (('r38-r8-b01-x-v1', 'CHAIN_FAILED_NO_REPLAY'), ('r38-r8-b01-x-v2', 'CHAIN_TERMINAL'),
                                 ('r38-r8-b01-x-v3', 'CONTROLLER_RESERVED')):
                (root / (name + '.chain_receipt.json')).write_text(json.dumps({
                    'batch': name, 'status': status, 'source_commit': 'c' * 40, 'return_code': 4,
                    'release': {'event': 'release', 'wall_ms': 60000} if status != 'CONTROLLER_RESERVED' else None}),
                    encoding='utf-8')
            attempts = z01.read_attempts(root)
            self.assertEqual([a['status'] for a in attempts],
                             ['CHAIN_FAILED_NO_REPLAY', 'CHAIN_TERMINAL', 'CONTROLLER_RESERVED'])
            self.assertEqual([(a['seconds'], a['released']) for a in attempts],
                             [(60.0, True), (60.0, True), (0.0, False)])
            results = tree(folder)
            nodes = z01.read_nodes(results)
            experiences = z01.read_experiences(results)
            lease = {'lease': None, 'locks_all_free': 1, 'gpu_used_mib': 0}
            retained = {'S0_K64': {'unchanged': True}, 'S1': {'unchanged': True}}
            result = z01.close(nodes, attempts, experiences, lease, {'r38-r8-a': 1024}, retained)
            self.assertIsNone(result['best_candidate'])
            self.assertEqual(result['missing_evidence'], [])
            self.assertIn('L01', result['negative_results'])
            self.assertEqual(result['technical_failures'], ['r38-r8-b01-x-v1', 'r38-r8-b01-x-v3'])
            self.assertEqual(result['failure_records'], ['toy-failure'])
            self.assertEqual(result['technical_blocks'], ['Q01'])
            self.assertEqual(sorted(result['conditional_skips']), ['L02', 'N02', 'Q02', 'X01'])
            self.assertIn('B02', result['negative_results'])
            self.assertTrue(result['lease_released'])
            self.assertTrue(result['retained_unchanged'])
            experience = z01.experience_record(result, 'a' * 40)
            z01.r8_common.experience(experience)
            self.assertIn('technical failures (batch identities): r38-r8-b01-x-v1, r38-r8-b01-x-v3',
                          experience['negative_findings'])
            self.assertIn('failure records, one for every failed batch identity: toy-failure',
                          experience['positive_findings'])
            self.assertIn('the shared lease is free now', experience['resource_usage'])
            held = z01.close(nodes, attempts, experiences, dict(lease, lease={'batch': 'r38-r8-b01-x-v2'},
                                                                locks_all_free=0), {}, {})
            self.assertEqual((held['lease_released'], held['lease_free_now'], held['lease_holder_now']),
                             (False, False, 'r38-r8-b01-x-v2'))
            self.assertIn('the lease is held by a batch of this round: r38-r8-b01-x-v2',
                          z01.experience_record(held, 'a' * 40)['negative_findings'])
            other = z01.close(nodes, attempts, experiences, dict(lease, lease={'batch': 'r39-d01-smoke-v3'},
                                                                locks_all_free=0), {}, {})
            self.assertEqual((other['lease_released'], other['lease_free_now']), (True, False))
            self.assertIn('the shared lease is held now by r39-d01-smoke-v3, not a batch of this round',
                          z01.experience_record(other, 'a' * 40)['resource_usage'])
            unread = z01.close(nodes, attempts, experiences, {}, {}, {})
            self.assertEqual((unread['lease_released'], unread['lease_free_now'], unread['lease_holder_now']),
                             (None, None, None))
            self.assertIn('the lease was not read from the host',
                          z01.experience_record(unread, 'a' * 40)['resource_usage'])
            self.assertIsNone(held['retained_unchanged'])
            negative = z01.read_nodes(tree(tempfile.mkdtemp(), 'L01_NO_MODULE_IMPROVES_CAL', screen=False))
            self.assertEqual(negative['L01']['kind'], 'COMPLETE_NEGATIVE')
            self.assertEqual(z01.read_nodes(tree(tempfile.mkdtemp(), 'L01_MODULES_TO_SEMANTIC_REVIEW'))['L01']['kind'],
                             'MISSING_EVIDENCE')
            self.assertEqual(z01.read_nodes(tree(tempfile.mkdtemp(), 'L01_SCREEN_OFF_PAIRING_FAILED'))['L01']['kind'],
                             'FAILED_TECHNICAL')

    def test_every_attribute_of_the_module_resolves(self):
        sys.path.insert(0, str(ROOT / 'tests/r38_r8'))
        import test_static_names
        known = {'r8_common': z01.r8_common}
        self.assertEqual(test_static_names.attribute_errors(Path(z01.__file__).read_text(encoding='utf-8'), known), [])


if __name__ == '__main__':
    unittest.main()
