"""The A02 localization worker's torch-free address audit and identities."""
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r7/a02', 'scripts/r38_r6_1', 'scripts/r38_r6/f01', 'scripts/r38_r6/b01',
           'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import localize_worker
import memory_policy


def row(key='a', direction='my-zh'):
    return {'token_record_sha256': key, 'direction': direction, 'group': key,
            'ids': list(range(100, 140)), 'response_ids': list(range(500, 530)),
            'source_span': (10, 22), 'start': 40}


class AddressAuditTests(unittest.TestCase):
    def test_one_pass_and_one_token_addresses_agree(self):
        for mode in ('prompt', 'source'):
            whole, stepwise = localize_worker.continuation_addresses(
                mode, row()['ids'], (10, 22), row()['response_ids'])
            self.assertEqual(whole, stepwise)
            self.assertEqual(len(whole), 30)

    def test_source_segment_starts_fresh_and_prompt_segment_does_not(self):
        audit = localize_worker.audit_row(row())
        self.assertEqual(audit['source_positions'], 12)
        self.assertEqual(audit['continuation_tokens'], localize_worker.AUDIT_CONTINUATION)
        self.assertTrue(audit['source']['first_key_equals_fresh_segment'])
        self.assertFalse(audit['prompt']['first_key_equals_fresh_segment'])
        self.assertEqual(audit['source']['mismatches'], 0)
        self.assertEqual(audit['prompt']['mismatches'], 0)

    def test_summary_counts_real_mismatches(self):
        audits = [localize_worker.audit_row(row('a')), localize_worker.audit_row(row('b'))]
        summary = localize_worker.summarize_audit(audits)
        self.assertEqual(summary['rows'], 2)
        self.assertEqual(summary['address_mismatches'], {'prompt': 0, 'source': 0})
        self.assertEqual(summary['source_first_key_isolated_rows'], 2)
        self.assertEqual(summary['prompt_first_key_isolated_rows'], 0)
        self.assertEqual(summary['continuation_tokens'], 2 * localize_worker.AUDIT_CONTINUATION)
        audits[0]['source']['mismatches'] = 3
        self.assertEqual(localize_worker.summarize_audit(audits)['address_mismatches']['source'], 3)

    def test_first_source_key_does_not_retrieve_through_the_wrapper(self):
        prompt, span = row()['ids'], (10, 22)
        _, history = memory_policy.source_addresses(prompt, span, ())
        first, _ = memory_policy.addresses([7], [memory_policy.SEGMENTS['target']], history)
        fresh, _ = memory_policy.addresses([7], [memory_policy.SEGMENTS['target']])
        self.assertEqual(first, fresh)


class IdentityTests(unittest.TestCase):
    def test_controller_import_has_no_torch(self):
        # Only the subprocess check is authoritative: another test may import torch first.
        code = ('import sys; sys.path.insert(0, sys.argv[1]); import localize_worker;'
                ' print("torch" in sys.modules, localize_worker.LABEL)')
        done = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(ROOT / 'scripts/r38_r7/a02')],
                              capture_output=True, text=True, cwd=str(ROOT))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.split(), ['False', 'MT_PRUNING_R38_R7_A02_LOCALIZE'])

    def test_batch_identity(self):
        batch = localize_worker.resolve_batch(SimpleNamespace(version=1))
        self.assertEqual(batch, 'r38-r7-a02-localize-v1')
        self.assertEqual(localize_worker.LOCALIZE_BATCH % 2, 'r38-r7-a02-localize-v2')

    def test_memory_arms_match_the_r61_check(self):
        self.assertEqual([c[0] for c in localize_worker.CONFIGURATIONS],
                         ['off_base', 'off_recovered', 'source_base', 'source_recovered', 'prompt_base'])
        self.assertEqual([c[2] for c in localize_worker.CONFIGURATIONS],
                         [None, None, 'source', 'source', 'prompt'])
        self.assertEqual(localize_worker.MAX_STEPS, 16)
        self.assertEqual(localize_worker.CANDIDATES[0], ('default', False, False))


if __name__ == '__main__':
    unittest.main()
