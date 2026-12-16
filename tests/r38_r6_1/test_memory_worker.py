"""The N01/N02 worker's torch-free identities and matched-arm configuration."""
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
for _p in ('scripts/r38_r6_1', 'scripts/r38_r6/f01', 'scripts/r38_r6/b01',
           'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import memory_worker


def row(key, direction='zh-my', screen=True, start=50):
    return {'token_record_sha256': key, 'direction': direction, 'source_span': (2, 5),
            'screen': screen, 'start': start, 'group': key}


class WorkerTests(unittest.TestCase):
    def test_controller_import_has_no_torch(self):
        self.assertNotIn('torch', sys.modules)
        code = ('import sys; sys.path.insert(0, sys.argv[1]); import memory_worker;'
                ' print("torch" in sys.modules, memory_worker.HOLDER)')
        done = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(ROOT / 'scripts/r38_r6_1')],
                              capture_output=True, text=True, cwd=str(ROOT))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.split(), ['False', 'mt-r38r6-b01-local'])

    def test_batch_identities(self):
        self.assertEqual(memory_worker.resolve_batch(SimpleNamespace(phase='check', version=2, experiment='n01')),
                         'r38-r6-1-memory-check-v2')
        self.assertEqual(memory_worker.resolve_batch(
            SimpleNamespace(phase='check', version=2, experiment='n03', check_scope='off')),
            'r38-r6-1-memory-off-check-v2')
        for experiment in ('n01', 'n02', 'n03'):
            self.assertEqual(memory_worker.resolve_batch(
                SimpleNamespace(phase='generate', version=1, experiment=experiment)),
                'r38-r6-1-%s-generate-v1' % experiment)
        self.assertEqual(memory_worker.CHECK_STEPS, 24)
        self.assertLessEqual(175, 180)

    def test_n01_is_the_two_by_two_transfer_design(self):
        expected = {'N0': (False, None), 'N1': (True, None), 'N2': (False, 'prompt'), 'N3': (True, 'prompt')}
        self.assertEqual({arm: memory_worker.arm_config(arm, 'n01') for arm in memory_worker.N01_ARMS}, expected)
        with self.assertRaises(ValueError):
            memory_worker.arm_config('N4', 'n01')

    def test_n02_arm_mapping_and_decisions(self):
        self.assertEqual(memory_worker.arm_config('N0', 'n02'), (True, None))
        self.assertEqual(memory_worker.arm_config('N1', 'n03'), (True, 'lexical_hint'))
        for arm, memory in zip(memory_worker.N02_ARMS[1:], ('prompt', 'source', 'direction', 'confidence')):
            self.assertEqual(memory_worker.arm_config(arm, 'n02'), (True, memory))
        rows = [row('a', 'zh-my'), row('b', 'my-zh')]
        features = {'a': {'source_tokens': 4, 'source_ngram_coverage': 1.0, 'retrieval_confidence': 1.0,
                          'longest_match': 3, 'support_ge2_positions': 2, 'ambiguity': 0.0},
                    'b': {'source_tokens': 4, 'source_ngram_coverage': 0.0, 'retrieval_confidence': 0.0,
                          'longest_match': 0, 'support_ge2_positions': 0, 'ambiguity': 0.0}}
        off = memory_worker.decisions(rows, features, None, 'n02')
        self.assertFalse(off['a']['enabled'])
        prompt = memory_worker.decisions(rows, features, 'prompt', 'n02')
        self.assertTrue(prompt['a']['enabled'] and prompt['b']['enabled'])
        direction = memory_worker.decisions(rows, features, 'direction', 'n02')
        self.assertTrue(direction['a']['enabled'])
        self.assertFalse(direction['b']['enabled'])
        confidence = memory_worker.decisions(rows, features, 'confidence', 'n02')
        self.assertTrue(confidence['a']['enabled'])
        self.assertEqual(confidence['b']['reason'], 'direction_gate_my_zh_research_off')

    def test_check_rows_cover_short_and_long_prompts_per_direction(self):
        rows = [row('a', 'my-zh', start=10), row('b', 'my-zh', start=100),
                row('c', 'zh-my', start=20), row('d', 'zh-my', start=80)]
        chosen = memory_worker.check_rows(rows)
        self.assertEqual([(r['direction'], r['start']) for r in chosen],
                         [('my-zh', 10), ('my-zh', 100), ('zh-my', 20), ('zh-my', 80)])
        self.assertTrue(all(r['generation_cap'] == memory_worker.CHECK_STEPS for r in chosen))
        self.assertEqual(rows[0]['generation_cap'] if 'generation_cap' in rows[0] else None, None)

    def test_off_scope_is_ordinary_decoder_only(self):
        zero, recovered = object(), object()
        off = memory_worker.check_configurations('off', zero, recovered)
        full = memory_worker.check_configurations('full', zero, recovered)
        self.assertEqual([c[0] for c in off], ['off_base', 'zero_adapter', 'off_recovered'])
        self.assertEqual(len(full), 7)
        self.assertEqual(memory_worker.check_status('off', True), 'MEMORY_OFF_KV_CHECK_PASS')
        self.assertEqual(memory_worker.check_status('off', False), 'MEMORY_OFF_KV_CHECK_FAILED')
        self.assertEqual(memory_worker.check_status('full', True), 'MEMORY_KV_CHECK_PASS')
        names = [c[0] for c in off]
        reports = [{'configuration': name, 'status': 'KV_CACHE_TOKEN_IDENTICAL_ON_PANEL'}
                   for name in names for _ in range(4)]
        report = {'check_scope': 'off', 'zero_adapter_equals_base': True,
                  'configurations': names, 'reports': reports}
        self.assertTrue(memory_worker.off_report_pass(report))
        self.assertFalse(memory_worker.off_report_pass(dict(report, check_scope='full')))
        self.assertFalse(memory_worker.off_report_pass(dict(report, zero_adapter_equals_base=False)))
        failed = dict(report, reports=[dict(reports[0], status='KV_CACHE_DIVERGENCE_DO_NOT_USE')] + reports[1:])
        self.assertFalse(memory_worker.off_report_pass(failed))
        source = dict(report, configurations=names + ['source_base'],
                      reports=reports + [{'configuration': 'source_base',
                                          'status': 'KV_CACHE_DIVERGENCE_DO_NOT_USE'}])
        self.assertFalse(memory_worker.off_report_pass(source))

    def test_generation_summary_has_no_text(self):
        records = [{'generated_tokens': 4, 'elapsed_seconds': 2.0, 'eos': True, 'capped': False,
                    'chrfpp': 20.0, 'digit_multiset_diff': 0,
                    'decoder_stats': {'memory_residual_positions': 3}},
                   {'generated_tokens': 6, 'elapsed_seconds': 4.0, 'eos': False, 'capped': True,
                    'chrfpp': 10.0, 'digit_multiset_diff': 1, 'decoder_stats': None}]
        summary = memory_worker.summarize_generation(records)
        self.assertEqual((summary['rows'], summary['eos'], summary['capped']), (2, 1, 1))
        self.assertEqual((summary['digit_errors'], summary['memory_positions']), (1, 3))
        self.assertAlmostEqual(summary['generation_tokens_per_second'], 10 / 6)
        self.assertNotIn('hypothesis', summary)


if __name__ == '__main__':
    unittest.main()
