"""R38-R8 P01: the reading of the runtime batch on a toy receipt. Standard library only."""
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

spec = importlib.util.spec_from_file_location('_r8_p01_report', str(ROOT / 'scripts/r38_r8/p01/runtime_report.py'))
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)

IDENTICAL = 'KV_CACHE_TOKEN_IDENTICAL_ON_PANEL'
PASSES = ('off', 'zero', 'probe:15', 'probe:16', 'probe:15+16')
HOOK = {'calls': 15, 'prefill_calls': 8, 'decode_calls': 7, 'prefill_tokens': 84, 'decode_tokens': 7,
        'applied': 91, 'applied_calls': 15, 'readback_failures': 0, 'guarded': 0, 'rel_min': 0.01, 'rel_max': 0.1}


def toy(failed=(), argmax_equal=True):
    """The worker receipt of a batch and the receipt of its sidecar. The analysis rows of the
    worker receipt carry no fresh pass and no token id: those stay in the sidecar's receipt."""
    rows = [{'name': 'r%d' % n, 'panel': 'DEV_KNOWLEDGE', 'direction': 'my-zh', 'group': 'g', 'start': 100 + n,
             'generation_cap': 64, 'token_record_sha256': 't%d' % n} for n in range(4)]
    repeat = {'name': 'r0', 'repeat_of': 'r0', 'finish': 'length', 'steps': 64, 'ids_equal': True,
              'logits': {'bitwise': True, 'max_abs': 0.0}}
    passes = []
    for name in PASSES:
        hooked, zero = name != 'off', name == 'zero'
        gap = 2.0 if hooked and not zero else 0.0
        against = {} if name == 'off' else dict(
            {'_all': {'logits': {'bitwise': not gap, 'max_abs': gap}, 'norm': None}},
            **{'r%d' % n: {'logits': {'bitwise': not gap, 'max_abs': gap}, 'ids_equal': True,
                           'norm': {'bitwise': False, 'max_abs': gap} if gap else None} for n in range(4)})
        passes.append({
            'name': name, 'hooked': hooked, 'zero': zero, 'layers': [] if name in ('off', 'zero') else [15],
            'cache': IDENTICAL, 'seconds': 3.0, 'against_off': against,
            'hook': dict(HOOK, applied=91 if hooked else 0),
            'rows': [{'name': 'r%d' % n, 'decode_ms': 640.0, 'decode_ms_per_step': 10.0, 'finish': 'length',
                      'steps': 64, 'prompt_ms': 20.0, 'prompt_tokens': 100 + n, 'ids_sha256': 'i%d%d' % (n, len(name)),
                      'first_divergence': 3 if (gap and n == 0) else None} for n in range(4)] + [dict(repeat)]})
    checks = {
        'off_equals_server': {'ok': 'off_equals_server' not in failed,
                              'rows': {'r%d' % n: failed != ('off_equals_server',) for n in range(4)}},
        'zero_equals_off': {'ok': True, 'kept_rows_bitwise': {'r0': True},
                            'logits': {'bitwise': True, 'max_abs': 0.0}},
        'request_reset': {'ok': True, 'repeats': 5, 'failed': []},
        'hook_calls': {'ok': True, 'passes': {'zero': {'mismatches': {}}, 'probe:15': {'mismatches': {}}}},
        'hook_write': {'ok': True, 'readback_failures': 0, 'guarded': 0},
        'probe_reaches_logits_and_terminal_norm': {'ok': True},
        'module_arithmetic': {'ok': True, 'traces': [{'gaps': {'c': 1e-6, 'out': 3e-8}},
                                                     {'gaps': {'c': 7e-6, 'out': 1e-7}}]},
        'cache_statuses_accepted': {'ok': True, 'statuses': {name: IDENTICAL for name in PASSES},
                                    'worse_than_off': []}}
    analysis = {'status': report.VERIFIED if not failed else report.FAILED, 'checks': checks,
                'checks_failed': list(failed), 'passes': passes,
                'logits_sha256': {'off': {'r0': {'0': {'sha256': 'a', 'bytes': 483328}}}}}
    build = {'source': {'sha256': 's' * 64}, 'program': {'sha256': 'p' * 64}, 'compile_log_sha256': 'l' * 64}
    identity = {'model_sha256': 'm' * 64, 'model_bytes': 11294002976, 'binary_sha256': 'b' * 64,
                'runtime_sha256': {'libllama.so.1.1.0': 'r' * 64}, 'protocol_sha256': None}
    server = {'rows': {'r%d' % n: {'finish': 'length', 'ids_sha256': 'i%d' % n, 'request_sha256': 'q',
                                    'response_sha256': 's', 'prompt_ms': 1.0, 'predicted_ms': 2.0} for n in range(4)},
              'seconds': 20.0, 'command': ['/bin/llama-server', '--model', 'k', '--port', '8080'],
              'protocol_sha256': 'f' * 64, 'props': {'total_slots': 1}}
    worker = {'status': analysis['status'], 'checks_failed': analysis['checks_failed'], 'identity': identity,
              'build': build, 'weights_sha256': 'w' * 64, 'modules': [{'layer': 15}], 'server': server,
              'sidecar': {'arguments': ['--model', 'k'], 'context': {'n_ctx': 2048}, 'model': {}},
              'seconds_sidecar': 100.0, 'analysis': analysis, 'rows': rows, 'panel_sha256': 'e' * 64,
              'registration': {}, 'seconds': 200.0, 'source_commit': 'c' * 40}
    entries = [{'position': p, 'tokens': 100 + p, 'argmax_equal': argmax_equal} for p in range(6)]
    sidecar = {'passes': [{'name': name, 'rows': [{'name': 'r%d' % n, 'ids': [7] * 64, 'recompute': entries}
                                                  for n in range(4)]} for name in PASSES]}
    return worker, sidecar


def batch(folder, worker, sidecar):
    """A batch directory that holds the sidecar receipt the worker receipt names."""
    (Path(folder) / 'sidecar').mkdir(exist_ok=True)
    path = Path(folder) / 'sidecar' / 'receipt.json'
    path.write_text(json.dumps(sidecar), encoding='utf-8')
    worker['sidecar']['receipt_sha256'] = report.r8_common.sha256_file(path)
    return Path(folder)


class ReadingTests(unittest.TestCase):
    def test_the_record_holds_hashes_and_counts_but_no_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            worker, sidecar = toy()
            record = report.read(batch(folder, worker, sidecar), worker)
        self.assertEqual(record['status'], report.VERIFIED)
        self.assertNotIn("'ids':", str(record))
        self.assertNotIn('[7, 7, 7', str(record))
        self.assertEqual((record['passes'][0]['fresh_passes'], record['passes'][0]['fresh_argmax_equal']), (24, 24))
        self.assertEqual(record['passes'][1]['rows'][0]['direction'], 'my-zh')
        self.assertEqual(record['checks']['module_arithmetic']['largest_gap'], 7e-06)
        self.assertEqual(record['support']['extra_shared_visit']['status'], 'NOT_IMPLEMENTED')
        probes = report.measurements(record)
        self.assertEqual(probes['probe:15']['rows']['r0']['first_divergence'], 3)
        self.assertEqual(probes['probe:15']['logit_change_max']['r3'], 2.0)
        found = report.findings(record)
        self.assertEqual(sum(text.startswith('probe:16:') for text in found['positive_findings']), 1)
        self.assertTrue(any('token ids of the pinned server' in text for text in found['positive_findings']))
        self.assertTrue(any('throughput was not measured' in text for text in found['negative_findings']))
        experience = report.experience_record(record, 'a' * 40)
        report.r8_common.experience(experience)
        self.assertIn('5 repeats', experience['actual_generation'])
        self.assertIn('120 fresh passes', experience['actual_generation'])

    def test_the_fresh_passes_come_from_the_sidecar_receipt_the_worker_names(self):
        with tempfile.TemporaryDirectory() as folder:
            worker, sidecar = toy()
            source = batch(folder, worker, sidecar)
            named, worker['sidecar']['receipt_sha256'] = worker['sidecar']['receipt_sha256'], '0' * 64
            with self.assertRaises(RuntimeError):
                report.read(source, worker)                # the worker names another sidecar receipt
            worker['sidecar']['receipt_sha256'] = named
            worker['analysis']['passes'][2]['cache'] = 'KV_CACHE_DIVERGES_ONLY_AT_TOP2_TIES'
            with self.assertRaises(RuntimeError):
                report.read(source, worker)                # the status does not follow from the entries
            worker, sidecar = toy(argmax_equal=False)
            with self.assertRaises(RuntimeError):
                report.read(batch(folder, worker, sidecar), worker)   # a diverging fresh pass under a token-identical status

    def test_a_failed_check_is_written_as_such(self):
        with tempfile.TemporaryDirectory() as folder:
            worker, sidecar = toy(('off_equals_server',))
            record = report.read(batch(folder, worker, sidecar), worker)
        self.assertEqual(record['checks_failed'], ['off_equals_server'])
        found = report.findings(record)
        self.assertFalse(any('token ids of the pinned server' in text for text in found['positive_findings']))
        self.assertTrue(any('did not reproduce the pinned server on rows' in text for text in found['negative_findings']))
        self.assertIn('off_equals_server', found['root_cause'])
        self.assertIn('new batch identity', found['next_action'])
        experience = report.experience_record(record, 'a' * 40)
        self.assertTrue(any('checks not passed' in text for text in experience['negative_findings']))
        with tempfile.TemporaryDirectory() as folder:
            worker, sidecar = toy()
            worse = report.read(batch(folder, worker, sidecar), worker)
        worse['checks']['cache_statuses_accepted']['worse_than_off'] = ['probe:15']
        lines = report.findings(worse)['negative_findings']
        self.assertTrue(any("hooked passes that read worse than the pass without a hook: ['probe:15']" in text
                            for text in lines))

    def test_every_attribute_of_the_report_modules_resolves(self):
        sys.path.insert(0, str(ROOT / 'tests/r38_r8'))
        import test_static_names
        known = {'r8_common': report.r8_common}
        self.assertEqual(test_static_names.attribute_errors(Path(report.__file__).read_text(encoding='utf-8'), known), [])


if __name__ == '__main__':
    unittest.main()
