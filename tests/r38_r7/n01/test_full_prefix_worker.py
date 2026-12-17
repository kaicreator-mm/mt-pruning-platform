"""The full-prefix N01/N02 worker: torch-free identities, arms and row selection."""
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r7', 'scripts/r38_r7/n01', 'scripts/r38_r7/a02', 'scripts/r38_r6_1',
           'scripts/r38_r6/f01', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import analyze_full_prefix
import full_prefix_worker
import memory_worker


def row(key, direction='zh-my', screen=True):
    return {'token_record_sha256': key, 'direction': direction, 'group': key, 'screen': screen,
            'ids': list(range(20)), 'start': 15, 'source_span': (3, 9)}


class FullPrefixWorkerTests(unittest.TestCase):
    def test_controller_import_has_no_torch(self):
        for module in ('full_prefix_worker', 'analyze_full_prefix', 'common'):
            code = ('import sys; sys.path[:0] = sys.argv[1:3]; import %s;'
                    ' print("torch" in sys.modules)' % module)
            done = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(ROOT / 'scripts/r38_r7'),
                                   str(ROOT / 'scripts/r38_r7/n01')],
                                  capture_output=True, text=True, cwd=str(ROOT))
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(done.stdout.strip(), 'False', module)

    def test_batch_identities_and_parts(self):
        self.assertEqual(full_prefix_worker.resolve_batch(SimpleNamespace(part='a', version=1)),
                         'r38-r7-n01n02-fullprefix-a-v1')
        self.assertEqual(full_prefix_worker.PARTS,
                         {'a': ('N0', 'N1'), 'b': ('N2', 'N3'), 'c': ('S2', 'S3', 'S4')})
        self.assertEqual(sorted(full_prefix_worker.ARMS), ['N0', 'N1', 'N2', 'N3', 'S2', 'S3', 'S4'])

    def test_arms_reproduce_the_r61_registration(self):
        # N01: BASE, RECOVERED, BASE+NGRAM, RECOVERED+NGRAM.
        self.assertEqual([full_prefix_worker.ARMS[a] for a in ('N0', 'N1', 'N2', 'N3')],
                         [(False, None), (True, None), (False, 'prompt'), (True, 'prompt')])
        # N02, every arm on the recovered start: OFF, prompt, source, direction, confidence.
        kinds = {name: full_prefix_worker.ARMS[arm][1] for name, arm in full_prefix_worker.N02_NAMES.items()}
        self.assertEqual(kinds, {'N0': None, 'N1': 'prompt', 'N2': 'source', 'N3': 'direction',
                                 'N4': 'confidence'})
        self.assertTrue(all(full_prefix_worker.ARMS[arm][0] for arm in full_prefix_worker.N02_NAMES.values()))
        for name in ('N2', 'N3', 'N4'):
            self.assertEqual(full_prefix_worker.ARMS[full_prefix_worker.N02_NAMES[name]][1],
                             memory_worker.arm_config(name, 'n02')[1])

    def test_row_selection(self):
        rows = [row('a', screen=True), row('b', screen=False), row('c', screen=True)]
        self.assertEqual([r['group'] for r in full_prefix_worker.screened_rows({'rows': rows})], ['a', 'c'])
        decisions = {key: {'enabled': key == 'c', 'reason': 'gate'} for key in ('a', 'b', 'c')}
        self.assertEqual([r['group'] for r in full_prefix_worker.enabled_rows(rows, decisions)], ['c'])

    def test_runtime_decision_is_recorded(self):
        check = full_prefix_worker.RUNTIME_CHECK
        self.assertEqual(check['status'], 'FULL_PREFIX_RESEARCH_PATH_NO_KV_QUALIFICATION')
        self.assertEqual(check['tie_epsilon_unchanged'], 0.25)
        self.assertEqual(full_prefix_worker.DECODER, 'full_prefix_memory_research_path')

    def test_controller_forwarding(self):
        args = SimpleNamespace(part='c', version=2, panel_version=1, start_batch='b', start_step=64,
                               reuse_batch='r38-r7-n01n02-fullprefix-a-v2', grouped=True)
        forwarded = full_prefix_worker.forward(args)
        self.assertEqual(forwarded[:4], ['--part', 'c', '--version', '2'])
        parsed = full_prefix_worker.build_parser().parse_args(['worker', '--source-commit', 'x'] + forwarded)
        self.assertEqual((parsed.part, parsed.version, parsed.panel_version, parsed.start_batch,
                          parsed.start_step, parsed.reuse_batch, parsed.grouped),
                         ('c', 2, 1, 'b', 64, 'r38-r7-n01n02-fullprefix-a-v2', True))
        plain = full_prefix_worker.forward(SimpleNamespace(part='a', version=1, panel_version=1,
                                                           start_batch='r', start_step=128,
                                                           reuse_batch='x', grouped=False))
        self.assertNotIn('--grouped', plain)
        defaults = full_prefix_worker.build_parser().parse_args(
            ['controller', '--source-commit', 'x', '--part', 'a'])
        self.assertEqual(full_prefix_worker.resolve_batch(defaults), 'r38-r7-n01n02-fullprefix-a-v1')
        self.assertEqual(defaults.reuse_batch, 'r38-r7-n01n02-fullprefix-a-v1')

    def test_analysis_names_and_status(self):
        self.assertEqual(analyze_full_prefix.batch_name('c', 2), 'r38-r7-n01n02-fullprefix-c-v2')
        self.assertTrue(analyze_full_prefix.STATUS.endswith('SEE_SEMANTIC_REVIEW'))


if __name__ == '__main__':
    unittest.main()
