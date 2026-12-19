"""R38-R8 L01 screen: the identities, the pass order and the shards of the generation step. Standard library only."""
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r7', 'scripts/r38_r6_1', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01',
           'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

spec = importlib.util.spec_from_file_location('_r8_l01_screen', str(ROOT / 'scripts/r38_r8/l01/screen_worker.py'))
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)

ROWS = [{'token_record_sha256': '%064d' % index, 'screen': True} for index in range(64)]


class ScreenTests(unittest.TestCase):
    def test_every_module_is_screened_and_every_arm_is_paired_right_after_its_first_screen(self):
        self.assertEqual([m for p, m in screen.PLAN if p == 'screen'], list(screen.SCREENED))
        self.assertEqual(sorted(screen.loop_worker.parse(m)[0] for p, m in screen.PLAN if p == 'off'),
                         sorted(screen.loop_worker.ARMS))
        for index, (phase, module) in enumerate(screen.PLAN):
            if phase == 'off':
                self.assertEqual(screen.PLAN[index - 1], ('screen', module))
                self.assertNotIn(('off', module[:-len('trainable')] + 'fixed'), screen.PLAN)
        names = [screen.batch_name(p, m, k, 1) for p, m in screen.PLAN for k in range(screen.SHARDS)]
        self.assertEqual((len(names), len(set(names))), (18, 18))

    def test_identities(self):
        self.assertEqual(screen.batch_name('screen', 'L5-trainable', 1, 2), 'r38-r8-l01-screen-L5-trainable-s1-v2')
        self.assertEqual(screen.batch_name('off', 'L5-fixed', 0, 1), 'r38-r8-l01-screen-off-L5-s0-v1')
        self.assertEqual(screen.batch_name('off', 'shared-trainable', 0, 1), 'r38-r8-l01-screen-off-shared-s0-v1')
        self.assertEqual(screen.batch_name('smoke', 'L5-trainable', 0, 1), 'r38-r8-l01-screen-smoke-v1')
        self.assertEqual(screen.REGISTRATION['order'], ['%s %s' % pair for pair in screen.PLAN])

    def test_the_pairing_runs_the_rows_in_reverse_and_a_pass_is_two_shards(self):
        order = screen.pass_rows(ROWS, 'off')
        self.assertEqual([r['token_record_sha256'] for r in order], [r['token_record_sha256'] for r in ROWS[::-1]])
        self.assertEqual(screen.pass_rows(ROWS, 'screen'), ROWS)
        with self.assertRaises(RuntimeError):
            screen.pass_rows(ROWS[:63], 'screen')
        first, second = screen.shard(ROWS, 0), screen.shard(ROWS, 1)
        self.assertEqual((len(first), len(second), first[0], second[-1]), (32, 32, ROWS[0], ROWS[-1]))
        with self.assertRaises(RuntimeError):
            screen.shard(ROWS, 2)
        with self.assertRaises(RuntimeError):
            screen.shard(ROWS, -1)
        joined = screen.shard(order, 0) + screen.shard(order, 1)
        self.assertEqual([r['token_record_sha256'] for r in joined], [r['token_record_sha256'] for r in ROWS[::-1]])

    def test_a_row_line_holds_hashes_counts_and_scores_but_no_text_and_no_token(self):
        row = dict(ROWS[0], group='g', direction='my-zh', panel='DEV_KNOWLEDGE', family='f', semantic_family='f', start=9)
        record = {'cap': 64, 'generated_tokens': 10, 'eos': True, 'capped': False, 'generated_ids_sha256': 'b' * 64,
                  'chrfpp': 31.5, 'elapsed_seconds': 100.0, 'generated_ids': [1, 2, 3], 'hypothesis': 'text'}
        results = {ROWS[0]['token_record_sha256']: {'chrfpp': 30.0, 'generated_ids_sha256': 'a' * 64}}
        line = screen.row_records([row], [record], results)[0]
        self.assertEqual((line['identical_to_base'], line['chrfpp'], line['base_chrfpp'], line['family']),
                         (False, 31.5, 30.0, 'f'))
        self.assertNotIn('generated_ids', line)
        self.assertNotIn('hypothesis', line)
        self.assertNotIn('ids', line)

    def test_the_base_results_are_checked_against_the_base_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'S0').mkdir()
            (Path(folder) / 'S0' / 'gen-00.result.json').write_text(json.dumps({
                'token_record_sha256': ROWS[0]['token_record_sha256'], 'chrfpp': 30.0, 'generated_ids_sha256': 'a' * 64}),
                encoding='utf-8')
            base = {'arms': {'S0': {'generated_ids_sha256': {'g': 'a' * 64}}}}
            row = dict(ROWS[0], group='g')
            found = screen.base_results(Path(folder), base, [row])
            self.assertEqual((found[row['token_record_sha256']]['chrfpp'], len(found)), (30.0, 1))
            with self.assertRaises(RuntimeError):
                screen.base_results(Path(folder), base, [dict(ROWS[1], group='g')])
            base['arms']['S0']['generated_ids_sha256']['g'] = 'c' * 64
            with self.assertRaises(RuntimeError):
                screen.base_results(Path(folder), base, [row])

    def test_only_a_screened_module_is_mounted(self):
        for name in ('L5-bogus', 'bogus', 'L5'):
            with self.assertRaises(RuntimeError):
                screen.load_module(name, 1)

    def test_the_controller_forwards_what_the_worker_resolves(self):
        parser = screen.build_parser()
        controller = parser.parse_args(['controller', '--source-commit', 'a' * 40, '--phase', 'off',
                                        '--module', 'shared-trainable', '--shard', '1', '--grouped'])
        forwarded = screen.forward(controller)
        self.assertEqual(forwarded[:4], ['--phase', 'off', '--version', '1'])
        self.assertIn('--grouped', forwarded)
        worker = parser.parse_args(['worker', '--source-commit', 'a' * 40] + forwarded)
        self.assertEqual((screen.resolve_batch(worker), screen.resolve_batch(controller)),
                         ('r38-r8-l01-screen-off-shared-s1-v1',) * 2)
        self.assertNotIn('--grouped', screen.forward(parser.parse_args(
            ['controller', '--source-commit', 'a' * 40, '--phase', 'smoke'])))
        self.assertEqual((screen.LEASES['smoke'], screen.LEASES['screen'], screen.LEASES['off']),
                         ((20, 900), (75, 4800), (75, 4800)))

    def test_the_queue_script_is_well_formed(self):
        bash = shutil.which('bash')
        if bash:
            done = subprocess.run([bash, '-n', str(ROOT / 'scripts/r38_r8/l01/screen_queue.sh')],
                                  capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)

    def test_every_attribute_of_the_module_resolves(self):
        sys.path.insert(0, str(ROOT / 'tests/r38_r8'))
        import test_static_names
        known = {'r8_common': screen.r8_common, 'loop_worker': screen.loop_worker,
                 'b02_worker': screen.b02_worker, 'common': screen.common}
        self.assertEqual(test_static_names.attribute_errors(
            Path(screen.__file__).read_text(encoding='utf-8'), known), [])


if __name__ == '__main__':
    unittest.main()
