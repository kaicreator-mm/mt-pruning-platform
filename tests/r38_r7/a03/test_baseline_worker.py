"""The R7 baseline worker and its analysis: torch-free identities, rows and pairing."""
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
for _p in ("scripts/r38_r7", "scripts/r38_r7/a03", "scripts/r38_r6_1", "scripts/r38_r5/b01"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import analyze_baselines
import analyze_run
import baseline_worker
import common
import panels


def row(index, direction='my-zh', start=20, panel='DEV_KNOWLEDGE'):
    return {'group': 'G%d' % index, 'direction': direction, 'start': start, 'panel': panel,
            'token_record_sha256': 't%d' % index, 'semantic_family': 'f%d' % index,
            'generation_cap': 100, 'ids': [1] * start}


class BaselineWorkerTests(unittest.TestCase):
    def test_controller_imports_without_torch(self):
        for module in ('baseline_worker', 'analyze_baselines'):
            code = ('import sys; sys.path[:0] = sys.argv[1:3]; import %s;'
                    ' print("torch" in sys.modules)' % module)
            done = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(ROOT / 'scripts/r38_r7'),
                                   str(ROOT / 'scripts/r38_r7/a03')], capture_output=True, text=True)
            self.assertEqual((done.returncode, done.stdout.strip()), (0, 'False'), done.stderr)

    def test_batch_identities_and_arms(self):
        for phase, name in baseline_worker.BATCHES.items():
            self.assertEqual(baseline_worker.resolve_batch(SimpleNamespace(phase=phase, version=2)),
                             name % 2)
        self.assertEqual(baseline_worker.resolve_batch(
            SimpleNamespace(phase='native', version=3, arms=['T1'])), 'r38-r7-a03-native-t1-v3')
        self.assertEqual(baseline_worker.resolve_batch(
            SimpleNamespace(phase='native', version=3, arms=['T0', 'T1'])), 'r38-r7-a03-native-v3')
        self.assertEqual(baseline_worker.TORCH_ARMS, ('S0', 'S1'))
        self.assertEqual(baseline_worker.NATIVE_ARMS, ('T0', 'T1'))
        self.assertEqual(baseline_worker.ARM_MEANING['S1'], 'K64_PLUS_B01_AT_128')
        self.assertEqual(baseline_worker.START, ('r38-r5-b01-train-v8', 128))
        self.assertEqual(baseline_worker.NATIVE['T1']['cpu_moe'], 0)
        self.assertEqual(baseline_worker.NATIVE['T0']['cpu_moe'], 40)

    def test_check_rows(self):
        rows = [row(0, 'my-zh', 30), row(1, 'my-zh', 10), row(2, 'zh-my', 50), row(3, 'zh-my', 5)]
        chosen = baseline_worker.check_rows(rows)
        self.assertEqual([r['group'] for r in chosen], ['G1', 'G0', 'G3', 'G2'])
        self.assertTrue(all(r['generation_cap'] == baseline_worker.CHECK_STEPS for r in chosen))
        self.assertEqual(rows[0]['generation_cap'], 100)       # the panel rows are not modified

    def test_native_command_keeps_the_frozen_profile(self):
        command = baseline_worker.native_command('T1', 1234)
        reference = baseline_worker.teacher_panel.server_command(1234)
        self.assertEqual(command[0], str(baseline_worker.NATIVE['T1']['binary']))
        self.assertEqual(command[command.index('--model') + 1], str(baseline_worker.NATIVE['T1']['model']))
        self.assertEqual(command[command.index('--n-cpu-moe') + 1], '0')
        for flag in ('--temp', '--top-k', '--top-p', '--seed', '--ctx-size', '--n-predict', '--no-warmup'):
            self.assertEqual(command[command.index(flag) + 1] if flag != '--no-warmup' else None,
                             reference[reference.index(flag) + 1] if flag != '--no-warmup' else None)
        self.assertEqual(baseline_worker.native_command('T0', 1)[command.index('--n-cpu-moe') + 1], '40')

    def test_forwarding_round_trip(self):
        """The worker receives what the controller resolved: phase, version and the batch."""
        parsed = baseline_worker.build_parser().parse_args(
            ['controller', '--source-commit', 'x', '--phase', 'native', '--version', '3', '--arms', 'T0',
             '--panel-version', '1', '--kvcheck-version', '2', '--grouped'])
        parsed.batch = baseline_worker.resolve_batch(parsed)
        worker = baseline_worker.build_parser().parse_args(
            ['worker', '--source-commit', 'x'] + baseline_worker.forward(parsed))
        self.assertEqual((worker.phase, worker.version, worker.arms, worker.grouped, worker.kvcheck_version),
                         ('native', 3, ['T0'], True, 2))
        self.assertEqual(baseline_worker.resolve_batch(worker), parsed.batch)
        self.assertEqual(parsed.batch, 'r38-r7-a03-native-t0-v3')
        plain = baseline_worker.build_parser().parse_args(
            ['controller', '--source-commit', 'x'] + baseline_worker.forward(SimpleNamespace(**dict(
                {k: v for k, v in vars(parsed).items() if k not in ('arms', 'grouped')},
                phase='torch', version=1, grouped=False, arms=[]))))
        self.assertEqual((plain.phase, plain.version), ('torch', 1))
        self.assertFalse(plain.grouped)
        self.assertEqual(plain.arms, [])
        # the torch phase: one arm and one row set per full-prefix batch
        for arm, part, name in (('S0', 'screen', 'r38-r7-a03-torch-s0-screen-v3'),
                                ('S1', 'rest-a', 'r38-r7-a03-torch-s1-rest-a-v3'),
                                ('S1', 'rest-b', 'r38-r7-a03-torch-s1-rest-b-v3')):
            control = baseline_worker.build_parser().parse_args(
                ['controller', '--source-commit', 'x', '--phase', 'torch', '--version', '3',
                 '--arms', arm, '--rows', part, '--grouped'])
            control.batch = baseline_worker.resolve_batch(control)
            self.assertEqual(control.batch, name)
            self.assertEqual(baseline_worker.torch_batch(arm, part, 3), name)
            both = baseline_worker.build_parser().parse_args(
                ['controller', '--source-commit', 'x', '--phase', 'torch', '--version', '3'])
            # both arms in one batch keep the generic name; the worker refuses more rows than a lease holds
            self.assertEqual(baseline_worker.resolve_batch(both), 'r38-r7-a03-torch-v3')
            self.assertEqual(common.admitted_worker_command(
                str(ROOT / 'scripts/r38_r7/a03/baseline_worker.py'), control.batch, 'x',
                baseline_worker.forward(control)), None)

    def test_full_prefix_row_sets(self):
        rows = [dict(row(index), screen=index % 3 == 0) for index in range(192)]
        screen, rest_a, rest_b = (baseline_worker.row_set(rows, name) for name in ('screen', 'rest-a', 'rest-b'))
        self.assertEqual((len(screen), len(rest_a), len(rest_b)), (64, 64, 64))
        self.assertTrue(all(r['screen'] for r in screen) and not any(r['screen'] for r in rest_a + rest_b))
        self.assertEqual(sorted(r['group'] for r in screen + rest_a + rest_b),
                         sorted(r['group'] for r in baseline_worker.row_set(rows, 'all')))
        self.assertEqual(baseline_worker.MAX_FULL_PREFIX_ROWS, 96)


class BaselineAnalysisTests(unittest.TestCase):
    def test_paired_deltas_and_identity(self):
        rows = [row(0), row(1), row(2, 'zh-my'), row(3, 'zh-my')]
        first = [{'chrfpp': 30.0, 'capped': False, 'generated_ids_sha256': 'a', 'generated_tokens': 5},
                 {'chrfpp': 20.0, 'capped': True, 'generated_ids_sha256': 'b', 'generated_tokens': 9},
                 {'chrfpp': 10.0, 'capped': False, 'generated_ids_sha256': 'c', 'generated_tokens': 4},
                 {'chrfpp': 10.0, 'capped': False, 'generated_ids_sha256': 'd', 'generated_tokens': 4}]
        second = [{'chrfpp': 29.0, 'capped': False, 'generated_ids_sha256': 'a', 'generated_tokens': 5},
                  {'chrfpp': 22.0, 'capped': False, 'generated_ids_sha256': 'e', 'generated_tokens': 6},
                  {'chrfpp': 10.0, 'capped': False, 'generated_ids_sha256': 'c', 'generated_tokens': 4},
                  {'chrfpp': 12.0, 'capped': False, 'generated_ids_sha256': 'f', 'generated_tokens': 4}]
        groups = analyze_baselines.paired(rows, first, second)
        self.assertEqual(groups['all:my-zh']['pairs'], 2)
        self.assertAlmostEqual(groups['all:my-zh']['mean_paired_delta'], -0.5)
        self.assertEqual((groups['all:my-zh']['improved'], groups['all:my-zh']['worsened']), (1, 1))
        self.assertEqual((groups['all:my-zh']['identical_outputs'], groups['all:my-zh']['families']), (1, 2))
        self.assertEqual((groups['all:my-zh']['first_capped'], groups['all:my-zh']['second_capped']), (1, 0))
        low, high = groups['all:my-zh']['bootstrap_95']
        self.assertLessEqual(low, -0.5 + 1e-9)
        self.assertGreaterEqual(high, -0.5 - 1e-9)
        self.assertEqual(analyze_baselines.PAIRS[0], ('S1', 'S0'))
        self.assertTrue(analyze_baselines.STATUS.endswith('SEE_SEMANTIC_REVIEW'))

    def test_native_source_names_the_batch_that_exists(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            former, analyze_baselines.ROOT = analyze_baselines.ROOT, root

            def terminal(name):
                source = root / name
                source.mkdir()
                receipt = {'arm': name, 'panel_sha256': 'p', 'source_commit': 'c'}
                (source / 'worker_receipt.json').write_text(json.dumps(receipt), encoding='utf-8')
                digest = analyze_run.sha(source / 'worker_receipt.json')
                (root / (name + '.chain_receipt.json')).write_text(
                    json.dumps({'status': 'CHAIN_TERMINAL', 'worker_receipt_sha256': digest}), encoding='utf-8')
            try:
                with self.assertRaises(SystemExit):
                    analyze_baselines.native_source(1, 'T0', 'p', 'c')
                terminal('r38-r7-a03-native-v1')
                batch, source, receipt = analyze_baselines.native_source(1, 'T0', 'p', 'c')
                self.assertEqual((batch, source.name, receipt['arm']), ('r38-r7-a03-native-v1',
                                                                       'r38-r7-a03-native-v1',
                                                                       'r38-r7-a03-native-v1'))
                with self.assertRaises(SystemExit):        # a batch of another panel or commit
                    analyze_baselines.native_source(1, 'T0', 'other', 'c')
                terminal('r38-r7-a03-native-t0-v1')
                batch, source, _ = analyze_baselines.native_source(1, 'T0', 'p', 'c')
                self.assertEqual((batch, source.name), ('r38-r7-a03-native-t0-v1', 'r38-r7-a03-native-t0-v1'))
                batch, _, _ = analyze_baselines.native_source(1, 'T1', 'p', 'c')
                self.assertEqual(batch, 'r38-r7-a03-native-v1')
                (root / 'r38-r7-a03-native-t0-v1.chain_receipt.json').write_text(
                    json.dumps({'status': 'CHAIN_TERMINAL', 'worker_receipt_sha256': '0' * 64}), encoding='utf-8')
                with self.assertRaises(SystemExit):        # the receipt no longer matches the chain
                    analyze_baselines.native_source(1, 'T0', 'p', 'c')
            finally:
                analyze_baselines.ROOT = former

    def test_every_arm_and_the_whole_analysis_on_toy_batches(self):
        """The analysis of the base stage stopped on 2026-12-18 before any result existed: the
        name of a torch row-set batch was built from its arguments in the wrong order."""
        import json
        import tempfile
        from unittest import mock
        keys = ['t%d' % index for index in range(2)]
        rows = [dict(row(index), screen=True, panel='DEV_LONG_CONTEXT') for index in range(2)]
        panel, preflight = {'rows': rows}, {'panel_sha256': 'p', 'scope': panels.SCOPE}

        def write(path, value):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value), encoding='utf-8')

        def record(key, score):
            return {'token_record_sha256': key, 'chrfpp': score, 'capped': False,
                    'generated_ids_sha256': 'ids-%s-%s' % (key, score), 'generated_tokens': 5 + score,
                    'hypothesis': 'text %s %s' % (key, score)}

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            former, analyze_baselines.ROOT = analyze_baselines.ROOT, root

            def terminal(name, receipt):
                write(root / name / 'worker_receipt.json', receipt)
                write(root / (name + '.chain_receipt.json'), {
                    'status': 'CHAIN_TERMINAL',
                    'worker_receipt_sha256': analyze_run.sha(root / name / 'worker_receipt.json')})
            try:
                for arm, base in (('T0', 10.0), ('T1', 11.0)):          # one native batch each
                    name = 'r38-r7-a03-native-%s-v3' % arm.lower()
                    terminal(name, {'panel_sha256': 'p', 'source_commit': 'c'})
                    write(root / name / arm / 'records.json', [
                        dict(record(key, base + index), finish='eos') for index, key in enumerate(keys)])
                    write(root / name / arm / 'raw-v100-only.json',
                          [{'text': '%s %d' % (arm, index)} for index in range(2)])
                for arm, base in (('S0', 12.0), ('S1', 13.0)):          # the screening rows only
                    name = 'r38-r7-a03-torch-%s-screen-v3' % arm.lower()
                    terminal(name, {'panel_sha256': 'p', 'source_commit': 'c', 'decoder': 'full_prefix',
                                    'row_keys': keys})
                    write(root / name / arm / 'rows.json', [{'token_record_sha256': key} for key in keys])
                    for index, key in enumerate(keys):
                        write(root / name / arm / ('gen-%02d.result.json' % index), record(key, base + index))
                found, batches = analyze_baselines.arm_records(3, 'S0', 'p', 'c')
                self.assertEqual((sorted(found), batches), (keys, ['r38-r7-a03-torch-s0-screen-v3']))
                self.assertEqual(found['t1']['chrfpp'], 13.0)
                found, batches = analyze_baselines.arm_records(3, 'T1', 'p', 'c')
                self.assertEqual((sorted(found), batches), (keys, ['r38-r7-a03-native-t1-v3']))
                with mock.patch.object(panels, 'load_panels', return_value=(panel, preflight)):
                    indices, compared, found, result = analyze_baselines.derive(3, 1, 'c')
                self.assertEqual((len(indices), result['rows_compared'], result['screen_rows_compared']),
                                 (2, 2, 2))
                self.assertEqual(result['kvcheck']['status'], 'NOT_AVAILABLE')
                self.assertEqual(result['paired']['S1_minus_S0']['all:my-zh']['mean_paired_delta'], 1.0)
                self.assertEqual(result['paired']['S0_minus_T1']['all:my-zh']['mean_paired_delta'], 1.0)
                self.assertEqual(result['paired']['S1_minus_T0']['all:my-zh']['improved'], 2)
                self.assertEqual({arm: item['runtime'] for arm, item in result['arms'].items()},
                                 {'S0': 'torch_full_prefix', 'S1': 'torch_full_prefix',
                                  'T0': 'native', 'T1': 'native'})
                self.assertEqual(found['S1'][1]['hypothesis'], 'text t1 14.0')
                self.assertEqual(sorted(result['arms']['S0']['groups']), ['DEV_LONG_CONTEXT:my-zh'])
            finally:
                analyze_baselines.ROOT = former


if __name__ == '__main__':
    unittest.main()
