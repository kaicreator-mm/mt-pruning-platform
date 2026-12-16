"""The F01 worker without a GPU: identities, the check rows, the summaries, and the two
guards that read a result instead of assuming it (the checkpoint and the decoder check)."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r6/f01', 'scripts/r38_r6/a02', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import analyze_run
import eval_worker

MODEL = 'a' * 64


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def row(direction, start, role='fresh', corpus='OmniL2L', number=0):
    return {'group': '%s:%d' % (corpus, number), 'role': role, 'corpus': corpus, 'direction': direction,
            'ids': [7] * start, 'start': start, 'reference': 'ref', 'reference_tokens': start // 2,
            'generation_cap': 64 + start, 'token_record_sha256': 't%d' % number,
            'request_sha256': 'r%d' % number, 'source_sha256': 's', 'reference_sha256': 'e',
            'prompt_token_sha256': 'p%d' % number}


def record(tokens, chrfpp, digits=0, margin=0.5, eos=True):
    return {'generated_tokens': tokens, 'chrfpp': chrfpp, 'digit_multiset_diff': digits,
            'min_top2_margin': margin, 'eos': eos, 'capped': not eos, 'elapsed_seconds': tokens / 4.0}


class IdentityTests(unittest.TestCase):
    def test_a_controller_imports_no_torch(self):
        self.assertNotIn('torch', sys.modules)
        code = ('import sys; sys.path.insert(0, sys.argv[1]); import eval_worker;'
                ' print("torch" in sys.modules, eval_worker.HOLDER, eval_worker.SCOPE)')
        done = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(ROOT / 'scripts/r38_r6/f01')],
                              capture_output=True, text=True, cwd=str(ROOT))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.split()[0:2], ['False', 'mt-r38r6-b01-local'])
        self.assertEqual(eval_worker.SOURCES, ('eval_rows.py', 'eval_worker.py'))

    def test_batch_names(self):
        self.assertEqual(eval_worker.resolve_batch(SimpleNamespace(phase='kvcheck', version=2)),
                         'r38-r6-f01-kvcheck-v2')
        self.assertEqual(eval_worker.resolve_batch(SimpleNamespace(phase='k128', version=1)),
                         'r38-r6-f01-k128-v1')
        for system in ('r5', 'r6'):
            name = eval_worker.resolve_batch(
                SimpleNamespace(phase='generate', system=system, checkpoint_step=128))
            self.assertEqual(name, 'r38-r6-f01-generate-v1-%s-s128' % system)
        with self.assertRaises(SystemExit):
            eval_worker.resolve_batch(SimpleNamespace(phase='train'))
        self.assertEqual(eval_worker.PANEL_BATCH % 1, 'r38-r6-f01-panel-v1')
        self.assertEqual(eval_worker.label('k128'), 'MT_PRUNING_R38_R6_F01_K128')
        # The shared lease admits at most 180 minutes.
        self.assertTrue(all(int(minutes) <= 180 for minutes, _ in eval_worker.LEASES.values()))
        self.assertEqual(eval_worker.CHECK_STEPS, 64)
        self.assertEqual(eval_worker.ACCEPTED,
                         ('KV_CACHE_TOKEN_IDENTICAL_ON_PANEL', 'KV_CACHE_DIVERGES_ONLY_AT_TOP2_TIES'))


class RowsAndSummaries(unittest.TestCase):
    def test_check_rows_are_the_shortest_and_the_longest_prompt_of_each_direction(self):
        rows = [row('zh-my', 44, number=1), row('my-zh', 168, number=2), row('my-zh', 88, number=3),
                row('zh-my', 72, role='retention', corpus='TICO19', number=4), row('my-zh', 273, number=5)]
        chosen = eval_worker.check_rows(rows)
        self.assertEqual([(r['direction'], r['start']) for r in chosen],
                         [('my-zh', 88), ('my-zh', 273), ('zh-my', 44), ('zh-my', 72)])
        self.assertTrue(all(r['generation_cap'] == eval_worker.CHECK_STEPS for r in chosen))
        self.assertEqual(rows[0]['generation_cap'], 64 + 44)  # the panel rows are left alone

    def test_the_native_rows_carry_the_request_identity_and_the_panel_cap(self):
        source = row('my-zh', 88, number=3)
        native = eval_worker.k128_rows({'rows': [source]})[0]
        self.assertEqual(native['prompt_ids'], [7] * 88)
        self.assertEqual(native['cap'], 64 + 88)
        self.assertEqual(native['contract_request_sha256'], 'r3')
        self.assertEqual(native['token_record_sha256'], 't3')
        self.assertNotIn('generation_cap', native)

    def test_arm_summary_by_group(self):
        rows = [row('my-zh', 10, number=1), row('my-zh', 12, role='retention', corpus='TICO19', number=2),
                row('zh-my', 30, number=3)]
        records = [record(5, 20.0), record(6, 30.0, digits=1, margin=0.1, eos=False), record(40, 40.0)]
        summary = eval_worker.arm_summary(records, rows)
        self.assertEqual(summary['all']['rows'], 3)
        self.assertEqual(summary['all']['number_errors'], 1)
        self.assertEqual(summary['all']['capped'], 1)
        self.assertAlmostEqual(summary['all']['chrfpp_mean'], 30.0)
        self.assertEqual(summary['all']['rows_below_tie_epsilon'], 1)
        self.assertEqual(summary['by_group']['fresh:my-zh:OmniL2L']['chrfpp_mean'], 20.0)
        self.assertEqual(summary['by_group']['retention:my-zh:TICO19']['rows'], 1)
        self.assertIsNone(summary['by_group']['retention:zh-my:TICO19'])
        self.assertAlmostEqual(summary['all']['generation_tokens_per_second'], 4.0)
        self.assertNotIn('ref', json.dumps(summary))

    def test_k128_summary(self):
        records = [{'role': 'fresh', 'direction': 'my-zh', 'corpus': 'OmniL2L', 'finish': 'eos',
                    'generated_tokens': 5, 'chrfpp': 20.0, 'digit_multiset_diff': 0, 'predicted_ms': 1000.0},
                   {'role': 'fresh', 'direction': 'my-zh', 'corpus': 'OmniL2L', 'finish': 'length',
                    'generated_tokens': 64, 'chrfpp': 10.0, 'digit_multiset_diff': 2, 'predicted_ms': 3000.0}]
        summary = eval_worker.k128_summary(records)
        self.assertEqual(summary['all']['rows'], 2)
        self.assertEqual((summary['all']['eos'], summary['all']['capped']), (1, 1))
        self.assertEqual(summary['all']['number_errors'], 1)
        self.assertAlmostEqual(summary['all']['generation_tokens_per_second'], 69 / 4.0)
        self.assertEqual(summary['by_group']['fresh:my-zh:OmniL2L']['rows'], 2)


class KVCheckOutput(unittest.TestCase):
    def test_full_prefix_parent_exists_before_generation(self):
        class Ready(Exception):
            pass

        fake_driver = types.ModuleType('b01_driver')

        def generate_panel(*args, **kwargs):
            self.assertTrue(kwargs['target'].parent.is_dir(), 'full-prefix parent is missing')
            raise Ready

        fake_driver.generate_panel = generate_panel
        modules = {'torch': types.ModuleType('torch'), 'b01_driver': fake_driver,
                   'kv_generate': types.ModuleType('kv_generate')}
        args = SimpleNamespace(batch='test', panel_version=1, checkpoint_batch='start',
                               checkpoint_step=128, grouped=False)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'batch'
            out.mkdir()
            with (mock.patch.dict(sys.modules, modules),
                  mock.patch.object(eval_worker, 'load_panel', return_value=({'rows': [{}]}, {})),
                  mock.patch.object(eval_worker, 'check_rows', side_effect=lambda rows: rows),
                  mock.patch.object(eval_worker, 'load_checkpoint', return_value=({}, {})),
                  mock.patch.object(eval_worker.stage2_worker, 'build_model', return_value={
                      'hidden': None, 'logits': None, 'frozen_identity': None}),
                  mock.patch.object(eval_worker.b01_worker, 'load_panel', return_value=(None, None)),
                  mock.patch.object(eval_worker.b01_worker, 'load_tokenizer', return_value=None),
                  mock.patch.object(eval_worker.b01_worker, 'score_factory', return_value=None),
                  mock.patch.object(eval_worker, 'loaded_adapter', return_value=None)):
                with self.assertRaises(Ready):
                    eval_worker.worker_kvcheck(args, out)
            self.assertTrue((out / 'full').is_dir())

    def test_completed_check_binds_the_decoder_module_in_report_and_receipt(self):
        row = {'token_record_sha256': 'row', 'direction': 'my-zh', 'group': 'g', 'start': 1}
        fake_driver = types.ModuleType('b01_driver')

        def generate_panel(*args, **kwargs):
            kwargs['target'].mkdir()
            return [{'generated_ids_sha256': 'generated'}]

        fake_driver.generate_panel = generate_panel
        fake_kv = types.ModuleType('kv_generate')
        fake_kv.KVDecoder = lambda model, layers: object()
        fake_kv.validate_decoder = lambda *args, **kwargs: {
            'status': 'KV_CACHE_TOKEN_IDENTICAL_ON_PANEL', 'arms': {}, 'divergences': [], 'logit_probes': []}
        fake_torch = types.ModuleType('torch')
        fake_torch.cuda = SimpleNamespace(max_memory_allocated=lambda: 0, max_memory_reserved=lambda: 0)
        modules = {'torch': fake_torch, 'b01_driver': fake_driver, 'kv_generate': fake_kv}
        args = SimpleNamespace(batch='test', panel_version=2, checkpoint_batch='start',
                               checkpoint_step=128, grouped=False, probe_steps=12, source_commit='c' * 40)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'batch'
            out.mkdir()
            with (mock.patch.dict(sys.modules, modules),
                  mock.patch.object(eval_worker, 'load_panel', return_value=({'rows': [row]}, {'panel_sha256': 'p'})),
                  mock.patch.object(eval_worker, 'check_rows', side_effect=lambda rows: rows),
                  mock.patch.object(eval_worker, 'load_checkpoint', return_value=({}, {'sha256': 'checkpoint'})),
                  mock.patch.object(eval_worker.stage2_worker, 'build_model', return_value={
                      'model': None, 'hidden': None, 'logits': None, 'frozen_identity': None}),
                  mock.patch.object(eval_worker.b01_worker, 'load_panel', return_value=(None, None)),
                  mock.patch.object(eval_worker.b01_worker, 'load_tokenizer', return_value=None),
                  mock.patch.object(eval_worker.b01_worker, 'score_factory', return_value=None),
                  mock.patch.object(eval_worker, 'loaded_adapter', return_value=None)):
                receipt = eval_worker.worker_kvcheck(args, out)
            expected = sha(ROOT / 'scripts/r38_r5/b01/kv_generate.py')
            report = json.loads((out / 'kvcheck.json').read_text(encoding='utf-8'))
            self.assertEqual(report['kv_generate_sha256'], expected)
            self.assertEqual(receipt['kv_generate_sha256'], expected)
            self.assertEqual(receipt['kvcheck_sha256'], sha(out / 'kvcheck.json'))
            self.assertEqual(receipt['status'], 'KV_CACHE_TOKEN_IDENTICAL_ON_PANEL')


class Guards(unittest.TestCase):
    """A checkpoint and a decoder check are loaded only when what is on disk says so."""

    def setUp(self):
        self._root, self._tmp = eval_worker.ROOT, tempfile.TemporaryDirectory()
        eval_worker.ROOT = Path(self._tmp.name)
        self.root = Path(self._tmp.name)
        self._modules = None
        self.state = {'adapter_identity': 'adapter-1', 'step': 256, 'source_commit': 'c' * 40,
                      'dataset_manifest_sha256': 'd' * 64, 'adapter': {}, 'stage_arm': 'dpo'}

    def tearDown(self):
        if self._modules is None:
            sys.modules.pop('kv_generate', None)
        else:
            sys.modules['kv_generate'] = self._modules
        eval_worker.ROOT = self._root
        self._tmp.cleanup()

    def arm_batch(self, *, verified=True, step=256, manifest='d' * 64):
        source = self.root / 'r38-r6-b03-p3-dpo-v1'
        (source / 'run' / 'B01').mkdir(parents=True, exist_ok=True)
        checkpoint = source / 'run' / 'B01' / ('%03d.pt' % step)
        checkpoint.write_bytes(b'adapter-state')
        receipt = {'phase': 'train', 'source_commit': 'c' * 40, 'stage_panel_sha256': manifest,
                   'checkpoints': [{'step': step, 'path': checkpoint.name, 'sha256': sha(checkpoint),
                                    'adapter_identity': 'adapter-1', 'reload_verified': verified}]}
        (source / 'worker_receipt.json').write_text(json.dumps(receipt), encoding='utf-8')
        return source

    def load(self, batch, step):
        original = eval_worker.stage2_worker.torch_load
        eval_worker.stage2_worker.torch_load = lambda path: self.state
        try:
            return eval_worker.load_checkpoint(batch, step)
        finally:
            eval_worker.stage2_worker.torch_load = original

    def test_an_arm_checkpoint_loads_with_its_own_identity(self):
        self.arm_batch()
        state, record = self.load('r38-r6-b03-p3-dpo-v1', 256)
        self.assertIs(state, self.state)
        self.assertEqual(record['sha256'], sha(self.root / 'r38-r6-b03-p3-dpo-v1/run/B01/256.pt'))
        self.assertEqual((record['stage_arm'], record['step'], record['dataset_manifest_sha256']),
                         ('dpo', 256, 'd' * 64))
        self.assertEqual(record['bytes'], 13)

    def test_an_unverified_missing_or_drifted_checkpoint_is_refused(self):
        self.arm_batch(verified=False)
        with self.assertRaisesRegex(RuntimeError, 'missing or unverified'):
            self.load('r38-r6-b03-p3-dpo-v1', 256)
        self.arm_batch()
        with self.assertRaisesRegex(RuntimeError, 'missing or unverified'):
            self.load('r38-r6-b03-p3-dpo-v1', 192)
        (self.root / 'r38-r6-b03-p3-dpo-v1/run/B01/256.pt').write_bytes(b'changed')
        with self.assertRaisesRegex(RuntimeError, 'drift'):
            self.load('r38-r6-b03-p3-dpo-v1', 256)

    def test_a_state_that_belongs_to_another_training_is_refused(self):
        self.arm_batch()
        self.state['dataset_manifest_sha256'] = 'e' * 64
        with self.assertRaisesRegex(RuntimeError, 'identity mismatch'):
            self.load('r38-r6-b03-p3-dpo-v1', 256)
        self.arm_batch(manifest='e' * 64)
        state, record = self.load('r38-r6-b03-p3-dpo-v1', 256)
        self.assertEqual(record['dataset_manifest_sha256'], 'e' * 64)
        with self.assertRaisesRegex(RuntimeError, 'not a training batch'):
            self.load('r38-r6-f01-generate-v1-r5-s128', 128)

    def kvcheck(self, **changes):
        source = self.root / 'r38-r6-f01-kvcheck-v1'
        source.mkdir(parents=True)
        module = sha(ROOT / 'scripts/r38_r5/b01/kv_generate.py')
        report = {'status': 'KV_CACHE_DIVERGES_ONLY_AT_TOP2_TIES', 'kv_generate_sha256': module,
                  'model_sha256': 'a' * 64, 'panel_sha256': 'b' * 64}
        report.update({k: v for k, v in changes.items() if k in ('status', 'panel_sha256', 'model_sha256')})
        (source / 'kvcheck.json').write_text(json.dumps(report), encoding='utf-8')
        receipt = {'kvcheck_sha256': sha(source / 'kvcheck.json')}
        receipt.update({k: v for k, v in changes.items() if k in ('kvcheck_sha256',)})
        (source / 'worker_receipt.json').write_text(json.dumps(receipt), encoding='utf-8')
        chain = {'status': 'CHAIN_TERMINAL'}
        chain.update({k: v for k, v in changes.items() if k == 'status' and v == 'CHAIN_FAILED_NO_REPLAY'})
        (self.root / 'r38-r6-f01-kvcheck-v1.chain_receipt.json').write_text(json.dumps(chain), encoding='utf-8')
        return source

    def fake_decoder(self):
        fake = types.ModuleType('kv_generate')
        fake.KVDecoder = lambda model, layers: ('decoder', model, layers)
        self._modules = sys.modules.get('kv_generate')
        sys.modules['kv_generate'] = fake

    def test_the_cached_decoder_needs_this_panels_own_passed_check(self):
        self.kvcheck()
        self.fake_decoder()
        original = eval_worker.l02_worker.MODEL_SHA256
        eval_worker.l02_worker.MODEL_SHA256 = 'a' * 64
        try:
            decoder, module = eval_worker.validated_decoder(1, {'panel_sha256': 'b' * 64}, 'model')
            self.assertEqual(decoder[0], 'decoder')
            self.assertEqual(module, sha(ROOT / 'scripts/r38_r5/b01/kv_generate.py'))
            for changes in ({'panel_sha256': 'c' * 64}, {'status': 'KV_CACHE_DIVERGENCE_DO_NOT_USE'},
                            {'status': 'CHAIN_FAILED_NO_REPLAY'}, {'kvcheck_sha256': '0' * 64}):
                shutil.rmtree(self.root / 'r38-r6-f01-kvcheck-v1')
                (self.root / 'r38-r6-f01-kvcheck-v1.chain_receipt.json').unlink()
                self.kvcheck(**changes)
                with self.assertRaisesRegex(RuntimeError, 'has not been validated'):
                    eval_worker.validated_decoder(1, {'panel_sha256': 'b' * 64}, 'model')
        finally:
            eval_worker.l02_worker.MODEL_SHA256 = original


if __name__ == '__main__':
    unittest.main()
