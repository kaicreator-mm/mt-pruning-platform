"""R38-R8 P01: the runtime worker on toy inputs. numpy is needed for the files and the arithmetic."""
import ast
import importlib.util
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r7', 'scripts/r38_r7/a03', 'scripts/r38_r6_1', 'scripts/r38_r6/b01',
           'scripts/r38_r6/a02', 'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

try:
    import numpy as np
except ImportError:  # pragma: no cover - the Windows interpreter has no numpy
    np = None

spec = importlib.util.spec_from_file_location('_r8_p01_runtime', str(ROOT / 'scripts/r38_r8/p01/runtime_worker.py'))
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)

VOCAB = 8


def layer_names(name):
    return [] if name in ('off', 'zero') else [int(x) for x in name.split(':')[1].split('+')]


def first_row(name, steps, dumps, eog=False):
    return {'name': name, 'prompt_tokens': 10, 'finish': 'eog' if eog else 'length', 'steps': steps,
            'prompt_ms': 20.0 + steps, 'decode_ms': 5.0 * (steps - (1 if eog else 0)),
            'ids': list(range(steps)), 'first_divergence': None if name in ('off', 'zero') else 0,
            'recompute': [{'position': p, 'tokens': 10 + p, 'argmax_equal': True, 'cached_margin': 1.0,
                           'fresh_margin': 1.0} for p in range(steps)], 'dumps': dumps}


def toy(raw, change=None):
    """A sidecar receipt over two rows with dumps and traces on disk; `change` breaks one piece."""
    passes, hooks = [], []
    for name in worker.PASSES:
        hooked, layers = name != 'off', layer_names(name)
        rows = []
        for row_name, steps, eog in (('r0', 3, False), ('r1', 2, True)):
            dumps = {}
            for position in range(steps):
                path = raw / name.replace(':', '-') / ('%s-%d.f32' % (row_name, position))
                path.parent.mkdir(parents=True, exist_ok=True)
                values = np.full(VOCAB, float(position), dtype='<f4')
                if hooked and not name == 'zero':
                    values += 100.0
                if change == 'zero dump' and name == 'zero' and row_name == 'r1' and position == 1:
                    values += 1.0
                values.tofile(str(path))
                dumps[str(position)] = str(path)
            rows.append(first_row(row_name, steps, dumps, eog))
        again = {'name': 'r0', 'repeat_of': 'r0', 'finish': 'length', 'steps': 3, 'ids_equal': True,
                 'prompt_ms': 23.0, 'decode_ms': 15.0,
                 'step_count_equal': True, 'first_divergence': None,
                 'logits': {'bitwise': change != 'repeat', 'differing': 1 if change == 'repeat' else 0,
                            'max_abs': 3.0 if change == 'repeat' else 0.0},
                 'norm': {'bitwise': True, 'differing': 0, 'max_abs': 0.0}}
        rows.append(again)
        hooked_rows = hooked and name != 'zero'
        gap = 2.0 if hooked_rows else 0.0
        against = {row: {'steps': 3 if row == 'r0' else 2, 'logits': {'bitwise': not hooked_rows, 'differing': 0, 'max_abs': gap},
                         'norm': {'bitwise': False, 'differing': 1, 'max_abs': gap} if hooked_rows else None,
                         'ids_equal': True} for row in ('r0', 'r1')}
        against['_all'] = {'logits': {'bitwise': not hooked_rows, 'differing': 0, 'max_abs': gap},
                           'norm': {'bitwise': False, 'differing': 1, 'max_abs': gap} if hooked_rows else None}
        # generations: r0, r1, r0 again; fresh passes: 3 + 2 positions of one chunk each
        prefill_calls, prefill_tokens = 3 + 5, 10 + 10 + 10 + (10 + 11 + 12) + (10 + 11)
        assert prefill_tokens == 84
        decode = 3 + 1 + 3
        active = len(layers) or 2
        hook = {'pass': name, 'hooked': hooked, 'zero': name == 'zero', 'layers': layers, 'calls': prefill_calls + decode,
                'prefill_calls': prefill_calls, 'decode_calls': decode, 'prefill_tokens': prefill_tokens,
                'decode_tokens': decode, 'applied': (prefill_tokens + decode) * active,
                'applied_calls': (prefill_calls + decode) * active, 'readback_failures': 0, 'guarded': 0,
                'rel_min': 0.0 if name == 'zero' else 0.01, 'rel_max': 0.0 if name == 'zero' else 0.2}
        if change == 'applied' and name == 'zero':
            hook['applied'] += 1
        if change == 'readback' and name == 'probe:15':
            hook['readback_failures'] = 1
        hooks.append(hook)
        passes.append({'name': name, 'hooked': hooked, 'zero': name == 'zero', 'layers': layers, 'n_ubatch': 512,
                       'rows': rows, 'against_off': {} if name == 'off' else against, 'seconds': 1.0})
    if change == 'server':
        passes[0]['rows'][0]['ids'] = [7, 7, 7]
    return {'passes': passes, 'hooks': hooks,
            'modules': [{'layer': m['layer']} for m in worker.MODULES]}


def trace_files(raw, weights, perturb=False):
    """The dumped positions of every probe pass, recomputed the way the sidecar computes them."""
    for module in weights.values():
        item = module
        for moment in ('prefill', 'decode0'):
            generator = np.random.default_rng(1000 + 10 * item['layer'] + (moment == 'decode0'))
            y = (generator.standard_normal(worker.WIDTH) * 0.6).astype('<f4')
            source = (generator.standard_normal(worker.WIDTH) * 0.6).astype('<f4') if item['source'] >= 0 else None
            delta = y - source if source is not None else y
            rms = np.sqrt((delta * delta).sum(dtype=np.float32) / np.float32(worker.WIDTH) + np.float32(item['eps']))
            n = delta / rms
            a = module['down'].reshape(item['rank'], -1) @ n
            c = module['up'].reshape(-1, item['rank']) @ a
            if item['bound'] > 0:
                c = np.float32(item['bound']) * np.tanh(c / np.float32(item['bound']))
            if item['gate_rank'] == 0:
                g = np.full(worker.WIDTH, item['fixed_gate'], dtype='<f4')
            else:
                g = 1.0 / (1.0 + np.exp(-(module['gate_up'].reshape(-1, item['gate_rank'])
                                         @ (module['gate_down'].reshape(item['gate_rank'], -1) @ y)
                                         + module['gate_bias'])))
            if perturb and item['layer'] == 16 and moment == 'decode0':
                c = c + np.float32(1.0)
            out = y + g * c
            for name in worker.PASSES:
                if item['layer'] not in layer_names(name):
                    continue
                for row_name in ('r0', 'r1'):
                    prefix = raw / (name.replace(':', '-') + '-' + row_name) / ('%s-L%d' % (moment, item['layer']))
                    prefix.parent.mkdir(parents=True, exist_ok=True)
                    arrays = {'y': y, 'delta': delta, 'n': n, 'a': a, 'c': c, 'g': g, 'out': out}
                    if source is not None:
                        arrays['source'] = source
                    for key, values in arrays.items():
                        values.astype('<f4').tofile(str(str(prefix) + '-' + key + '.f32'))


@unittest.skipUnless(np is not None, 'numpy')
class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.weights_path = self.folder / 'weights.bin'
        worker.write_weights(self.weights_path, worker.modules(0.2), worker.PROBE['seed'])
        self.weights = {module['layer']: module for module in worker.read_weights(self.weights_path)}

    def tearDown(self):
        self.temp.cleanup()

    def test_the_weights_file_holds_the_registered_modules(self):
        raw = self.weights_path.read_bytes()
        self.assertEqual(raw[:6], b'R8PM1\n')
        width, count = struct.unpack_from('<ii', raw, 6)
        self.assertEqual((width, count), (worker.WIDTH, 2))
        layer, source, rank, gate_rank, bound, eps, fixed = struct.unpack_from('<iiiifff', raw, 14)
        f32 = lambda value: float(np.float32(value))  # noqa: E731
        self.assertEqual((layer, source, rank, gate_rank, bound, eps, fixed), (15, -1, 8, 0, 0.0, f32(1e-6), f32(0.1)))
        # after the first module: header, two matrices of 8 x 2048 and a zero gate bias of 2048
        second = 14 + 28 + 4 * (2 * 8 * worker.WIDTH + worker.WIDTH)
        self.assertEqual(struct.unpack_from('<i', raw, second)[0], 16)
        self.assertEqual(struct.unpack_from('<f', raw, second + 16)[0], f32(0.2),
                         'the second module carries the bound it was given')
        again = self.folder / 'again.bin'
        worker.write_weights(again, worker.modules(0.2), worker.PROBE['seed'])
        self.assertEqual(raw, again.read_bytes(), 'the probe is a pure function of its seed')
        other = self.folder / 'other.bin'
        worker.write_weights(other, worker.modules(0.2), worker.PROBE['seed'] + 1)
        self.assertNotEqual(raw, other.read_bytes())
        self.assertEqual(self.weights[16]['bound'], float(np.float32(0.2)))
        self.assertFalse(self.weights[16]['gate_up'].any(), 'the gate weights start at zero')
        with self.assertRaises(FileExistsError):
            worker.write_weights(self.weights_path, worker.modules(0.2), 1)

    def test_every_pass_passes_its_checks(self):
        raw = self.folder / 'raw'
        raw.mkdir()
        trace_files(raw, self.weights)
        server = {'r0': {'ids_sha256': worker.digest_ids([0, 1, 2])}, 'r1': {'ids_sha256': worker.digest_ids([0, 1])}}
        result = worker.analyze(server, toy(raw), raw, self.weights_path)
        self.assertEqual(result['checks_failed'], [])
        self.assertEqual(result['status'], worker.STATUS)
        server['r0'].update(prompt_ms=100.0, predicted_ms=60.0, generated=6)
        server['r1'].update(prompt_ms=50.0, predicted_ms=30.0, generated=6)
        fast = worker.speed(result['passes'], server)
        self.assertEqual((fast['off']['prefill_ms_mean'], fast['off']['decode_ms_per_step_mean']), (22.5, 5.0))
        self.assertEqual((fast['server']['prefill_ms_mean'], fast['server']['decode_ms_per_step_mean']), (75.0, 7.5))
        self.assertEqual(worker.speed(result['passes'])['zero']['decode_ms_per_step_max'], 5.0)
        del server['r0']['generated'], server['r1']['generated']
        cache = result['checks']['cache_statuses_accepted']
        self.assertEqual((cache['ok'], cache['statuses']['probe:15'], cache['worse_than_off']),
                         (True, worker.TOKEN_IDENTICAL, []))
        self.assertEqual(result['passes'][2]['rows'][0]['first_divergence'], 0)
        self.assertFalse(list(raw.glob('*/r[0-9]-*.f32')), 'the kept logit rows are removed after hashing')
        self.assertEqual(len(list((raw / 'probe-15-r0').glob('*.f32'))), 14, 'the traces of a dumped position stay')

    def test_one_broken_piece_fails_its_check(self):
        for change, check in (('zero dump', 'zero_equals_off'), ('server', 'off_equals_server'),
                              ('repeat', 'request_reset'), ('applied', 'hook_calls'),
                              ('readback', 'hook_write')):
            with self.subTest(change=change):
                folder = self.folder / change.replace(' ', '')
                raw = folder / 'raw'
                raw.mkdir(parents=True)
                server = {'r0': {'ids_sha256': worker.digest_ids([0, 1, 2])},
                          'r1': {'ids_sha256': worker.digest_ids([0, 1])}}
                trace_files(raw, self.weights)
                result = worker.analyze(server, toy(raw, change), raw, self.weights_path)
                self.assertEqual(result['status'], worker.FAILED)
                self.assertIn(check, result['checks_failed'])
        raw = self.folder / 'perturbed' / 'raw'
        raw.mkdir(parents=True)
        trace_files(raw, self.weights, perturb=True)
        server = {'r0': {'ids_sha256': worker.digest_ids([0, 1, 2])}, 'r1': {'ids_sha256': worker.digest_ids([0, 1])}}
        result = worker.analyze(server, toy(raw), raw, self.weights_path)
        self.assertEqual(result['checks_failed'], ['module_arithmetic'])
        failed = [trace for trace in result['checks']['module_arithmetic']['traces'] if not trace['passed']]
        self.assertEqual(len(failed), 4, 'the layer 16 module: two passes, two rows, decode step only')
        self.assertGreater(failed[0]['gaps']['c'], 0.9)
        self.assertLess(failed[0]['gaps']['out'], 0.5, 'the gate scales the error down')


class RuleTests(unittest.TestCase):
    def test_the_sidecar_takes_the_server_arguments_minus_its_own_options(self):
        command = ['/bin/llama-server', '--model', 'k.gguf', '--host', '127.0.0.1', '--port', '8080', '--ctx-size', '2048',
                   '--log-verbosity', '99', '--temp', '0']
        self.assertEqual(worker.sidecar_arguments(command),
                         ['--model', 'k.gguf', '--ctx-size', '2048', '--temp', '0'])

    def test_the_hook_accounting_counts_every_generation_and_fresh_pass(self):
        record = {'name': 'r0', 'prompt_tokens': 600, 'finish': 'length', 'steps': 3,
                  'recompute': [{'tokens': 600}, {'tokens': 601}, {'tokens': 602}]}
        # each occurrence: a prompt of two chunks, three fed steps; the fresh passes: three of two chunks
        item = {'n_ubatch': 512, 'rows': [record, dict(record, repeat_of='r0', recompute=[])]}
        hook = {'prefill_calls': 10, 'decode_calls': 6, 'prefill_tokens': 600 + 1803 + 600, 'decode_tokens': 6,
                'applied': 3003 + 6, 'applied_calls': 16}
        self.assertEqual(worker.hook_accounting(item, hook, 1)['mismatches'], {})
        hook['prefill_calls'] = 9
        self.assertEqual(worker.hook_accounting(item, hook, 1)['mismatches'], {'prefill_calls': [10, 9]})
        short = {'n_ubatch': 512, 'rows': [dict(record, prompt_tokens=10, finish='eog')]}
        hook = {'prefill_calls': 1 + 6, 'decode_calls': 2, 'prefill_tokens': 10 + 1803, 'decode_tokens': 2,
                'applied': 1813 + 2, 'applied_calls': 9}
        self.assertEqual(worker.hook_accounting(short, hook, 1)['mismatches'], {},
                         'a step that stops at the end token is not fed back')

    def test_the_cache_statuses_and_tolerances_are_those_of_r5(self):
        tree = ast.parse((ROOT / 'scripts/r38_r5/b01/kv_generate.py').read_text(encoding='utf-8'))
        constants = {target.id: node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                     for target in node.targets if isinstance(target, ast.Name)
                     for node in [node.value] if isinstance(node, ast.Constant)}
        literals = {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)}
        self.assertEqual(worker.TIE, constants['TIE_EPSILON'])
        for name in ('TOKEN_IDENTICAL', 'TOP2_TIES', 'DIVERGENCE'):
            self.assertIn(getattr(worker, name), literals)
        same = [{'argmax_equal': True, 'cached_margin': 5.0, 'fresh_margin': 5.0}]
        tie = [{'argmax_equal': False, 'cached_margin': 0.1, 'fresh_margin': 0.3},
               {'argmax_equal': False, 'cached_margin': 0.3, 'fresh_margin': 0.2}]
        apart = [{'argmax_equal': False, 'cached_margin': 0.3, 'fresh_margin': 0.4}]
        self.assertEqual(worker.cache_status(same), worker.TOKEN_IDENTICAL)
        self.assertEqual(worker.cache_status(tie), worker.TOP2_TIES)
        self.assertEqual(worker.cache_status(apart), worker.DIVERGENCE)
        self.assertEqual([worker.CACHE_RANK[worker.cache_status(r)] for r in (same, tie, apart)], [0, 1, 2])
        self.assertEqual(worker.ACCEPTED, (worker.TOKEN_IDENTICAL, worker.TOP2_TIES))

    def test_the_rows_are_the_check_rows_with_the_first_one_repeated(self):
        rows = [{'name': 'r%d' % n, 'ids': list(range(10 + n)), 'start': 4, 'generation_cap': 64} for n in range(4)]
        self.assertEqual([r['name'] for r in worker.spec_rows(rows)], ['r0', 'r1', 'r0', 'r2', 'r3'])
        self.assertEqual([len(r['ids']) for r in worker.spec_rows(rows)], [4, 4, 4, 4, 4])
        text = worker.spec_text(worker.spec_rows(rows))
        self.assertTrue(text.startswith('eos %d\nvocab %d\ndump %d\nrow r0 64 4 ' % (worker.EOS, worker.VOCAB, worker.DUMP)))

    def test_every_attribute_of_the_worker_modules_resolves(self):
        sys.path.insert(0, str(ROOT / 'tests/r38_r8'))
        import test_static_names
        known = {'r8_common': worker.r8_common, 'b7': worker.b7, 'panels': worker.panels,
                 'teacher_panel': worker.teacher_panel, 'common': worker.common}
        self.assertEqual(test_static_names.attribute_errors(Path(worker.__file__).read_text(encoding='utf-8'), known), [])


if __name__ == '__main__':
    unittest.main()
