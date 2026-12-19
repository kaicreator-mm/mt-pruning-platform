"""R39-D01: the frozen plan, the protocol binding, the prompt rules and the comparison arithmetic.

Standard library only. Synthetic rows and a stand-in for the pinned protocol stand for the host;
nothing here is evidence about a model.
"""
import argparse
import hashlib
import importlib.util
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]      # tests/r39_dense/<this file> -> the repository
for _p in ('scripts/r39_dense', 'scripts/r38_r8', 'scripts/r38_r7', 'scripts/r38_r7/a03', 'scripts/r38_r6_1',
           'scripts/r38_r6/a02', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plan = load('_r39_dense_plan', 'scripts/r39_dense/dense_plan.py')
core = load('_r39_dense_core', 'scripts/r39_dense/compare_core.py')
worker = load('_r39_dense_worker', 'scripts/r39_dense/native_worker.py')
prepare = load('_r39_dense_prepare', 'scripts/r39_dense/prepare_prompts.py')
analyze = load('_r39_dense_analyze', 'scripts/r39_dense/analyze.py')
experience = load('_r39_dense_experience', 'scripts/r39_dense/experience.py')


class FakeFrozen:
    """Stands in for the pinned protocol: its vocabulary bound and end token are module constants
    that every function reads while it runs."""
    VOCAB, EOS = 120832, 120025
    seen = None

    @classmethod
    def body(cls, ids, limit):
        cls.seen = (cls.VOCAB, cls.EOS)
        return {'ids': list(ids), 'limit': limit}

    @classmethod
    def request_once(cls, port, request, logfile, timeout, capture_dir):
        cls.seen = (cls.VOCAB, cls.EOS)
        return {'port': port}


class Raising(FakeFrozen):
    @classmethod
    def body(cls, ids, limit):
        cls.seen = (cls.VOCAB, cls.EOS)
        raise RuntimeError('the server went away')


class PlanTests(unittest.TestCase):
    def test_identities(self):
        self.assertEqual(plan.batch_name('smoke', 'D7Q8', 1), 'r39-d01-smoke-d7q8-v1')
        self.assertEqual(plan.batch_name('native', 'D18Q8', 3), 'r39-d01-native-d18q8-v3')
        self.assertEqual(len({plan.batch_name('native', arm, 1) for arm in plan.ARMS}), 3)

    def test_every_pinned_hash_is_a_sha256_and_the_dense_files_are_the_official_ones(self):
        for arm, spec in plan.ARMS.items():
            self.assertEqual(len(spec['model_sha256']), 64)
            self.assertGreater(spec['model_bytes'], 0)
            self.assertIn('tencent/Hy-MT3-', spec['repo'])
            self.assertLess(spec['eos'], 10 ** 6)
        for arm, spec in plan.REFERENCES.items():
            self.assertEqual(len(spec['dev192'][1]), 64)
            self.assertEqual(len(spec['native200'][1]), 64)
        self.assertEqual(len(plan.RUNTIME['binary_sha256']), 64)
        self.assertEqual(len(plan.RUNTIME['protocol_sha256']), 64)
        self.assertEqual(plan.RETAINED, 'N0')

    def test_native200_cap_is_the_cap_every_earlier_arm_ran_with(self):
        self.assertEqual(plan.dense_cap(plan.NATIVE200_CAP, 10, 400), 640)
        self.assertEqual(plan.dense_cap(plan.NATIVE200_CAP, 900, 400), 640)

    def test_development_cap_is_never_below_the_k64_cap_and_never_below_the_reference_plus_headroom(self):
        self.assertEqual(plan.dense_cap(100, 90, 120), 138)      # the reference in the dense tokenizer is longer
        self.assertEqual(plan.dense_cap(300, 50, 120), 300)      # the panel cap already has room
        self.assertEqual(plan.dense_cap(64, 5, 120), 64)         # the floor of the panel rule
        self.assertEqual(plan.dense_cap(384, 400, 120), 384)     # the ceiling of the panel rule
        self.assertEqual(plan.dense_cap(0, 400, 120), 384)

    def test_the_context_bounds_the_cap_and_an_exhausted_row_is_refused(self):
        self.assertEqual(plan.dense_cap(640, 10, 2000), 48)
        with self.assertRaises(ValueError):
            plan.dense_cap(640, 10, 2048)

    def test_smoke_rows_are_one_per_panel_and_direction_with_the_fewest_prompt_tokens(self):
        rows = [{'panel': p, 'direction': d, 'prompt_tokens': n, 'key': k} for p, k, d, n in (
            ('native200', 'b', 'zh-my', 40), ('native200', 'a', 'zh-my', 40), ('native200', 'c', 'zh-my', 90),
            ('native200', 'd', 'my-zh', 70), ('dev192', 'e', 'my-zh', 30), ('dev192', 'f', 'zh-my', 55))]
        self.assertEqual([row['key'] for row in plan.smoke_rows(rows)], ['a', 'd', 'f', 'e'])

    def test_the_anchors_are_the_published_numbers(self):
        self.assertEqual(plan.ANCHORS['native200']['N0']['zh-my'], 37.11044949691679)
        self.assertEqual(plan.ANCHORS['native200']['T0']['my-zh'], 22.135310)
        for panel_name in plan.PANELS:
            self.assertEqual(set(plan.ANCHORS[panel_name]), {'T0', 'N0'})
            for arm in plan.ANCHORS[panel_name]:
                self.assertEqual(set(plan.ANCHORS[panel_name][arm]), set(plan.DIRECTIONS))

    def test_every_pinned_hash_is_64_hex_digits_and_the_runtime_is_the_one_r7_pinned(self):
        # two library hashes of this plan were mistyped when it was written (one digit dropped, one
        # changed); the host caught it, this keeps it from coming back without the host
        import re
        import baseline_worker
        pinned = [spec['model_sha256'] for spec in plan.ARMS.values()]
        pinned += list(plan.RUNTIME['libraries_sha256'].values())
        pinned += [plan.RUNTIME['binary_sha256'], plan.RUNTIME['protocol_sha256']]
        for arm, spec in plan.REFERENCES.items():
            pinned += [spec['dev192'][1], spec['native200'][1]]
        pinned += [sha for _, sha in plan.PANEL_FILES.values()]
        for name, files in plan.TOKENIZER_PINS.items():
            pinned += [sha256 for _, sha256, _ in files.values() if sha256]
        self.assertTrue(all(re.fullmatch(r'[0-9a-f]{64}', sha) for sha in pinned), [
            sha for sha in pinned if not re.fullmatch(r'[0-9a-f]{64}', sha)])
        r7 = baseline_worker.NATIVE['T1']
        for name, sha in r7['runtime'].items():          # the flex runtime R7 measured T1 with
            self.assertEqual(plan.RUNTIME['libraries_sha256'][name], sha, name)
        self.assertEqual(plan.RUNTIME['binary_sha256'], r7['binary_sha256'])
        self.assertEqual(plan.RUNTIME['protocol_sha256'], baseline_worker.teacher_panel.PROTOCOL_SHA256)
        self.assertEqual(r7['cpu_moe'], 0)

    def test_the_vocabulary_of_an_arm_is_the_token_count_its_gguf_declares(self):
        for arm, spec in plan.ARMS.items():
            self.assertEqual(plan.vocabulary(arm), spec['gguf']['tokenizer.ggml.tokens'])
            self.assertLess(spec['eos'], plan.vocabulary(arm))
            self.assertLess(spec['bos'], plan.vocabulary(arm))
            self.assertIs(spec['gguf']['tokenizer.ggml.add_bos_token'], False)
            self.assertEqual(spec['gguf']['tokenizer.ggml.eos_token_id'], spec['eos'])
        self.assertEqual(plan.vocabulary('D7Q8'), 128167)     # the tokenizer library holds 128166

    @staticmethod
    def gguf_file(path, entries, version=3):
        """A GGUF v3 header with the given (key, (type, value)) entries, then bytes no reader may need."""
        def value(kind, item):
            if kind == 8:
                data = item.encode('utf-8')
                return struct.pack('<Q', len(data)) + data
            if kind == 9:
                return struct.pack('<I', 8) + struct.pack('<Q', len(item)) + b''.join(value(8, text) for text in item)
            return struct.pack({0: '<B', 4: '<I', 5: '<i', 6: '<f', 7: '<B', 10: '<Q'}[kind], item)
        out = b'GGUF' + struct.pack('<I', version) + struct.pack('<QQ', 1, len(entries))
        for key, (kind, item) in entries:
            out += value(8, key) + struct.pack('<I', kind) + value(kind, item)
        Path(path).write_bytes(out + b'tensor data that a header reader must not touch' * 4)

    def test_gguf_metadata_reads_the_header_only_and_counts_the_tokens(self):
        entries = [('general.architecture', (8, 'hunyuan-dense')), ('general.file_type', (4, 7)),
                   ('tokenizer.ggml.tokens', (9, ['<|startoftext|>', 'a', 'b'])),
                   ('tokenizer.ggml.merges', (9, ['a b', 'b c'])),
                   ('tokenizer.ggml.add_bos_token', (7, 0)), ('tokenizer.ggml.bos_token_id', (4, 127958)),
                   ('tokenizer.ggml.eos_token_id', (4, 127960)), ('some.score', (6, 0.5))]
        with tempfile.TemporaryDirectory() as directory:
            good = Path(directory) / 'model.gguf'
            self.gguf_file(good, entries)
            metadata = plan.gguf_metadata(str(good))
            self.assertEqual(metadata, {
                'general.architecture': 'hunyuan-dense', 'general.file_type': 7, 'tokenizer.ggml.tokens': 3,
                'tokenizer.ggml.merges': ['a b', 'b c'], 'tokenizer.ggml.add_bos_token': False,
                'tokenizer.ggml.bos_token_id': 127958, 'tokenizer.ggml.eos_token_id': 127960, 'some.score': 0.5})
            for arm in plan.ARMS:     # what the worker demands of the header of the model it loads
                self.assertEqual(set(plan.ARMS[arm]['gguf']), {
                    'general.architecture', 'tokenizer.ggml.tokens', 'tokenizer.ggml.add_bos_token',
                    'tokenizer.ggml.add_eos_token', 'tokenizer.ggml.bos_token_id', 'tokenizer.ggml.eos_token_id'})
            old = Path(directory) / 'old.gguf'
            self.gguf_file(old, entries, version=2)
            with self.assertRaises(RuntimeError):
                plan.gguf_metadata(str(old))
            (Path(directory) / 'text.gguf').write_bytes(b'not a model')
            with self.assertRaises(RuntimeError):
                plan.gguf_metadata(str(Path(directory) / 'text.gguf'))


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        FakeFrozen.VOCAB, FakeFrozen.EOS, FakeFrozen.seen = 120832, 120025, None
        Raising.VOCAB, Raising.EOS, Raising.seen = 120832, 120025, None

    def test_a_bound_call_sees_the_dense_model_and_the_frozen_constants_are_restored(self):
        protocol = worker.ArmProtocol(FakeFrozen)
        protocol.bind(128167, 127960)
        self.assertEqual(protocol.body([1, 2, 3], 640), {'ids': [1, 2, 3], 'limit': 640})
        self.assertEqual(FakeFrozen.seen, (128167, 127960))
        self.assertEqual((FakeFrozen.VOCAB, FakeFrozen.EOS), (120832, 120025))
        self.assertEqual(protocol.request_once(8080, {}, None, 900, None), {'port': 8080})
        self.assertEqual(FakeFrozen.seen, (128167, 127960))
        self.assertEqual((FakeFrozen.VOCAB, FakeFrozen.EOS), (120832, 120025))

    def test_the_constants_are_restored_when_the_frozen_code_raises(self):
        protocol = worker.ArmProtocol(Raising)
        protocol.bind(10, 9)
        with self.assertRaises(RuntimeError):
            protocol.body([1], 5)
        self.assertEqual((Raising.seen, Raising.VOCAB, Raising.EOS), ((10, 9), 120832, 120025))

    def test_an_unbound_or_twice_bound_protocol_is_refused(self):
        protocol = worker.ArmProtocol(FakeFrozen)
        with self.assertRaises(RuntimeError):
            protocol.body([1], 5)
        protocol.bind(10, 9)
        with self.assertRaises(RuntimeError):
            protocol.bind(10, 9)
        with self.assertRaises(ValueError):
            worker.ArmProtocol(FakeFrozen).bind(10, 10)
        with self.assertRaises(ValueError):
            worker.ArmProtocol(FakeFrozen).bind('128167', 1)
        self.assertEqual((FakeFrozen.VOCAB, FakeFrozen.EOS), (120832, 120025))


class WorkerTests(unittest.TestCase):
    def test_the_controller_forwards_what_the_worker_accepts_and_both_name_one_batch(self):
        parsed = worker.build_parser().parse_args(
            ['controller', '--source-commit', 'abc', '--phase', 'native', '--arm', 'D7Q4', '--version', '2',
             '--request-timeout', '300'])
        forwarded = worker.forward(parsed)
        admitted = worker.build_parser().parse_args(['worker', '--source-commit', 'abc'] + forwarded)
        self.assertEqual(worker.resolve_batch(admitted), 'r39-d01-native-d7q4-v2')
        self.assertEqual(worker.resolve_batch(parsed), 'r39-d01-native-d7q4-v2')
        self.assertEqual(admitted.request_timeout, 300)
        self.assertEqual(parsed.version, 2)

    def test_a_missing_phase_or_arm_is_refused_before_any_lease(self):
        for extra in (['--phase', 'train'], ['--arm', 'K48'], []):
            with self.assertRaises(SystemExit):
                worker.build_parser().parse_args(['controller', '--source-commit', 'abc'] + extra)

    def test_the_server_profile_is_the_frozen_one_on_the_dense_model(self):
        import teacher_panel
        command = worker.server_command('D7Q8', 8123)
        frozen = teacher_panel.server_command(8123)
        self.assertEqual(command[0], plan.ROOT + '/' + plan.RUNTIME['binary'])
        self.assertNotEqual(command[0], frozen[0])
        self.assertEqual(command[command.index('--model') + 1], plan.arm_paths('D7Q8')['model'])
        self.assertEqual(command[command.index('--n-cpu-moe') + 1], '0')
        for flag in ('--ctx-size', '--batch-size', '--threads', '--parallel', '--cache-type-k', '--cache-type-v',
                     '--temp', '--top-k', '--top-p', '--seed', '--n-predict'):
            index = command.index(flag)
            self.assertEqual(command[index:index + 2], frozen[frozen.index(flag):frozen.index(flag) + 2])
        self.assertEqual(command.count('--model'), 1)

    def test_summaries_count_ends_flags_and_speed_without_text(self):
        def record(panel, direction, finish, tokens, chrfpp, digit=False, predicted_ms=1000.0):
            return {'panel': panel, 'direction': direction, 'finish': finish, 'generated_tokens': tokens,
                    'chrfpp': chrfpp, 'digit_multiset_diff': digit, 'predicted_ms': predicted_ms,
                    'prompt_ms': 50.0, 'prompt_tokens': 100, 'text_sha256': '0' * 64}
        records = [record('native200', 'zh-my', 'eos', 50, 40.0), record('native200', 'zh-my', 'length', 640, 10.0, True),
                   record('native200', 'my-zh', 'eos', 70, 20.0), record('dev192', 'my-zh', 'eos', 30, 25.0)]
        groups, speed = worker.summarize(records)
        self.assertEqual(groups['native200:zh-my'], {
            'rows': 2, 'eos': 1, 'capped': 1, 'empty': 0, 'chrfpp_mean': 25.0, 'generated_tokens': 690,
            'number_errors': 1, 'prompt_tokens': 200, 'prompt_ms': 100.0, 'predicted_ms': 2000.0})
        self.assertEqual(groups['native200:my-zh']['chrfpp_mean'], 20.0)
        self.assertNotIn('dev192:zh-my', groups)
        self.assertAlmostEqual(speed['decode_tok_s'], 790 / 4.0)
        self.assertAlmostEqual(speed['prefill_ms_per_token'], 0.5)
        self.assertEqual(worker.EMPTY_SHA, plan.hash_text(''))

    def test_placement_is_read_from_every_model_load_and_only_a_complete_one_passes(self):
        log = ('srv init: whatever\n0.1 I load_tensors: offloaded 49/49 layers to GPU\n'
               '0.1 I load_tensors:        CUDA0 model buffer size = 10633.17 MiB\n'
               '0.2 I load_tensors: offloaded 49/49 layers to GPU\n')
        self.assertEqual(worker.placement(log), [(49, 49), (49, 49)])
        self.assertTrue(worker.fully_on_gpu([(49, 49), (49, 49)]))
        self.assertEqual(worker.placement('load_tensors: offloaded 33/49 layers to GPU'), [(33, 49)])
        self.assertFalse(worker.fully_on_gpu([(49, 49), (33, 49)]))
        self.assertEqual(worker.placement('load_tensors: offloading 47 repeating layers to GPU'), [])
        self.assertFalse(worker.fully_on_gpu([]))


class PromptTests(unittest.TestCase):
    class FakeTokenizer:
        def __init__(self, direct, by_text, with_specials=None):
            self.direct, self.by_text = direct, by_text
            self.with_specials = by_text if with_specials is None else with_specials

        def apply_chat_template(self, messages, add_generation_prompt, tokenize=True):
            return self.direct if tokenize else 'rendered text'

        def __call__(self, text, add_special_tokens=True):
            return {'input_ids': self.with_specials if add_special_tokens else self.by_text}

    def test_both_chat_calls_must_agree(self):
        good = prepare.render(self.FakeTokenizer([5, 6, 7], [5, 6, 7]), [{'role': 'user', 'content': 'x'}])
        self.assertEqual(good, [5, 6, 7])
        with self.assertRaises(RuntimeError):
            prepare.render(self.FakeTokenizer([5, 6], [5, 7]), [{'role': 'user', 'content': 'x'}])
        with self.assertRaises(RuntimeError):
            prepare.render(self.FakeTokenizer({'input_ids': [5]}, {'input_ids': [5]}), [])

    def test_a_tokenizer_that_adds_special_tokens_of_its_own_is_refused(self):
        messages = [{'role': 'user', 'content': 'x'}]
        with self.assertRaises(RuntimeError):
            prepare.render(self.FakeTokenizer([5, 6], [5, 6], with_specials=[9, 5, 6]), messages)
        self.assertEqual(prepare.render(self.FakeTokenizer([5, 6], [5, 6], with_specials=[5, 6]), messages), [5, 6])

    def test_the_chat_call_may_return_an_encoding_object_or_a_batch_of_one(self):
        class Encoding:                      # what apply_chat_template returns in newer transformers
            def __init__(self, ids):
                self.ids = ids

            def __getitem__(self, key):
                return {'input_ids': self.ids, 'attention_mask': [1] * len(self.ids)}[key]

        messages = [{'role': 'user', 'content': 'x'}]
        self.assertEqual(prepare.render(self.FakeTokenizer(Encoding([5, 6]), [5, 6]), messages), [5, 6])
        self.assertEqual(prepare.render(self.FakeTokenizer([[5, 6]], [5, 6]), messages), [5, 6])
        with self.assertRaises(RuntimeError):
            prepare.render(self.FakeTokenizer([[5, 6], [7, 8]], [5, 6]), messages)

    def test_the_tokenizer_directory_is_models_over_the_arm_path_and_must_match_its_pins(self):
        content = b'{"a": 1}\n'
        blob = hashlib.sha1(b'blob %d\0' % len(content) + content).hexdigest()
        pins = {'hy-mt3-7b': {'config.json': (len(content), None, blob)}}
        spec = {'tokenizer': 'tok/hy-mt3-7b'}
        # prepare_prompts resolves its own `import dense_plan`, so the plan it reads is prepare.plan
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(prepare.plan, 'MODELS', directory), \
                mock.patch.dict(prepare.plan.TOKENIZER_PINS, pins):
            self.assertRaises(RuntimeError, prepare.verified_tokenizer, spec)          # nothing downloaded
            misplaced = Path(directory) / 'hy-mt3-7b'
            misplaced.mkdir()
            (misplaced / 'config.json').write_bytes(content)
            self.assertRaises(RuntimeError, prepare.verified_tokenizer, spec)          # beside tok/, not in it
            placed = Path(directory) / 'tok' / 'hy-mt3-7b'
            placed.mkdir(parents=True)
            (placed / 'config.json').write_bytes(b'{"a": 2}\n')
            self.assertRaises(RuntimeError, prepare.verified_tokenizer, spec)          # another content
            (placed / 'config.json').write_bytes(content)
            self.assertEqual(prepare.verified_tokenizer(spec), placed)

    def test_counts_report_widened_and_narrowed_caps(self):
        rows = [{'panel': 'dev192', 'direction': 'my-zh', 'prompt_tokens': 10, 'cap': 100, 'panel_cap': 90},
                {'panel': 'dev192', 'direction': 'my-zh', 'prompt_tokens': 20, 'cap': 50, 'panel_cap': 60},
                {'panel': 'dev192', 'direction': 'my-zh', 'prompt_tokens': 30, 'cap': 70, 'panel_cap': 70}]
        counts = prepare.counts(rows)['dev192:my-zh']
        self.assertEqual((counts['rows'], counts['cap_widened'], counts['cap_narrowed']), (3, 1, 1))
        self.assertEqual((counts['prompt_tokens'], counts['prompt_tokens_max']), (60, 30))
        self.assertEqual(prepare.counts(rows), {'dev192:my-zh': counts})


class CorpusTests(unittest.TestCase):
    """The corpus-level reading: sentence statistics of the project implementation, summed."""

    def test_sentence_statistics_score_the_sentence_and_a_repeated_sentence_keeps_the_corpus_score(self):
        import l02_eval
        hyp, ref = '你好，世界。', '你好，世界！'
        one = analyze.segment_statistics(hyp, ref)
        self.assertEqual(len(one), 3 * (l02_eval.CHAR_ORDER + l02_eval.WORD_ORDER))
        self.assertEqual(l02_eval._f_score(one), l02_eval.chrfpp(hyp, ref))
        exact = analyze.segment_statistics('abc def', 'abc def')
        self.assertEqual(l02_eval._f_score(exact), l02_eval.chrfpp('abc def', 'abc def'))
        self.assertEqual(analyze.corpus_chrfpp([one, one]), l02_eval.chrfpp(hyp, ref))
        self.assertEqual(analyze.corpus_chrfpp([exact, exact, exact]), 100.0)
        mixed = analyze.corpus_chrfpp([one, exact])
        self.assertTrue(0.0 <= mixed <= 100.0)
        self.assertIsNone(analyze.corpus_chrfpp([]))

    def test_each_panel_is_anchored_with_the_statistic_it_published(self):
        self.assertEqual(analyze.STATISTIC, {'native200': 'corpus_level_chrfpp', 'dev192': 'sentence_mean_chrfpp'})
        # the sentence mean of K128 on native200 is not the published number, so the anchor is not it
        self.assertNotAlmostEqual(plan.ANCHORS['native200']['T0']['zh-my'], 39.676264, places=3)
        self.assertEqual(analyze.ARMS, ('T0', 'N0', 'T1', 'D7Q8', 'D7Q4', 'D18Q8'))

    def test_answers_wrapped_in_backticks_are_counted_and_rescored_without_the_pair(self):
        import l02_eval
        texts = {'a': '`你好`', 'b': '你好', 'c': '`', 'd': '``'}
        references = {'a': '你好', 'b': '你好', 'c': 'z', 'd': 'z'}
        for key, wrapped in (('a', True), ('b', False), ('c', False), ('d', False)):
            self.assertIs(analyze.wrapped_in_backticks(texts[key]), wrapped, key)
        report = analyze.backtick_report(texts, sorted(texts), references)
        self.assertEqual(report['rows'], 1)
        self.assertEqual(report['chrfpp_mean_without_the_pair'], l02_eval.chrfpp('你好', '你好'))
        self.assertLess(report['chrfpp_mean_as_returned'], report['chrfpp_mean_without_the_pair'])
        self.assertEqual(analyze.backtick_report(texts, ['b'], references), {'rows': 0})


class ArithmeticTests(unittest.TestCase):
    def test_a_constant_difference_gives_a_closed_interval_and_its_counts(self):
        result = core.family_bootstrap([1.5] * 40 + [1.5] * 40, ['f%d' % (i // 2) for i in range(80)], resamples=200)
        self.assertEqual((result['mean'], result['ci95'], result['families'], result['rows']), (1.5, [1.5, 1.5], 40, 80))
        self.assertEqual((result['improved'], result['worsened'], result['same']), (80, 0, 0))

    def test_the_corpus_bootstrap_is_paired_and_a_constant_difference_closes_its_interval(self):
        score = lambda rows: sum(sum(row) for row in rows) / len(rows)      # noqa: E731  a stand-in corpus score
        base = {'a': [1], 'b': [3], 'c': [5]}
        same = core.paired_corpus_bootstrap(base, {'a': [2], 'b': [4], 'c': [6]}, score, resamples=200)
        self.assertEqual((same['delta'], same['rows'], same['resamples'], same['seed']), (1.0, 3, 200, core.CORPUS_SEED))
        self.assertAlmostEqual(same['ci95'][0], 1.0)                      # means of thirds: floating noise only
        self.assertAlmostEqual(same['ci95'][1], 1.0)
        spread = core.paired_corpus_bootstrap(base, {'a': [2], 'b': [6], 'c': [8]}, score, resamples=400)
        self.assertAlmostEqual(spread['delta'], 7 / 3)                      # (2 + 6 + 8) / 3 - (1 + 3 + 5) / 3
        low, high = spread['ci95']                                          # row deltas 1, 3, 3: both ends are reached
        self.assertTrue(1.0 - 1e-9 <= low < 1.7 and 2.3 < high <= 3.0 + 1e-9, spread['ci95'])
        self.assertIsNone(core.paired_corpus_bootstrap({}, {'a': [1]}, score))
        self.assertIsNone(core.paired_corpus_bootstrap({'a': [1]}, {'b': [2]}, score))
        self.assertIsNone(core.paired_corpus_bootstrap({'a': [1]}, None, score))     # an arm that has not run
        self.assertAlmostEqual(core.percentile([1.0, 2.0, 3.0], 50), 2.0)
        self.assertAlmostEqual(core.percentile([1.0, 2.0, 3.0, 4.0], 50), 2.5)
        self.assertAlmostEqual(core.percentile([1.0, 2.0, 3.0, 4.0], 2.5), 1.075)

    def test_families_are_drawn_whole_and_the_interval_stays_inside_the_data(self):
        values, families = [], []
        for index in range(12):
            values += [float(index), float(index)]
            families += ['f%d' % index] * 2
        result = core.family_bootstrap(values, families, resamples=400)
        self.assertEqual((result['families'], result['rows']), (12, 24))
        self.assertEqual(result['mean'], 5.5)
        self.assertTrue(result['ci95'][0] <= 5.5 <= result['ci95'][1])
        self.assertTrue(0.0 <= result['ci95'][0] and result['ci95'][1] <= 11.0)
        self.assertEqual((result['improved'], result['worsened'], result['same']), (22, 0, 2))

    def test_empty_or_misaligned_inputs_give_no_interval(self):
        self.assertIsNone(core.family_bootstrap([], []))
        self.assertIsNone(core.family_bootstrap([1.0], ['a', 'b']))
        self.assertIsNone(core.paired({}, {'k': {'chrfpp': 1.0, 'family': 'f'}}, ['k']))

    def test_paired_differences_are_per_row_and_follow_the_row_order(self):
        arm = {'a': {'chrfpp': 10.0, 'family': 'f1'}, 'b': {'chrfpp': 2.0, 'family': 'f2'}}
        control = {'a': {'chrfpp': 8.0, 'family': 'f1'}, 'c': {'chrfpp': 9.0, 'family': 'f3'}}
        result = core.paired(arm, control, ['c', 'b', 'a'])
        self.assertEqual(result['rows'], 1)
        self.assertEqual(result['mean'], 2.0)

    def test_marks_are_parsed_bound_to_an_output_and_refused_when_malformed_or_doubled(self):
        text = ('# a comment\n\n'
                'f2ec12714516 D7Q8 correct kept natural : faithful\r\n'
                '1ced58657eb4 D18Q8 minor lost : a number is rounded\n'
                'b566575b0d69 D7Q4 major kept broken : the main clause is missing\n')
        marks = core.parse_marks(text)
        self.assertEqual(sorted(marks), [('1ced58657eb4', 'D18Q8'), ('b566575b0d69', 'D7Q4'), ('f2ec12714516', 'D7Q8')])
        self.assertEqual(marks[('f2ec12714516', 'D7Q8')], {'class': 'correct', 'facts': 'kept', 'fluency': 'natural',
                                                          'note': 'faithful'})
        self.assertIsNone(marks[('1ced58657eb4', 'D18Q8')]['fluency'])
        for bad in ('f2ec12714516 D7Q8 wrong kept : x', 'f2ec12714516 D7Q8 correct : x',
                    'f2ec127145 D7Q8 correct kept : x', 'f2ec12714516 D7Q8 correct kept natural faithful'):
            with self.assertRaises(ValueError):
                core.parse_marks(bad)
        with self.assertRaises(ValueError):
            core.parse_marks('f2ec12714516 D7Q8 correct kept : a\nf2ec12714516 D7Q8 minor kept : b')

    def test_class_counts_and_transitions(self):
        self.assertEqual(core.class_counts({'a': 'correct', 'b': 'minor', 'c': 'minor', 'd': 'major'}),
                         {'rows': 4, 'correct': 1, 'minor': 2, 'major': 1})
        control = {'a': 'correct', 'b': 'minor', 'c': 'major', 'd': 'correct', 'e': 'minor'}
        arm = {'a': 'correct', 'b': 'correct', 'c': 'correct', 'd': 'major'}
        self.assertEqual(core.transitions(control, arm),
                         {'rows': 4, 'recovered': 2, 'recovered_from_major': 1, 'new_errors': 1, 'new_major': 1})
        self.assertEqual(core.transitions(control, {}), {'rows': 0, 'recovered': 0, 'recovered_from_major': 0,
                                                         'new_errors': 0, 'new_major': 0})

    def test_a_dense_output_with_the_text_of_a_classified_output_inherits_its_class_and_an_uncovered_one_is_reported(self):
        rows = [{'key': 'k1', 'outputs': {'T0': {'text_sha256': 'a'}, 'N0': {'text_sha256': 'b'}, 'D7Q8': {'text_sha256': 'a'},
                                          'D7Q4': {'text_sha256': 'b'}, 'D18Q8': {'text_sha256': 'c'}}},
                {'key': 'k2', 'outputs': {'T0': {'text_sha256': 'd'}, 'D7Q8': {'text_sha256': 'd'}}}]
        prior = {('k1', 'T0'): {'class': 'correct', 'facts': 'kept', 'fluency': None, 'note': 'faithful'},
                 ('k1', 'N0'): {'class': 'minor', 'facts': 'lost', 'fluency': None, 'note': 'a pizza'},
                 ('k2', 'T0'): {'class': 'correct', 'facts': 'kept', 'fluency': None, 'note': 'faithful'}}
        marks = {('k2', 'D7Q8'): {'class': 'minor', 'facts': 'lost', 'fluency': None, 'note': 'cut'}}
        classified = dict(prior)
        classified.update(marks)
        out, missing = core.inherit_classes(rows, classified, ('D7Q8', 'D7Q4', 'D18Q8'))
        self.assertEqual(missing, ['k1 D18Q8'])
        self.assertEqual(out[('k1', 'D7Q8')], {'class': 'correct', 'facts': 'kept', 'fluency': None, 'note': 'faithful',
                                               'source': 'same text as T0'})
        self.assertEqual(out[('k1', 'D7Q4')]['class'], 'minor')
        self.assertEqual(out[('k1', 'D7Q4')]['source'], 'same text as N0')
        self.assertEqual(out[('k2', 'D7Q8')]['source'], 'mark')            # the mark wins over the text of T0
        self.assertEqual(out[('k2', 'D7Q8')]['class'], 'minor')
        self.assertNotIn(('k2', 'D7Q4'), out)                              # an arm without an output on the row
        self.assertEqual(core.inherit_classes(rows, prior, ('D7Q8', 'D7Q4', 'D18Q8'))[1],
                         ['k1 D18Q8'])                              # k2 D7Q8 has the text of T0 there
        self.assertEqual(core.inherit_classes(rows, {}, ('D7Q8',)), ({}, ['k1 D7Q8', 'k2 D7Q8']))

    def test_the_prior_classes_are_bound_to_the_text_they_were_read_on(self):
        import json
        item = {'class': 'correct', 'facts': 'kept', 'fluency': None, 'note': 'faithful', 'text_sha256': 'a'}
        other = dict(item, **{'class': 'minor', 'facts': 'lost', 'text_sha256': 'b'})
        sheet = [{'key': 'k1', 'outputs': {'T0': {'text_sha256': 'a'}, 'N0': {'text_sha256': 'b'},
                                          'D7Q8': {'text_sha256': 'a'}, 'D7Q4': {'text_sha256': 'b'},
                                          'D18Q8': {'text_sha256': 'c'}}}, {'key': 'k2', 'outputs': {}}]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'review.json'
            path.write_text(json.dumps({'rows': [{'key': 'k1', 'systems': {'T0': item, 'N0': other}}]}),
                            encoding='utf-8')
            with mock.patch.object(analyze, 'PRIOR_REVIEW', path):
                prior = analyze.prior_classes(sheet)
                self.assertEqual(prior, {('k1', 'T0'): item, ('k1', 'N0'): other})
                self.assertEqual(analyze.dense_classes(sheet, prior, {}), {})          # no marks, no dense classes
                with self.assertRaises(RuntimeError):
                    analyze.prior_classes([{'key': 'k1', 'outputs': {'T0': {'text_sha256': 'b'}}}])
                with self.assertRaises(SystemExit):                                 # not on the sheet, or not a dense arm
                    analyze.dense_classes(sheet, prior, {('k9', 'D7Q8'): {'class': 'correct'}})
                with self.assertRaises(SystemExit):
                    analyze.dense_classes(sheet, prior, {('k1', 'T0'): {'class': 'correct'}})
                with self.assertRaises(SystemExit):                                 # an output nothing classifies
                    analyze.dense_classes(sheet, prior, {('k1', 'D7Q8'): {'class': 'correct'}})
                read = {'class': 'correct', 'facts': 'kept', 'fluency': None, 'note': 'faithful'}
                classes = analyze.dense_classes(
                    sheet, prior, {('k1', 'D7Q8'): read, ('k1', 'D18Q8'): dict(read, **{'class': 'minor'})})
                self.assertEqual(classes[('k1', 'D7Q8')]['source'], 'mark')
                self.assertEqual(classes[('k1', 'D7Q4')]['source'], 'same text as N0')
                self.assertEqual(classes[('k1', 'D18Q8')]['class'], 'minor')

    def test_speed_from_records(self):
        records = [{'generated_tokens': 100, 'predicted_ms': 1000.0, 'prompt_ms': 500.0, 'prompt_tokens': 1000},
                   {'generated_tokens': 50, 'predicted_ms': 500.0, 'prompt_ms': 100.0, 'prompt_tokens': 200}]
        speed = core.speed_from_records(records)
        self.assertEqual(speed['requests'], 2)
        self.assertAlmostEqual(speed['decode_tok_s'], 100.0)
        self.assertAlmostEqual(speed['prefill_ms_per_token'], 0.5)
        self.assertEqual(core.speed_from_records([])['decode_tok_s'], None)

    def test_within(self):
        self.assertTrue(core.within(40.0692831, 40.069283, 1e-5))
        self.assertFalse(core.within(40.07, 40.069283, 1e-5))
        self.assertFalse(core.within(None, 1.0, 1e-5))


class ExperienceTests(unittest.TestCase):
    """The experience record quotes the committed result files; nothing in it is typed by hand."""

    def test_the_record_is_the_committed_text_and_quotes_files_at_their_pins(self):
        import json
        a, c, receipts = experience.load()
        record = experience.record(a, c, receipts)
        self.assertEqual(tuple(record), tuple(experience.r8_common.EXPERIENCE_FIELDS))
        text = experience.r8_common.experience(record)
        committed = (ROOT / 'docs/research/r39-d01/experience/r39-d01-dense-reference-comparison-20261220.yaml'
                     ).read_text(encoding='utf-8')
        self.assertEqual(text, committed)
        self.assertIn('+2.418 [+1.441, +3.529] zh-my and +3.689 [+1.069, +5.258] my-zh', text)
        self.assertIn('11 of the 12 minor rows of 7B-Q8 and 11 of the 12 of 7B-Q4', text)
        self.assertIn('52 / 12 / 0 against N0 43 / 17 / 4 and T0 58 / 6 / 0', text)
        self.assertIn(receipts['native']['D7Q8']['identity']['prompts_receipt_sha256'], text)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'analysis.json'
            path.write_text('{}', encoding='utf-8')
            with self.assertRaises(RuntimeError):                     # not the file the record quotes
                experience.pinned('analysis.json', experience.ANALYSIS[1], folder)
            # a working tree on Windows may hold the committed bytes with CRLF line endings: same file
            import hashlib
            path.write_bytes(b'{"a": 1}\n')
            lf = hashlib.sha256(b'{"a": 1}\n').hexdigest()
            self.assertEqual(experience.pinned('analysis.json', lf, folder), {'a': 1})
            path.write_bytes(b'{"a": 1}\r\n')
            self.assertEqual(experience.pinned('analysis.json', lf, folder), {'a': 1})
            path.write_bytes(b'{"a": 2}\r\n')
            with self.assertRaises(RuntimeError):                     # another content, CRLF or not
                experience.pinned('analysis.json', lf, folder)
        changed = json.loads(json.dumps(a))
        for pair in changed['paired']:
            changed['paired'][pair]['corpus']['ci95'] = [-9.0, 9.0]
        with self.assertRaises(RuntimeError):                         # would say above N0 with an interval holding zero
            experience.record(changed, c, receipts)
        for pair in changed['paired']:
            changed['paired'][pair]['corpus']['ci95'] = [1.0, 2.0]
        with self.assertRaises(RuntimeError):                         # would say 1.8B is level with N0
            experience.record(changed, c, receipts)


if __name__ == '__main__':
    unittest.main()
