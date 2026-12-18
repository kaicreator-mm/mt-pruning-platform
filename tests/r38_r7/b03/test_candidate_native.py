"""The B03 native screen on toy files: the candidate receipt gates the worker, the analysis
pairs every candidate against N0 on the SCREEN-64 rows, and the bound review carries the
stage. Mechanism checks, not measurements."""
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r7', 'scripts/r38_r7/a03', 'scripts/r38_r7/a01', 'scripts/r38_r7/b02',
           'scripts/r38_r7/b01', 'scripts/r38_r7/b03', 'scripts/r38_r7/l01', 'scripts/r38_r7/n01',
           'scripts/r38_r7/a02', 'scripts/r38_r6_1', 'scripts/r38_r6/f01', 'scripts/r38_r6/b01',
           'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import analyze_baselines
import analyze_run
import candidate_analyze
import candidate_build
import candidate_worker
import panels
import review_screen

PANEL_SHA = 'panel-sha'
BATCH = candidate_worker.BATCHES['native'] % 1


def screen_rows():
    return [{'group': 'g%02d' % i, 'panel': list(panels.PANELS)[i % 4],
             'direction': 'my-zh' if i < 32 else 'zh-my', 'token_record_sha256': '%064d' % (7 * i + 1),
             'semantic_family': 'f%02d' % (i % 16), 'screen': True, 'reference': 'reference %d' % i}
            for i in range(64)]


def score(arm, row):
    """E1 one chrF++ point above N0 everywhere; B4 half a point below in my-zh and above in zh-my."""
    return {'E1': 41.0, 'B4': 40.5 if row['direction'] == 'zh-my' else 39.5}.get(arm, 40.0)


def native_batch(root, batch, arms, rows, commit='abc'):
    """A finished native batch of `arms` on `rows`, as the native worker writes it."""
    source = root / batch
    for arm in arms:
        (source / arm).mkdir(parents=True)
        records = [{'token_record_sha256': row['token_record_sha256'], 'chrfpp': score(arm, row),
                    'finish': 'eos', 'generated_ids_sha256': '%s|%s' % (arm, row['token_record_sha256']),
                    'generated_tokens': 5} for row in rows]
        (source / arm / 'records.json').write_text(json.dumps(records), encoding='utf-8')
        (source / arm / 'raw-v100-only.json').write_text(
            json.dumps([{'text': 'the output of %s on %s' % (arm, row['group'])} for row in rows]),
            encoding='utf-8')
    receipt = source / 'worker_receipt.json'
    receipt.write_text(json.dumps({'panel_sha256': PANEL_SHA, 'source_commit': commit,
                                   'row_keys': [row['token_record_sha256'] for row in rows],
                                   'arms': {arm: {} for arm in arms}}), encoding='utf-8')
    source.with_name(batch + '.chain_receipt.json').write_text(json.dumps({
        'status': 'CHAIN_TERMINAL', 'worker_receipt_sha256': hashlib.sha256(receipt.read_bytes()).hexdigest()}),
        encoding='utf-8')


def candidate_receipt(status=candidate_build.STATUS):
    return {'status': status, 'arms': {
        'E1': {'file': 'e1.gguf', 'sha256': hashlib.sha256(b'e1-bytes').hexdigest(),
               'bytes_compared': 8, 'bytes_changed': 8, 'checks': {'a': True}, 'meaning': 'K64_E1'}}}


class CandidateWorkerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        patcher = mock.patch.object(candidate_worker, 'ROOT', Path(folder.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.folder = candidate_worker.candidate_dir(1)
        self.folder.mkdir()

    def write(self, facts, content=b'e1-bytes'):
        (self.folder / 'candidate.json').write_text(json.dumps(facts), encoding='utf-8')
        (self.folder / 'e1.gguf').write_bytes(content)

    def test_registration(self):
        self.assertEqual((candidate_worker.BATCHES, candidate_worker.LEASES, candidate_worker.ARMS),
                         ({'native': 'r38-r7-b03-native-v%d'}, {'native': (170, 9900)}, ('N0', 'E1', 'B4', 'E2')))
        self.assertLessEqual(candidate_worker.LEASES['native'][0], 180)

    def test_the_build_receipt_must_match_its_files(self):
        self.write(candidate_receipt())
        self.assertEqual(sorted(candidate_worker.built(1)['arms']), ['E1'])
        self.write(candidate_receipt(), b'e1-byteZ')
        with self.assertRaisesRegex(RuntimeError, 'candidate file drift'):
            candidate_worker.built(1)
        self.write(candidate_receipt('NO_CANDIDATE_PROPOSED'))
        with self.assertRaisesRegex(RuntimeError, 'no verified candidate'):
            candidate_worker.built(1)

    def test_the_control_and_the_candidates_share_one_runtime(self):
        self.write(candidate_receipt())
        spec, meaning = candidate_worker.native_spec(1, candidate_worker.built(1))
        flex = candidate_worker.baseline_worker.NATIVE['T1']
        for arm in ('N0', 'E1'):
            for key in ('binary', 'binary_sha256', 'runtime', 'libraries', 'cpu_moe'):
                self.assertEqual(spec[arm][key], flex[key])
            self.assertEqual(spec[arm]['cpu_moe'], 0)
        holder = candidate_worker.common.mw.l02_worker
        self.assertEqual((spec['N0']['model'], spec['N0']['model_sha256']), (holder.MODEL, holder.MODEL_SHA256))
        self.assertEqual((spec['E1']['model'], spec['E1']['model_sha256']),
                         (self.folder / 'e1.gguf', candidate_receipt()['arms']['E1']['sha256']))
        self.assertEqual((meaning['N0'], meaning['E1']), ('K64_FUSION_BASE_NATIVE', 'K64_E1'))

    def test_the_worker_forwards_phase_and_version_first(self):
        args = candidate_worker.build_parser().parse_args(
            ['controller', '--source-commit', 'c', '--version', '1', '--arms', 'N0', 'E1'])
        self.assertEqual(candidate_worker.resolve_batch(args), BATCH)
        self.assertEqual(candidate_worker.forward(args)[:4], ['--phase', 'native', '--version', '1'])
        self.assertEqual(candidate_worker.forward(args)[-3:], ['--arms', 'N0', 'E1'])


class CandidateAnalysisTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.rows = screen_rows()
        for target, values in ((candidate_analyze, dict(ROOT=self.root)),
                               (analyze_baselines, dict(ROOT=self.root, RESAMPLES=20)),
                               (panels, dict(load_panels=lambda version: ({'rows': self.rows},
                                                                           {'panel_sha256': PANEL_SHA}))),
                               (candidate_analyze.b02_analyze, dict(batch_rows=lambda *a, **k: ([
                                   {'chrfpp': score('S0', row), 'capped': False,
                                    'generated_ids_sha256': 'S0|%s' % row['token_record_sha256'],
                                    'hypothesis': 'the output of S0 on %s' % row['group']}
                                   for row in self.rows], 's0-commit')))):
            patcher = mock.patch.multiple(target, **values)
            patcher.start()
            self.addCleanup(patcher.stop)
        native_batch(self.root, BATCH, ('N0', 'E1', 'B4'), self.rows)
        for arm in ('T0', 'T1'):
            native_batch(self.root, 'r38-r7-a03-native-%s-v3' % arm.lower(), (arm,), self.rows, 'a03-commit')

    def test_every_candidate_is_paired_against_n0_on_the_screen_rows(self):
        result, rows, found = candidate_analyze.derive(1, 1, 3, 'abc')
        self.assertEqual((result['stage'], result['screen_rows'], sorted(found)),
                         ('B03', 64, ['B4', 'E1', 'N0', 'S0', 'T0', 'T1']))
        self.assertEqual(sorted(result['results']), ['B4', 'E1'])
        for arm, passed in (('E1', True), ('B4', False)):
            item = result['results'][arm]
            self.assertEqual((item['control'], item['screen_chrf_not_negative']), ('N0', passed))
            self.assertEqual(sorted(item['against']), ['S0', 'T0', 'T1'])
            self.assertEqual(item['paired']['all:my-zh']['pairs'], 32)
        self.assertAlmostEqual(result['results']['E1']['paired']['all:zh-my']['mean_paired_delta'], 1.0)
        self.assertAlmostEqual(result['results']['B4']['paired']['all:my-zh']['mean_paired_delta'], -0.5)
        context = result['context']['N0_minus_S0']['all:my-zh']
        self.assertEqual((context['mean_paired_delta'], context['identical_outputs']), (0.0, 0))
        self.assertEqual(result['context']['N0_minus_T0']['all:zh-my']['identical_outputs'], 0)
        self.assertEqual(len(result['context']), 5)

    def test_a_batch_of_another_commit_or_without_the_control_is_refused(self):
        with self.assertRaisesRegex(SystemExit, 'another panel or commit'):
            candidate_analyze.derive(1, 1, 3, 'zzz')
        shutil.rmtree(self.root / BATCH)
        native_batch(self.root, BATCH, ('E1',), self.rows)
        with self.assertRaisesRegex(SystemExit, 'with its control'):
            candidate_analyze.derive(1, 1, 3, 'abc')

    def test_main_writes_the_result_and_the_texts_once(self):
        with mock.patch.object(sys, 'argv', ['candidate_analyze.py', 'r38-r7-b03-derived-v1', '1', '1', '3',
                                             'abc']):
            self.assertIsNone(candidate_analyze.main())
        out = self.root / 'r38-r7-b03-derived-v1'
        texts = analyze_run.load(out / 'texts-v100-only.json')['rows']
        self.assertEqual((len(texts), sorted(texts[0]['systems'])), (64, ['B4', 'E1', 'N0', 'S0', 'T0', 'T1']))
        self.assertEqual(texts[3]['systems']['N0'], 'the output of N0 on g03')
        self.assertEqual(analyze_run.load(out / 'actual-results.json')['results']['E1']['control'], 'N0')
        with mock.patch.object(sys, 'argv', ['candidate_analyze.py', 'r38-r7-b03-derived-v1', '1', '1', '3',
                                             'abc']), self.assertRaisesRegex(SystemExit, 'no replay'):
            candidate_analyze.main()

    def test_the_bound_review_is_labelled_for_its_stage(self):
        result = analyze_run.load(self.root / 'r38-r7-b03-derived-v1' / 'actual-results.json') if (
            self.root / 'r38-r7-b03-derived-v1').exists() else {'results': {
                'E1': {'control': 'N0', 'screen_chrf_not_negative': True}}, 'stage': 'B03'}
        rows, judgments = [], []
        for index, same in enumerate((True, False)):
            key = '%012d' % index + '0' * 52
            systems, marks = {}, {}
            for arm in ('N0', 'E1'):
                text = 'base %d' % index if arm == 'N0' or same else 'E1 %d' % index
                systems[arm] = {'hypothesis_sha256': review_screen.textutil.sha(text)}
                marks[arm] = {'same_as': 'N0'} if same and arm == 'E1' else {
                    'class': 'major' if arm == 'E1' else 'correct', 'facts': 'lost', 'note': 'toy', 'fluency': None}
            rows.append({'index': index, 'token_record_sha256': key, 'group': 'g%d' % index, 'panel': 'p',
                         'direction': 'my-zh', 'family': 'f%d' % index, 'systems': systems})
            judgments.append({'key': key[:12], 'systems': marks})
        review = review_screen.bind({'rows': judgments, 'reviewer': 'toy', 'limitations': 'toy'},
                                     dict(result, rows=rows, scores={'N0': {}, 'E1': {}}))
        self.assertEqual(review['status'], 'R38_R7_B03_BOUND_SEMANTIC_SCREEN')
        self.assertEqual((review['screens']['E1']['new_major_errors'], review['screens']['E1']['screen_pass']),
                         (1, True))


class GgufLayoutTests(unittest.TestCase):
    """On a host that holds the gguf reader of the pinned build: the layout is the file."""

    def test_offsets_are_absolute_file_bytes(self):
        gguf_py = candidate_worker.common.mw.l02_worker.GGUF_PY
        if gguf_py.is_dir() and str(gguf_py) not in sys.path:
            sys.path.insert(0, str(gguf_py))
        try:
            import numpy as np
            import gguf
        except ImportError:
            self.skipTest('the gguf reader of the pinned build is not installed here')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'toy.gguf'
            writer = gguf.GGUFWriter(str(path), 'toy')
            bias = np.arange(64, dtype=np.float32)
            router = np.arange(64 * 4, dtype=np.float32).reshape(64, 4)
            writer.add_tensor('token_embd.weight', np.zeros((8, 2048), dtype=np.float32))
            writer.add_tensor('blk.3.exp_probs_b', bias)
            writer.add_tensor('blk.3.ffn_gate_inp.weight', router)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            layout = candidate_build.gguf_layout(path)
            raw = path.read_bytes()
        self.assertIn(layout['order'], ('ggml', 'numpy'))
        self.assertEqual(sorted(layout['tensors']),
                         ['blk.3.exp_probs_b', 'blk.3.ffn_gate_inp.weight', 'token_embd.weight'])
        bias, router = layout['tensors']['blk.3.exp_probs_b'], layout['tensors']['blk.3.ffn_gate_inp.weight']
        self.assertEqual((bias['kind'], bias['shape'], bias['nbytes']), ('F32', [64], 256))
        self.assertEqual((sorted(router['shape']), router['nbytes']), ([4, 64], 1024))
        self.assertEqual(raw[bias['offset']:bias['offset'] + 16], np.arange(4, dtype=np.float32).tobytes())
        seventh = candidate_build.row_range(layout, 'blk.3.ffn_gate_inp.weight', 7, 64)
        self.assertEqual((seventh[1], raw[seventh[0]:][:16]),
                         (16, np.arange(28, 32, dtype=np.float32).tobytes()))


if __name__ == '__main__':
    unittest.main()
