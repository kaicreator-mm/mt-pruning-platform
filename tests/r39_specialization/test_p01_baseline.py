"""R39-R1 P01: the dense baseline of the two models (scripts/r39_specialization/p01_baseline/)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parents[1] / 'scripts' / 'r39_specialization'
for _p in (HERE.parents[1], NODES, NODES / 'p01_baseline', HERE.parents[1] / 'scripts' / 'r38_r4' / 'l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import p01_scores  # noqa: E402
import p01_budget  # noqa: E402
import common  # noqa: E402
import p01_hf  # noqa: E402
import l02_eval  # noqa: E402
import p01_node  # noqa: E402
import p01_identity  # noqa: E402

REF = 'အပြင်မှာ မိုးဖွဲဖွဲ စရွာနေပြီ၊ အပြင်ထွက်ရင် ထီးယူသွားဖို့ နော်။'
OUT = 'အပြင်မှာ မိုးဖွဲဖွဲ စရွာနေပြီ၊ အပြင်ထွက်ရင် ထီးယူသွားပါ။'


def record(key, direction='zh-my', text=OUT, reference=REF, screen=False, **changes):
    row = {'key': key, 'direction': direction, 'text': text, 'text_reference': reference, 'screen': screen,
           'prompt_tokens': 50, 'new_tokens': 21, 'finish': 'eos', 'end_token': 120020, 'prefill_s': 0.05,
           'decode_s': 2.0, 'wall_s': 2.1}
    row.update(changes)
    return p01_scores.score(row, reference)


class Budget(unittest.TestCase):
    def test_the_slope_is_twice_the_largest_ratio_and_covers_every_fit_pair(self):
        k, largest = p01_budget.slope([6, 19, 50, 90], [94, 161, 456, 825])
        self.assertEqual((k, round(largest, 2)), (32, 15.67))
        self.assertEqual(p01_budget.slope([], [])[0], 1)
        self.assertEqual(p01_budget.slope([62, 192, 425], [5, 17, 34])[0], 1)
        for source, target in zip([6, 19, 50, 90], [94, 161, 456, 825]):
            self.assertLessEqual(target, p01_budget.budget(source, k))

    def test_the_budget_has_a_base_a_slope_and_a_ceiling(self):
        self.assertEqual(p01_budget.budget(0, 32), p01_budget.BASE)
        self.assertEqual(p01_budget.budget(13, 32), 64 + 416)
        self.assertEqual(p01_budget.budget(1000, 32), p01_budget.CEILING)
        self.assertEqual(p01_budget.quantile([1, 2, 3, 4], 0.5), 2)
        self.assertIsNone(p01_budget.quantile([], 0.5))


class Flags(unittest.TestCase):
    def test_backticks_and_stuck_words(self):
        self.assertTrue(p01_scores.wrapped_in_backticks('`译文`'))
        self.assertFalse(p01_scores.wrapped_in_backticks('``'))
        self.assertFalse(p01_scores.wrapped_in_backticks('译文'))
        self.assertEqual(p01_scores.longest_run('abc de ကျွန်တော် ရန်ကုန်'), 9)
        run_of = 'က' * 30
        self.assertTrue(p01_scores.stuck_words('a ' + run_of, 'က ခ ဂ'))
        self.assertFalse(p01_scores.stuck_words('a ' + run_of, run_of))
        self.assertFalse(p01_scores.stuck_words('a ' + 'က' * 16, 'က ခ'))

    def test_a_record_is_scored_against_its_reference(self):
        row = record('k1')
        self.assertAlmostEqual(row['chrfpp'], l02_eval.chrfpp(OUT, REF))
        self.assertEqual((row['wrapped_in_backticks'], row['stuck_words'], row['digit_multiset_diff']), (False, False, False))
        self.assertFalse(record('k2', text='`' + OUT + '`', reference=OUT)['stuck_words'])
        self.assertTrue(record('k3', text='`' + OUT + '`')['wrapped_in_backticks'])
        self.assertEqual(record('k4', direction='my-zh', text='a' * 40, reference='好了')['stuck_words'], False)

    def test_the_corpus_score_is_the_sentence_score_of_one_row(self):
        statistics = p01_scores.segment_statistics(OUT, REF)
        self.assertAlmostEqual(p01_scores.corpus_chrfpp([statistics]), l02_eval.chrfpp(OUT, REF), places=9)
        self.assertAlmostEqual(p01_scores.corpus_chrfpp([statistics, statistics]), l02_eval.chrfpp(OUT, REF), places=9)

    def test_how_a_row_ended(self):
        self.assertEqual(p01_hf.finish_of([5, 120020], 300, [120020]), ('eos', 120020))
        self.assertEqual(p01_hf.finish_of([5, 4] * 10, 20, [120020]), ('budget', None))
        self.assertEqual(p01_hf.finish_of([5], 20, [120020]), ('other', None))
        self.assertEqual(p01_hf.as_list([1, 2]), [1, 2])
        self.assertEqual(p01_hf.as_list(7), [7])


class Tables(unittest.TestCase):
    def test_a_table_counts_scores_flags_and_speed(self):
        rows = [record('a', screen=True), record('b', text='`x`', reference='y', finish='budget', new_tokens=30, decode_s=3.0),
                record('c', direction='my-zh', text='好了。', reference='好了。')]
        table = p01_scores.table([r for r in rows if r['direction'] == 'zh-my'])
        self.assertEqual((table['rows'], table['ended_by_the_end_token'], table['hit_the_budget']), (2, 1, 1))
        self.assertEqual((table['wrapped_in_backticks'], table['new_tokens']), (1, 51))
        self.assertAlmostEqual(table['decode_tokens_per_second'], (20 + 29) / 5.0)
        self.assertEqual(table['chrfpp_sentence_mean'], (rows[0]['chrfpp'] + rows[1]['chrfpp']) / 2)
        tables = p01_scores.tables(rows)
        self.assertEqual((tables['all']['my-zh']['rows'], tables['screen']['my-zh']['rows'], tables['screen']['zh-my']['rows']), (1, 0, 1))
        self.assertEqual(tables['screen']['my-zh'], {'rows': 0})


class Published(unittest.TestCase):
    def test_the_published_dev192_numbers_are_read_by_hash_and_native200_is_not(self):
        before = p01_node.published()
        d18 = before['dev192']['D18Q8']['zh-my']
        self.assertEqual((d18['rows'], d18['eos'], d18['capped'], d18['backtick_wrapped']['rows']), (96, 86, 10, 6))
        self.assertAlmostEqual(d18['chrfpp_mean'], 32.536221092369566)
        self.assertEqual(before['dev192']['D7Q8']['zh-my']['capped'], 27)
        self.assertEqual(before['screen64']['D7Q8']['zh-my']['rows'], 32)
        self.assertEqual(before['speed']['D18Q8']['dev192']['requests'], 192)
        self.assertNotIn('native200', json.dumps(before))


def identity_of(model, **changes):
    own = {'weights_status': 'VERIFIED', 'weights_bytes': 1, 'tokenizer_files_status': 'VERIFIED', 'pins_from': 'test',
           'tokenizer_against_r39_d01': {'status': 'IDENTICAL'},
           'config': {'agreement': {'layers': True, 'width': True, 'vocabulary': True, 'context_stated': {}},
                      'decoding_differences': {}}}
    own.update(changes)
    return {'models': {model: own}, 'gguf': {arm: {'status': 'VERIFIED'} for arm in ('D18Q8', 'D7Q8', 'D7Q4')},
            'native_runtime': {'status': 'VERIFIED'}}


def run_of(arm, rows=192):
    per = rows // 2
    table = {'rows': per, 'hit_the_budget': 0, 'ended_by_the_end_token': per, 'chrfpp_sentence_mean': 30.0, 'chrfpp_corpus': 31.0,
             'wrapped_in_backticks': 0, 'stuck_words': 0, 'longest_run_mean': 9.0, 'reference_longest_run_mean': 9.0}
    return {'tables': {'all': {'zh-my': dict(table), 'my-zh': dict(table)}, 'screen': {}}, 'speed': {}, 'decoding': {},
            'quantization': None, 'environment': {}, 'records': {'sha256': 'a' * 64}, 'panel': {'rows': rows, 'end_tokens_seen': {}},
            'budget': {'sha256': 'b' * 64, 'slopes': {'zh-my': {'dev192_budget': {'min': 1, 'p50': 2, 'max': 3}},
                                                     'my-zh': {'dev192_budget': {'min': 1, 'p50': 2, 'max': 3}}}}}


class Node(unittest.TestCase):
    def test_a_model_qualifies_check_by_check(self):
        identity = identity_of('hy-mt3-1.8b')
        self.assertTrue(all(p01_node.checks('hy-mt3-1.8b', identity, {'hf18-fp16': run_of('hf18-fp16')}).values()))
        smoke = {'hf18-fp16': run_of('hf18-fp16', rows=4)}
        self.assertIn('baseline_recorded_in_both_directions', [k for k, v in p01_node.checks('hy-mt3-1.8b', identity, smoke).items() if not v])
        other = identity_of('hy-mt3-1.8b', weights_status='NOT_VERIFIED')
        self.assertFalse(p01_node.checks('hy-mt3-1.8b', other, {})['hf_weights_verified'])
        report = p01_node.model_report('hy-mt3-1.8b', identity, {'hf18-fp16': run_of('hf18-fp16')}, p01_node.published())
        self.assertTrue(report['qualified'])
        control = report['truncation_control']['hf18-fp16']['zh-my']
        self.assertEqual((control['native_r39_d01']['hit_the_cap'], control['hf_registered_budget']['hit_the_budget']), (10, 0))
        self.assertEqual(report['backticks_and_stuck_words']['hf18-fp16']['zh-my']['wrapped_in_backticks_native'], 6)

    def test_the_receipt_passes_when_one_model_qualifies_and_names_the_other(self):
        tmp = tempfile.TemporaryDirectory()
        original = common.RESULTS
        common.RESULTS = Path(tmp.name)
        try:
            common.write_new(common.RESULTS / 'P01' / 'budget.json', {'status': 'REGISTERED_BEFORE_GENERATION', 'recorded_at': 'x',
                                                                     'code_commit': 'y', 'rule': 'z'})
            common.write_new(common.RESULTS / 'P01' / 'identity.json', dict(identity_of('hy-mt3-1.8b'), models={
                **identity_of('hy-mt3-1.8b')['models'],
                'hy-mt3-7b': dict(identity_of('hy-mt3-1.8b')['models']['hy-mt3-1.8b'], weights_status='NOT_VERIFIED')}))
            run18 = run_of('hf18-fp16')
            run18['budget']['sha256'] = common.sha256_file(common.RESULTS / 'P01' / 'budget.json')
            common.write_new(common.RESULTS / 'P01' / 'hf18-fp16.worker_receipt.json', run18)
            value, digest = p01_node.run('receipt.json', ['hf18-fp16'])
        finally:
            common.RESULTS = original
        self.assertEqual((value['status'], value['qualified_models']), ('PASS', ['hy-mt3-1.8b']))
        self.assertFalse(value['models']['hy-mt3-7b']['qualified'])
        self.assertIn('hf_weights_verified', value['models']['hy-mt3-7b']['failed_checks'])
        self.assertEqual(common.sha256_file(Path(tmp.name) / 'P01' / 'receipt.json'), digest)
        tmp.cleanup()


    def test_the_tables_are_read_again_from_the_stored_rows_when_they_are_at_hand(self):
        tmp = tempfile.TemporaryDirectory()
        original = common.RESULTS
        common.RESULTS = Path(tmp.name) / 'results'
        try:
            common.write_new(common.RESULTS / 'P01' / 'budget.json', {'status': 'REGISTERED_BEFORE_GENERATION', 'recorded_at': 'x',
                                                                     'code_commit': 'y', 'rule': 'z'})
            common.write_new(common.RESULTS / 'P01' / 'identity.json', dict(identity_of('hy-mt3-1.8b'), models={
                **identity_of('hy-mt3-1.8b')['models'],
                'hy-mt3-7b': dict(identity_of('hy-mt3-1.8b')['models']['hy-mt3-1.8b'], weights_status='NOT_VERIFIED')}))
            data = common.canonical([record('k%d' % n, direction=common.DIRECTIONS[n % 2]) for n in range(4)]) + b'\n'
            (Path(tmp.name) / 'records.json').write_bytes(data)
            run18 = run_of('hf18-fp16')
            run18['budget']['sha256'] = common.sha256_file(common.RESULTS / 'P01' / 'budget.json')
            run18['records'] = {'location': tmp.name, 'sha256': common.sha(data)}
            common.write_new(common.RESULTS / 'P01' / 'hf18-fp16.worker_receipt.json', run18)
            value, _ = p01_node.run('receipt.json', ['hf18-fp16'])
        finally:
            common.RESULTS = original
        # the tables come from the four stored rows, not from the panel count of the worker receipt
        self.assertIn('baseline_recorded_in_both_directions', value['models']['hy-mt3-1.8b']['failed_checks'])
        self.assertEqual(value['arms']['hf18-fp16']['rows'], 192)
        tmp.cleanup()


class Identity(unittest.TestCase):
    def test_a_file_against_its_pin(self):
        tmp = tempfile.TemporaryDirectory()
        path = Path(tmp.name) / 'f.bin'
        path.write_bytes(b'hello')
        expected = {'bytes': 5, 'sha256': common.sha(b'hello'), 'git_blob_sha1': None}
        self.assertEqual(p01_identity.check_file(path, expected)['status'], 'VERIFIED')
        self.assertEqual(p01_identity.check_file(path, dict(expected, bytes=4))['status'], 'MISMATCH')
        blob = {'bytes': 5, 'sha256': None, 'git_blob_sha1': p01_identity.verify_hf.blob_sha1(path)}
        self.assertEqual(p01_identity.check_file(path, blob)['status'], 'VERIFIED')
        self.assertEqual(p01_identity.check_file(Path(tmp.name) / 'missing', expected), {'status': 'MISSING'})
        tmp.cleanup()

    def test_only_the_files_of_the_revision_are_expected(self):
        import hashlib
        data = b'{"a": 1}\n'
        blob = hashlib.sha1(b'blob %d\x00' % len(data) + data).hexdigest()
        listing = {'model.safetensors': {'size': len(data), 'lfs': {'oid': common.sha(data)}, 'oid': None},
                   'config.json': {'size': len(data), 'lfs': None, 'oid': blob}}
        original = p01_identity.hf_listing
        p01_identity.hf_listing = lambda repo, revision: (listing, None, 1)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / 'model').mkdir()
                for name in listing:
                    (Path(tmp) / 'model' / name).write_bytes(data)
                whole = p01_identity.hf_weights(tmp, 'model', 'r', 'v', '/nonexistent')
                (Path(tmp) / 'model' / 'config.json').unlink()
                lacking = p01_identity.hf_weights(tmp, 'model', 'r', 'v', '/nonexistent')
        finally:
            p01_identity.hf_listing = original
        self.assertEqual((whole['weights_status'], whole['tokenizer_files_status']), ('VERIFIED', 'VERIFIED'))
        self.assertIn('model-00001-of-00004.safetensors', whole['not_in_revision'])
        self.assertNotIn('model-00001-of-00004.safetensors', whole['weights'])
        self.assertEqual((lacking['tokenizer_files_status'], lacking['tokenizer_files']['config.json']['status']), ('NOT_VERIFIED', 'MISSING'))


if __name__ == '__main__':
    unittest.main()
