import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
for rel in ('scripts/r38_r4/l02', 'scripts/r38_r6/a01'):
    sys.path.insert(0, str(ROOT / rel))

import l02_eval
import teacher_compare

DIRECTIONS = ('my-zh', 'zh-my')
# Reference, teacher, BASE and B01 texts: the teacher is exact everywhere, BASE is close,
# B01 is exact only on the second pattern.
TEXTS = [('the cat sat on the mat number 7', 'the cat sat on the mat number 7', 'a cat sat on a mat number 7',
          'a cat sat on the mat number 7'),
         ('a red car stopped there', 'a red car stopped there', 'a red car stopped here', 'a red car stopped there')]


def pattern(index):
    """Alternates over the probe rows and over the even-indexed generation rows alike."""
    return (index // 2) % 2


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')


class TeacherCompareTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for target, value in (('ROOT', root), ('TEACHER', 'teacher-batch')):
            patcher = mock.patch.object(teacher_compare, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(teacher_compare.b01_worker, 'PANEL', root)
        patcher.start()
        self.addCleanup(patcher.stop)
        # As in the real panel: a development row's token record covers prompt and
        # reference, a generation row's (same prompt, same group) covers the prompt only.
        probe = [{'ids': [1, 2, 3, 4], 'start': 2,
                  'direction': DIRECTIONS[i // 16], 'group': 'g%d' % i,
                  'reference': TEXTS[pattern(i)][0], 'reference_tokens': 7,
                  'token_record_sha256': 'probe-%02d' % i} for i in range(32)]
        generation = [dict(probe[16 * (i // 8) + 2 * (i % 8)], ids=[1, 2], start=2,
                           token_record_sha256='gen-%02d' % i) for i in range(16)]
        write(root / 'panel.json', {'rows': {'probe': probe, 'generation': generation}})
        records = []
        for index, row in enumerate(probe):
            text = TEXTS[pattern(index)][1]
            records.append({'kind': 'dev', 'direction': row['direction'], 'group': row['group'],
                            'token_record_sha256': row['token_record_sha256'], 'text': text,
                            'text_sha256': teacher_compare.text_sha256(text), 'generated_tokens': 9,
                            'prompt_tokens': 2, 'finish': 'eos', 'predicted_ms': 1000.0,
                            **l02_eval.score_texts(text, row['reference'])})
        records.append({'kind': 'train', 'text': 'unscored training row', 'chrfpp': 99.0})
        write(root / 'teacher-batch' / 'teacher-panel-v100-only.json', {'records': records})
        write(root / 'teacher-batch' / 'worker_receipt.json', {
            'rows': {'dev': 32, 'train': 1}, 'dev_rows_scored': 32,
            'dev_teacher_outputs_are_diagnostic_only': True, 'panel_sha256': 'p' * 64, 'teacher': {}})
        self.index = {row['token_record_sha256']: 16 * (i // 8) + 2 * (i % 8)
                      for i, row in enumerate(generation)}
        self.generation = root / 'gen-batch'
        for arm, column in (('BASE', 2), ('B01', 3)):
            for index, row in enumerate(generation):
                hypothesis = ' ' + TEXTS[pattern(self.index[row['token_record_sha256']])][column]
                write(self.generation / arm / ('gen-%02d.result.json' % index), {
                    'token_record_sha256': row['token_record_sha256'], 'direction': row['direction'],
                    'group': row['group'], 'hypothesis': hypothesis,
                    **l02_eval.score_texts(hypothesis, row['reference']),
                    'generated_tokens': 8, 'eos': True, 'capped': False})
        write(self.generation / 'worker_receipt.json', {
            'decoder': 'kv', 'checkpoint_step': 128, 'checkpoint_sha256': 'c' * 64})

    def run_main(self, *argv):
        with mock.patch.object(sys, 'argv', ['teacher_compare.py'] + list(argv)):
            with contextlib.redirect_stdout(io.StringIO()):
                teacher_compare.main()
        return self.generation.parent / argv[0]

    def test_rows_are_compared_like_for_like_and_raw_text_stays_in_the_v100_only_file(self):
        out = self.run_main('derived', 'gen-batch')
        result = json.loads((out / 'teacher-compare.json').read_text(encoding='utf-8'))
        self.assertEqual(result['development_rows']['all_32']['my-zh']['rows'], 16)
        self.assertEqual(result['development_rows']['generation_16']['my-zh']['rows'], 8)
        exact = l02_eval.score_texts(TEXTS[0][0], TEXTS[0][0])['chrfpp']
        self.assertEqual(result['development_rows']['all_32']['my-zh']['mean_chrfpp'], exact)
        summary = result['generation']['gen-batch']['my-zh']
        self.assertEqual((summary['rows'], summary['teacher_above_base'], summary['teacher_below_base']),
                         (8, 8, 0))
        self.assertEqual(summary['teacher_above_b01'], 4)   # above B01 where B01 is not exact
        report = json.loads((out / 'teacher-compare-gen-batch.json').read_text(encoding='utf-8'))
        self.assertEqual([r['same_text_teacher_b01'] for r in report['rows'][:2]], [False, True])
        self.assertTrue(all(r['b01_minus_base'] > 0 for r in report['rows']))
        self.assertEqual(report['rows'][1]['teacher_minus_b01'], 0.0)
        self.assertGreater(report['rows'][0]['teacher_minus_b01'], 0.0)
        # A leading space in the student text does not move the score.
        row = report['rows'][0]
        self.assertEqual(row['BASE']['chrfpp'], l02_eval.score_texts(' ' + TEXTS[0][2], TEXTS[0][0])['chrfpp'])
        self.assertEqual(row['teacher']['chrfpp'], exact)
        self.assertTrue(all(not ({'text', 'hypothesis', 'reference'} & set(record))
                            for record in report['rows']))
        raw = json.loads((out / 'teacher-compare-gen-batch-v100-only.json').read_text(encoding='utf-8'))
        self.assertEqual(raw[0]['reference'], TEXTS[0][0])
        self.assertEqual(sorted(raw[0]), ['B01', 'BASE', 'direction', 'index', 'reference',
                                          'teacher', 'token_record_sha256'])
        with self.assertRaises(SystemExit):
            self.run_main('derived', 'gen-batch')  # no replay of the output directory

    def test_a_teacher_record_that_does_not_reproduce_its_score_is_refused(self):
        path = self.generation.parent / 'teacher-batch' / 'teacher-panel-v100-only.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        data['records'][0]['chrfpp'] += 1.0
        write(path, data)
        with self.assertRaisesRegex(ValueError, 'does not reproduce'):
            self.run_main('derived', 'gen-batch')

    def test_generation_rows_must_be_development_rows(self):
        path = teacher_compare.b01_worker.PANEL / 'panel.json'
        panel = json.loads(path.read_text(encoding='utf-8'))
        panel['rows']['generation'][0]['group'] = 'not-a-development-row'
        write(path, panel)
        with self.assertRaisesRegex(ValueError, 'not a development prompt'):
            self.run_main('derived', 'gen-batch')


if __name__ == '__main__':
    unittest.main()
