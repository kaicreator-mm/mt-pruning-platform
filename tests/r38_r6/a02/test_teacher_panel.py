import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for rel in ('scripts/r38_r4/l02', 'scripts/r38_r6/a02'):
    sys.path.insert(0, str(ROOT / rel))

import teacher_panel


def panel():
    return {'rows': {
        'probe': [{'ids': [1, 2, 3, 4, 5, 6], 'start': 3, 'direction': 'my-zh', 'group': 'g1',
                   'reference': 'x', 'reference_tokens': 2, 'token_record_sha256': 'p1'},
                  {'ids': [7, 8, 9], 'start': 3, 'direction': 'zh-my', 'group': 'g2',
                   'reference': 'y' * 200, 'reference_tokens': 150, 'token_record_sha256': 'p2'}],
        'train': [{'ids': list(range(10)), 'start': 4, 'direction': 'zh-my', 'group': 't1',
                   'token_record_sha256': 't1'},
                  {'ids': list(range(10)), 'start': 4, 'direction': 'zh-my', 'group': 't1',
                   'token_record_sha256': 't1'},
                  {'ids': list(range(20, 30)), 'start': 5, 'direction': 'my-zh', 'group': 't2',
                   'token_record_sha256': 't2'}]}}


class TeacherPanelTests(unittest.TestCase):
    def test_rows_follow_the_student_cap_and_skip_repeated_training_rows(self):
        development, training = teacher_panel.build_rows(panel())
        self.assertEqual([r['cap'] for r in development], [64, 192])
        self.assertEqual(development[0]['prompt_ids'], [1, 2, 3])
        self.assertEqual([r['token_record_sha256'] for r in training], ['t1', 't2'])
        self.assertEqual([r['cap'] for r in training], [70, 69])
        self.assertTrue(all(r['reference'] is None for r in training))

    def test_context_bound_is_enforced(self):
        wide = panel()
        wide['rows']['train'][0].update(ids=list(range(2030)), start=2030)
        with self.assertRaisesRegex(ValueError, 'context'):
            teacher_panel.build_rows(wide)
        empty = panel()
        empty['rows']['probe'][0]['start'] = 0
        with self.assertRaisesRegex(ValueError, 'context'):
            teacher_panel.build_rows(empty)

    def test_server_command_is_the_frozen_profile(self):
        command = teacher_panel.server_command(41234)
        for flag, value in (('--n-gpu-layers', '99'), ('--n-cpu-moe', '40'), ('--threads', '16'),
                            ('--temp', '0'), ('--top-k', '1'), ('--top-p', '1'), ('--seed', '0'),
                            ('--parallel', '1'), ('--cache-type-k', 'f16'), ('--port', '41234')):
            self.assertEqual(command[command.index(flag) + 1], value, flag)
        self.assertEqual(command[0], str(teacher_panel.BINARY))
        self.assertEqual(command[command.index('--model') + 1], str(teacher_panel.MODEL))

    def test_summary_and_redaction(self):
        records = [
            {'kind': 'dev', 'direction': 'my-zh', 'finish': 'eos', 'generated_tokens': 5,
             'chrfpp': 10.0, 'digit_multiset_diff': False, 'text': 'a', 'tokens': [1]},
            {'kind': 'dev', 'direction': 'my-zh', 'finish': 'length', 'generated_tokens': 64,
             'chrfpp': 30.0, 'digit_multiset_diff': True, 'text': 'b', 'tokens': [2]},
            {'kind': 'train', 'direction': 'zh-my', 'finish': 'eos', 'generated_tokens': 7,
             'text': 'c', 'tokens': [3]}]
        summary = teacher_panel.summarize(records)
        self.assertEqual(summary['dev:my-zh'], {'rows': 2, 'eos': 1, 'capped': 1, 'generated_tokens': 69,
                                                'chrfpp_mean': 20.0, 'digit_errors': 1})
        self.assertEqual(summary['train:zh-my'], {'rows': 1, 'eos': 1, 'capped': 0, 'generated_tokens': 7})
        redacted = teacher_panel.redact(records)
        self.assertTrue(all('text' not in r and 'tokens' not in r for r in redacted))
        self.assertEqual([r['chrfpp'] for r in redacted[:2]], [10.0, 30.0])


if __name__ == '__main__':
    unittest.main()
