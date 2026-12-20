"""R39-DENSE-R1 F01: the SFT of the 1.8B (scripts/r39_specialization/f01_sft/). The training run is exercised
on a tiny model on the CPU where torch is installed."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization', HERE.parents[1] / 'scripts' / 'r39_specialization' / 'f01_sft',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p01_baseline', HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p02_smoke',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'f01_sft'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import f01_gate  # noqa: E402
import f01_node  # noqa: E402
import f01_read  # noqa: E402
import f01_plan  # noqa: E402
import p01_budget  # noqa: E402
import p01_scores  # noqa: E402
import f01_train  # noqa: E402

try:
    import torch
except ImportError:
    torch = None


def synthetic_rows():
    rows = []
    number = 0
    for role, count in (('fit', 40), ('cal', 12), ('dev_probe', 8)):
        for direction in common.DIRECTIONS:
            for n in range(count):
                number += 1
                length = 12 + (number * 7) % 19
                ids = [1] + [3 + (number * 13 + j) % 290 for j in range(length)]
                rows.append({'id': '%s-%s-%d' % (role, direction, n), 'track': 'FT', 'role': role, 'direction': direction,
                             'input_ids': ids, 'labels': [-100] * 6 + ids[6:], 'length': length})
    return rows


class WithoutTorch(unittest.TestCase):
    def test_the_steps_hold_both_directions_in_equal_numbers(self):
        recipe = dict(f01_train.RECIPE, epochs=2, rows_per_direction_per_step=4, max_sequence=64)
        steps = f01_train.steps_of(synthetic_rows(), recipe)
        self.assertEqual(len(steps), 20)                               # min(40, 40) // 4 a step, two epochs
        for step in steps:
            self.assertEqual(sum(r['direction'] == 'zh-my' for r in step), 4)
            self.assertEqual(sum(r['direction'] == 'my-zh' for r in step), 4)
            self.assertTrue(all(r['role'] == 'fit' for r in step))
        zh = [step[:4] for step in steps]
        self.assertTrue(all([r['length'] for r in chunk] == sorted(r['length'] for r in chunk) for chunk in zh))
        self.assertEqual(f01_train.steps_of(synthetic_rows(), recipe), steps)          # the same seed, the same steps

    def test_the_learning_rate_warms_up_then_decays_to_a_tenth(self):
        self.assertAlmostEqual(f01_train.lr_at(0, 100, 10, 1e-4), 1e-5)
        self.assertAlmostEqual(f01_train.lr_at(9, 100, 10, 1e-4), 1e-4)
        self.assertAlmostEqual(f01_train.lr_at(99, 100, 10, 1e-4), 1e-5)
        self.assertGreater(f01_train.lr_at(50, 100, 10, 1e-4), 1e-5)
        self.assertLess(f01_train.lr_at(50, 100, 10, 1e-4), 1e-4)

    def test_the_gate_is_the_one_the_plan_states(self):
        text = json.dumps(f01_plan.GATE)
        for phrase in ('not negative', 'at most one', 'no row becomes major', 'at least one net repair'):
            self.assertIn(phrase, text)
        self.assertEqual(sorted(f01_train.MODULES), ['attention', 'attention-ffn'])
        self.assertIn('down_proj', f01_train.MODULES['attention-ffn'])


@unittest.skipUnless(torch is not None, 'torch is not installed here')
class WithTorch(unittest.TestCase):
    def test_the_training_run_on_a_tiny_model_on_the_cpu(self):
        try:
            from transformers import AutoModelForCausalLM, HunYuanDenseV1Config
        except ImportError:
            self.skipTest('this transformers has no HunYuanDenseV1Config at the top level')
        config = HunYuanDenseV1Config(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128,
                                      bos_token_id=1, eos_token_id=2, pad_token_id=0)

        def loader():
            torch.manual_seed(0)
            return AutoModelForCausalLM.from_config(config)

        rows, facts = synthetic_rows(), {'rows.jsonl': 'a', 'tokens.jsonl': 'b'}
        recipe = dict(f01_train.RECIPE, epochs=2, rows_per_direction_per_step=4, cal_every=4, lr=1e-2, max_sequence=64)
        steps = len(f01_train.steps_of(rows, recipe))
        registered = {'name': 'test', 'recipe': recipe, 'data': {'inputs': facts},
                      'steps': {'total': steps, 'warmup': 1, 'checkpoints': list(range(4, steps + 1, 4))}}
        original_rows, original_results = f01_train.sft_rows, common.RESULTS
        f01_train.sft_rows = lambda root: (rows, facts)
        with tempfile.TemporaryDirectory() as tmp:
            common.RESULTS = Path(tmp)
            common.write_new(common.RESULTS / 'F01' / 'plan-test.json', registered)
            try:
                value = f01_train.train('attention', Path(tmp) / 'run', registered, loader=loader, pad=0, device='cpu')
            finally:
                f01_train.sft_rows, common.RESULTS = original_rows, original_results
        self.assertEqual(value['status'], 'TRAINED')
        self.assertTrue(all(value['checks'].values()), value['checks'])
        self.assertEqual((value['actual_training_updates'], value['modules_wrapped'], value['trainable_parameters'] > 0), (steps, 8, True))
        self.assertEqual(len(value['cal_readings']), 1 + len(registered['steps']['checkpoints']))
        self.assertEqual(value['selected']['step'], min(value['cal_readings'][1:], key=lambda r: r['cal_cross_entropy'])['step'])
        self.assertEqual(value['off']['same_argmax'], value['off']['positions'])
        self.assertEqual(value['reload']['max_abs'], 0.0)


REF = 'အပြင်မှာ မိုးဖွဲဖွဲ စရွာနေပြီ၊ အပြင်ထွက်ရင် ထီးယူသွားဖို့ နော်။'
WORSE = 'မိုး'
BETTER = REF + ' နော်'


def arm(n, text, screen_every=3, family_count=4):
    return [dict(p01_scores.score({'key': 'k%d' % i, 'direction': common.DIRECTIONS[i % 2], 'family': 'f%d' % (i % family_count),
                                   'screen': i % screen_every == 0, 'finish': 'eos', 'new_tokens': 20, 'prompt_ids': [1, 2, 3],
                                   'budget': 300, 'wall_s': 1.0, 'prefill_s': 0.1, 'decode_s': 0.9, 'text': text, 'text_reference': REF}, REF))
            for i in range(n)]


class Gate(unittest.TestCase):
    def test_pairs_and_the_decoding_must_agree(self):
        pairs, unpaired = f01_gate.paired(arm(6, REF), arm(6, WORSE)[:4])
        self.assertEqual((len(pairs), unpaired), (4, ['k4', 'k5']))
        other = arm(6, REF)
        other[2]['budget'] = 200
        with self.assertRaises(RuntimeError):
            f01_gate.gate(arm(6, REF), other)

    def test_an_arm_against_itself_is_zero_everywhere_and_passes(self):
        records = arm(24, REF)
        value = f01_gate.gate(records, records)
        for name in ('screen', 'all'):
            for table in value['sets'][name].values():
                self.assertEqual(table['chrfpp_sentence_mean']['difference'], 0.0)
                self.assertEqual(table['chrfpp_sentence_mean']['family_bootstrap_95'], [0.0, 0.0])
                self.assertEqual(table['chrfpp_corpus']['difference'], 0.0)
                self.assertEqual(table['chrfpp_corpus']['row_bootstrap_95'], [0.0, 0.0])
                self.assertEqual((table['rows_improved'], table['rows_worsened'], table['rows_same']), (0, 0, table['rows']))
        self.assertEqual(value['mechanical'], {'screen_64': True, 'full_dev192': True})

    def test_a_worse_candidate_fails_and_a_better_one_passes(self):
        base = arm(24, WORSE)
        worse = f01_gate.gate(base, arm(24, REF))
        self.assertEqual(worse['mechanical'], {'screen_64': True, 'full_dev192': True})
        for table in worse['sets']['all'].values():
            self.assertGreater(table['chrfpp_sentence_mean']['difference'], 0)
            self.assertGreater(table['chrfpp_sentence_mean']['family_bootstrap_95'][0], 0)
            self.assertEqual(table['rows_improved'], table['rows'])
        records = arm(24, REF)
        value = f01_gate.gate(records, arm(24, WORSE))
        self.assertEqual(value['mechanical'], {'screen_64': False, 'full_dev192': False})
        for table in value['sets']['all'].values():
            self.assertLess(table['chrfpp_corpus']['difference'], 0)
            self.assertEqual(table['rows_worsened'], table['rows'])

    def test_more_rows_at_the_budget_fail_the_set(self):
        base, candidate = arm(8, REF), arm(8, REF)
        candidate[1]['finish'], candidate[3]['finish'] = 'budget', 'budget'
        value = f01_gate.gate(base, candidate)
        self.assertEqual(value['mechanical'], {'screen_64': False, 'full_dev192': False})
        self.assertEqual(value['sets']['all']['my-zh']['candidate']['hit_the_budget'], 2)

    def test_flags_are_counted_for_both_arms(self):
        base, candidate = arm(8, REF), arm(8, REF)
        candidate[0]['wrapped_in_backticks'] = True
        candidate[2]['stuck_words'] = True
        table = f01_gate.gate(base, candidate)['sets']['all']['zh-my']
        self.assertEqual((table['candidate']['wrapped_in_backticks'], table['candidate']['stuck_words']), (1, 1))
        self.assertEqual((table['base']['wrapped_in_backticks'], table['base']['stuck_words']), (0, 0))


def mark(key, direction, screen, base, candidate):
    return {'key': '%064d' % key, 'direction': direction, 'screen': screen, 'base': base, 'candidate': candidate}


class Semantic(unittest.TestCase):
    def test_classes_are_counted_and_compared_with_the_base(self):
        marks = [mark(1, 'zh-my', True, 'minor', 'correct'), mark(2, 'zh-my', True, 'correct', 'major'),
                 mark(3, 'my-zh', True, 'correct', 'correct'), mark(4, 'my-zh', True, 'correct', 'major'),
                 mark(5, 'my-zh', False, 'correct', 'minor')]
        table = f01_node.counts(marks[:3])
        self.assertEqual((table['base'], table['candidate']), ({'correct': 2, 'minor': 1, 'major': 0}, {'correct': 2, 'minor': 0, 'major': 1}))
        self.assertEqual((table['repaired'], table['broken'], table['new_major'], table['net_repairs']), (1, 1, 1, 0))
        sets = f01_node.semantic(marks)
        self.assertEqual(sorted(sets['screen']), ['my-zh', 'zh-my'])
        self.assertEqual(sets['screen']['zh-my']['rows'], 2)
        self.assertEqual(sets['all']['my-zh']['rows'], 3)
        self.assertIsNone(f01_node.semantic([]))

    def test_the_screen_set_tolerates_one_new_major_and_the_full_set_none(self):
        gate = {'mechanical': {'screen_64': True, 'full_dev192': True}}
        one = [mark(1, 'zh-my', True, 'correct', 'major')] + [mark(n, 'zh-my', True, 'correct', 'correct') for n in range(2, 30)]
        one += [mark(n, 'my-zh', True, 'correct', 'correct') for n in range(30, 60)]
        self.assertEqual(f01_node.decide(gate, one), ('COMPLETE_NEGATIVE', True, False))      # a new major on dev192
        repaired = [mark(1, 'zh-my', True, 'minor', 'correct')] + one[1:]
        self.assertEqual(f01_node.decide(gate, repaired), ('PASS', True, True))
        self.assertEqual(f01_node.decide({'mechanical': {'screen_64': False, 'full_dev192': True}}, repaired),
                         ('COMPLETE_NEGATIVE', False, False))
        self.assertEqual(f01_node.decide(gate, []), ('COMPLETE_NEGATIVE', False, False))


SRC = '\u1000\u1001 source'


class Read(unittest.TestCase):
    def setUp(self):
        from unittest import mock
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        rows = [dict(key=('%012d' % (n + 1)).ljust(64, '0'), index=2 - n, direction=common.DIRECTIONS[n % 2], family='f%d' % n,
                     screen=n == 1, finish='eos', new_tokens=5, budget=30, prompt_ids=[1], text_reference=REF)
                for n in range(3)]
        panel = root / 'r7' / 'x' / 'panels.json'
        panel.parent.mkdir(parents=True)
        panel.write_text(json.dumps({'rows': [dict(token_record_sha256=r['key'], source=SRC) for r in rows]}), encoding='utf-8')
        for patcher in (mock.patch.object(p01_budget, 'PANEL', 'r7/x/panels.json'),
                        mock.patch.dict(p01_budget.plan.PANEL_FILES, {'dev192': ('x', common.sha256_file(panel))})):
            patcher.start()
            self.addCleanup(patcher.stop)

        def records(text):
            out = []
            for row in rows:
                item = dict(row, text=text(row), source_sha256=common.text_sha(SRC))
                p01_scores.score(item, REF)
                out.append(item)
            return out

        self.base_file, self.candidate_file = root / 'base.jsonl', root / 'candidate.jsonl'
        for path, text in ((self.base_file, lambda row: REF), (self.candidate_file, lambda row: REF if row['screen'] else WORSE)):
            path.write_text(json.dumps(records(text)), encoding='utf-8')
        self.root = root

    def test_the_gate_reads_the_files_the_worker_writes(self):
        from unittest import mock
        out = self.root / 'gate.json'
        argv = ['f01_gate.py', '--base', str(self.base_file), '--candidate', str(self.candidate_file), '--out', str(out)]
        with mock.patch.object(sys, 'argv', argv):
            self.assertEqual(f01_gate.main(), 0)
        self.assertEqual((common.read_json(out)['rows'], common.read_json(out)['mechanical']['screen_64']), (3, False))
        self.base_file.write_text('{}', encoding='utf-8')
        with self.assertRaisesRegex(RuntimeError, 'not the list'):
            f01_gate.records(self.base_file)

    def test_the_sheet_is_in_the_order_of_the_panel_and_shows_the_source(self):
        text = f01_read.sheet(self.base_file, self.candidate_file, data_root=self.root)
        self.assertEqual([line[1:4] for line in text.splitlines() if line.startswith('[')], ['000', '001', '002'])
        self.assertIn('SOURCE: ' + SRC, text)
        self.assertEqual(text.count('(the text of BASE)'), 1)

    def test_lines_become_marks_by_the_full_key(self):
        marks = f01_read.bind(['000000000003 c M   # one', '', '000000000002 m', '000000000001 c c'],
                              self.base_file, self.candidate_file, self.root)
        self.assertEqual([(m['key'][:12], m['screen'], m['base'], m['candidate']) for m in marks],
                         [('000000000003', False, 'correct', 'major'), ('000000000002', True, 'minor', 'minor'), ('000000000001', False, 'correct', 'correct')])
        with self.assertRaisesRegex(RuntimeError, 'two different texts'):
            f01_read.bind(['000000000003 c'], self.base_file, self.candidate_file, self.root)
        with self.assertRaisesRegex(RuntimeError, 'second time'):
            f01_read.bind(['000000000002 c', '000000000002 m'], self.base_file, self.candidate_file, self.root)
        with self.assertRaisesRegex(RuntimeError, 'one or two letters'):
            f01_read.bind(['000000000001 c x'], self.base_file, self.candidate_file, self.root)


if __name__ == '__main__':
    unittest.main()
