"""R39-DENSE-R1 F01: the SFT of the 1.8B (scripts/r39_specialization/f01_sft/). The training run is exercised
on a tiny model on the CPU where torch is installed."""
import json
import sys
import tempfile
import unittest
from unittest import mock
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
import p02_path  # noqa: E402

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
    def tiny_train(self, **changes):
        """A training run on a tiny model on the CPU, under the recipe with the given changes."""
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
        recipe = dict(f01_train.RECIPE, epochs=2, rows_per_direction_per_step=4, cal_every=4, lr=1e-2, max_sequence=64, **changes)
        steps = len(f01_train.steps_of(rows, recipe))
        checkpoints = list(range(4, steps + 1, 4))
        registered = {'name': 'test', 'recipe': recipe, 'data': {'inputs': facts},
                      'steps': {'total': steps, 'warmup': 1, 'checkpoints': checkpoints}}
        original_rows, original_results = f01_train.sft_rows, common.RESULTS
        f01_train.sft_rows = lambda root, model=None: (rows, facts)
        with tempfile.TemporaryDirectory() as tmp:
            common.RESULTS = Path(tmp)
            common.write_new(common.RESULTS / 'F01' / 'plan-test.json', registered)
            try:
                value = f01_train.train('attention', Path(tmp) / 'run', registered, loader=loader, pad=0, device='cpu')
            finally:
                f01_train.sft_rows, common.RESULTS = original_rows, original_results
        return value, steps, checkpoints

    def test_the_training_run_on_a_tiny_model_on_the_cpu(self):
        value, steps, checkpoints = self.tiny_train()
        self.assertEqual(value['status'], 'TRAINED')
        self.assertTrue(all(value['checks'].values()), value['checks'])
        self.assertEqual((value['actual_training_updates'], value['modules_wrapped'], value['trainable_parameters'] > 0), (steps, 8, True))
        self.assertEqual(len(value['cal_readings']), 1 + len(checkpoints))
        self.assertEqual(value['selected']['step'], min(value['cal_readings'][1:], key=lambda r: r['cal_cross_entropy'])['step'])
        self.assertEqual(value['off']['same_argmax'], value['off']['positions'])
        self.assertEqual(value['reload']['max_abs'], 0.0)

    def test_the_training_run_weighing_each_direction_alike(self):
        value, steps, checkpoints = self.tiny_train(loss_weighting='direction')
        self.assertEqual(value['status'], 'TRAINED')
        self.assertTrue(all(value['checks'].values()), value['checks'])
        self.assertEqual(value['actual_training_updates'], steps)
        self.assertEqual(value['recipe']['loss_weighting'], 'direction')
        self.assertEqual(len(value['cal_readings']), 1 + len(checkpoints))
        reading = value['cal_readings'][-1]
        self.assertEqual(sorted(reading['cal_by_direction']), sorted(common.DIRECTIONS))
        self.assertAlmostEqual(reading['selection_reading'], sum(reading['cal_by_direction'].values()) / 2)
        self.assertEqual(value['selected']['step'], min(value['cal_readings'][1:], key=lambda r: r['selection_reading'])['step'])

    def test_the_two_weightings_of_a_step(self):
        import types

        class Stub(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(300, 300, generator=torch.Generator().manual_seed(0)))

            def forward(self, input_ids, attention_mask, labels):
                logits = torch.nn.functional.one_hot(input_ids, 300).float() @ self.weight
                loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 300), labels[:, 1:].reshape(-1),
                                                         ignore_index=-100)
                return types.SimpleNamespace(logits=logits, loss=loss)

        rows = []
        for direction, n in (('zh-my', 6), ('my-zh', 1), ('zh-my', 6), ('my-zh', 1)):
            response = [3 + (len(rows) * 7 + j) % 290 for j in range(n)]
            rows.append({'direction': direction, 'input_ids': [1, 5] + response, 'labels': [-100, -100] + response})
        parts = (rows[:2], rows[2:])
        model = Stub()
        alike = f01_train.backward_step(model, rows, 0, 'cpu', 2, 'direction')
        other, expected = Stub(), 0.0
        for part in parts:
            out = other(**p02_path.tensors(part, 0, 'cpu'))
            for direction, count in (('zh-my', 12), ('my-zh', 2)):
                index = [n for n, r in enumerate(part) if r['direction'] == direction]
                expected = expected + f01_train.direction_piece(out.logits, p02_path.tensors(part, 0, 'cpu')['labels'], index, 2 * count)
        expected.backward()
        self.assertAlmostEqual(alike, float(expected), places=5)
        self.assertTrue(torch.allclose(model.weight.grad, other.weight.grad, atol=1e-6, rtol=1e-4))
        model, other = Stub(), Stub()
        pooled = f01_train.backward_step(model, rows, 0, 'cpu', 2, 'tokens')
        expected = 0.0
        for part in parts:
            expected = expected + other(**p02_path.tensors(part, 0, 'cpu')).loss * (f01_train.supervised_tokens(part) / 14)
        expected.backward()
        self.assertAlmostEqual(pooled, float(expected), places=5)
        self.assertTrue(torch.allclose(model.weight.grad, other.weight.grad, atol=1e-6, rtol=1e-4))
        self.assertNotAlmostEqual(alike, pooled, places=4)
        with self.assertRaisesRegex(RuntimeError, 'without rows of a direction'):
            f01_train.backward_step(Stub(), rows[::2], 0, 'cpu', 2, 'direction')
        with self.assertRaisesRegex(RuntimeError, 'unknown loss weighting'):
            f01_train.backward_step(Stub(), rows, 0, 'cpu', 2, 'answers')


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

    def test_hint_requires_a_complete_independent_reconstruction(self):
        base, candidate = arm(12, REF), arm(12, REF)
        for n in (0, 3, 6):
            candidate[n].update(prompt_ids=[1, 2, 9, 9, 3],
                                hint={'base_prompt_sha256': f01_gate.prompt_digest(base[n]['prompt_ids']),
                                      'appended_tokens': 2, 'hints': 1, 'omitted': 0})
        candidate[3]['budget'] = 200                                     # the block leaves less room, never more
        with self.assertRaisesRegex(RuntimeError, 'same rows, prompts and budgets'):
            f01_gate.gate(base, candidate)
        with self.assertRaises(RuntimeError):
            f01_gate.gate(base, candidate, appended=True)
        expected = {b['key']: (b['prompt_ids'], b['budget'], c['prompt_ids'], c['budget'], c.get('hint'))
                    for b, c in zip(base, candidate)}
        patcher = mock.patch.object(f01_gate, 'rebuilt_hints', return_value=expected)
        patcher.start()
        self.addCleanup(patcher.stop)
        value = f01_gate.gate(base, candidate, appended=True, data_root='dummy')
        self.assertEqual(value['mechanical'], {'screen_64': True, 'full_dev192': True})
        self.assertEqual(tuple(value['pairing'][k] for k in ('rows_with_a_block', 'tokens_added', 'budgets_lowered', 'hints')),
                         (3, 6, 1, 3))
        for fault in ('another prompt', 'a larger budget', 'a token count that does not match'):
            wrong = json.loads(json.dumps(candidate))
            if fault == 'another prompt':
                wrong[0]['prompt_ids'][0] = 99
            elif fault == 'a larger budget':
                wrong[3]['budget'] = 301
            else:
                wrong[6]['hint']['appended_tokens'] = 3
            with self.assertRaisesRegex(RuntimeError, 'same rows, prompts and budgets'):
                f01_gate.gate(base, wrong, appended=True, data_root='dummy')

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
        self.assertEqual(sorted({(f['set'], f['direction']) for f in value['failed_readings']}),
                         sorted((name, d) for name in ('screen_64', 'full_dev192') for d in common.DIRECTIONS))
        self.assertEqual({f['reading'] for f in value['failed_readings']}, {'chrfpp_sentence_mean', 'chrfpp_corpus'})
        for table in value['sets']['all'].values():
            self.assertLess(table['chrfpp_corpus']['difference'], 0)
            self.assertEqual(table['rows_worsened'], table['rows'])

    def test_more_rows_at_the_budget_fail_the_set(self):
        base, candidate = arm(8, REF), arm(8, REF)
        candidate[1]['finish'], candidate[3]['finish'] = 'budget', 'budget'
        value = f01_gate.gate(base, candidate)
        self.assertEqual(value['mechanical'], {'screen_64': False, 'full_dev192': False})
        self.assertEqual(value['sets']['all']['my-zh']['candidate']['hit_the_budget'], 2)
        self.assertEqual([(f['set'], f['reading'], f['value']) for f in value['failed_readings']],
                         [('screen_64', 'hit_the_budget', 1), ('full_dev192', 'hit_the_budget', 2)])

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
        spoken = f01_node.counts([dict(m, base_fluency='natural', candidate_fluency='awkward') for m in marks[:3]])
        self.assertEqual(spoken['fluency'], {'base': {'natural': 3, 'awkward': 0, 'broken': 0},
                                             'candidate': {'natural': 0, 'awkward': 3, 'broken': 0}})
        self.assertNotIn('fluency', f01_node.counts(marks))

    def test_the_screen_set_tolerates_one_new_major_and_the_full_set_none(self):
        gate = {'mechanical': {'screen_64': True, 'full_dev192': True}}
        repaired = complete_marks()
        one = [dict(repaired[0], base='correct', candidate='major')] + repaired[1:]
        self.assertEqual(f01_node.decide(gate, one, repaired), ('COMPLETE_NEGATIVE', True, False))
        two = [one[0], dict(one[1], candidate='major')] + one[2:]
        self.assertEqual(f01_node.decide(gate, two, repaired), ('COMPLETE_NEGATIVE', False, False))
        self.assertEqual(f01_node.decide(gate, repaired, repaired), ('PASS', True, True))
        for wrong in ([], repaired[:1], repaired[:-1], [repaired[0]] * 192,
                      [dict(repaired[0], key='a' * 64)] + repaired[1:],
                      [dict(repaired[0], screen=False)] + repaired[1:],
                      [dict(repaired[0], direction='my-zh')] + repaired[1:],
                      [dict(repaired[0], candidate='?')] + repaired[1:]):
            self.assertEqual(f01_node.decide(gate, wrong, repaired)[0], 'BLOCKED')


def complete_marks():
    return [dict(key='%064x' % i, direction=common.DIRECTIONS[i % 2], screen=i < 64,
                 base='minor' if i == 0 else 'correct', candidate='correct') for i in range(192)]


def fixture_evidence(run_dir, node, train, plan, run, gate, marks_file, variant):
    # Receipt formatting tests have synthetic workers. Real hash and gate replay are tested separately.
    return complete_marks(), common.read_json(marks_file) if marks_file else []


SRC = 'ကခ source'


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
        self.assertIn('  CAND  : ' + WORSE, text)

    def test_a_blind_sheet_names_neither_arm_and_bind_puts_the_letters_back(self):
        blind = f01_read.sheet(self.base_file, self.candidate_file, data_root=self.root, blind=True)
        self.assertNotIn('chrF++', blind)
        self.assertEqual(blind.count('  FIRST : ' + REF), 3)              # every key of the fixture starts with 0
        self.assertEqual((blind.count('  SECOND: ' + REF), blind.count('  SECOND: ' + WORSE)), (1, 2))
        odd = {'b': {'key': 'b' + '0' * 63, 'text': 'x'}, 'c': {'text': 'y'}}
        self.assertEqual([r['text'] for r in f01_read.shown(odd, True)], ['y', 'x'])
        self.assertEqual([r['text'] for r in f01_read.shown(odd, False)], ['x', 'y'])
        read = f01_read.bind(['000000000003 c M n b'], self.base_file, self.candidate_file, self.root, blind=True)[0]
        self.assertEqual((read['base'], read['candidate'], read['base_fluency'], read['candidate_fluency']),
                         ('correct', 'major', 'natural', 'broken'))

    def test_lines_become_marks_by_the_full_key(self):
        marks = f01_read.bind(['000000000003 c M   # one', '', '000000000002 m', '000000000001 c c'],
                              self.base_file, self.candidate_file, self.root)
        self.assertEqual([(m['key'][:12], m['screen'], m['base'], m['candidate']) for m in marks],
                         [('000000000003', False, 'correct', 'major'), ('000000000002', True, 'minor', 'minor'), ('000000000001', False, 'correct', 'correct')])
        with self.assertRaisesRegex(RuntimeError, 'two different texts'):
            f01_read.bind(['000000000003 c'], self.base_file, self.candidate_file, self.root)
        with self.assertRaisesRegex(RuntimeError, 'second time'):
            f01_read.bind(['000000000002 c', '000000000002 m'], self.base_file, self.candidate_file, self.root)
        with self.assertRaisesRegex(RuntimeError, 'one or two classes'):
            f01_read.bind(['000000000001 c x'], self.base_file, self.candidate_file, self.root)
        with self.assertRaisesRegex(RuntimeError, 'outside zh-my'):
            f01_read.bind(['000000000002 c m n b'], self.base_file, self.candidate_file, self.root)
        with self.assertRaisesRegex(RuntimeError, 'two fluencies'):
            f01_read.bind(['000000000003 c M n'], self.base_file, self.candidate_file, self.root)
        read = f01_read.bind(['000000000003 c M n b'], self.base_file, self.candidate_file, self.root)[0]
        self.assertEqual((read['base_fluency'], read['candidate_fluency']), ('natural', 'broken'))


class Receipt(unittest.TestCase):
    def candidate(self, root, name, mechanical, marks=None):
        """A training directory, a run directory and its gate, as the workers leave them."""
        train, run = root / ('train-' + name), root / ('run-' + name)
        for path in (train, run):
            path.mkdir()
        common.write_new(train / 'train_receipt.json', dict({'plan': {'file': 'plan-test.json', 'sha256': 'b' * 64}},
                                                            **{k: None for k in f01_node.TRAINING}))
        common.write_new(run / 'worker_receipt.json', {
            'records': {'sha256': 'c' * 64}, 'tables': {}, 'speed': {}, 'adapter': {'path': name},
            'budget': {'sha256': 'd' * 64}, 'decoding': {}})
        common.write_new(run / 'gate.json', {
            'mechanical': mechanical, 'failed_readings': [], 'sets': {}, 'bootstrap': 'families',
            'base': {'sha256': 'e' * 64}, 'candidate': {}})
        if marks is not None:
            common.write_new(root / (name + '-marks.json'), marks)
        return run, train

    @mock.patch.object(f01_node, 'evidence', fixture_evidence)
    def test_the_receipt_names_the_first_candidate_that_passed(self):
        marks = complete_marks()
        with tempfile.TemporaryDirectory() as tmp:
            root, original = Path(tmp), common.RESULTS
            common.RESULTS = root / 'results'
            try:
                common.write_new(common.RESULTS / 'F01' / 'plan-test.json', {'gate': {}, 'selection': 'cal', 'registered_after': None})
                first = self.candidate(root, 'first', {'screen_64': True, 'full_dev192': False})
                second = self.candidate(root, 'second', {'screen_64': True, 'full_dev192': True}, marks)
                value, digest = f01_node.run([first[0], second[0]], [first[1], second[1]], ['run-second=%s' % (root / 'second-marks.json')])
                alone, _ = f01_node.run([first[0]], [first[1]], (), 'receipt-first-only.json')
            finally:
                common.RESULTS = original
        self.assertEqual((value['status'], value['usable_start']['candidate'], value['new_candidate']), ('PASS', 'run-second', True))
        self.assertEqual([c['status'] for c in value['candidates']], ['COMPLETE_NEGATIVE', 'PASS'])
        none = {'screen_mechanical': True, 'screen_semantic': None, 'full_mechanical': False, 'full_semantic': None}
        self.assertEqual(value['candidates'][0]['gate']['steps'], none)
        self.assertEqual(value['candidates'][1]['gate']['steps'],
                         {'screen_mechanical': True, 'screen_semantic': True, 'full_mechanical': True, 'full_semantic': True})
        self.assertEqual(value['candidates'][1]['semantic']['sets']['all']['zh-my']['net_repairs'], 1)
        self.assertEqual((alone['status'], alone['usable_start']['adapter'], alone['usable_start']['candidate']), ('COMPLETE_NEGATIVE', None, None))
        self.assertEqual(len(alone['not_proven']), 4)
        self.assertEqual(len(digest), 64)
        with self.assertRaisesRegex(RuntimeError, 'against'):
            f01_node.run([first[0]], [])


if __name__ == '__main__':
    unittest.main()
