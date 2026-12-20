"""R39-DENSE-R1 K02: the rows of the two arms, the steps they share, the plan and the rule of the node
(scripts/r39_specialization/k02_distill/). Torch-free; everything is written into a temporary tree."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'k02_distill',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p01_baseline',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'f01_sft'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import f01_plan  # noqa: E402
import f01_train  # noqa: E402
import k02_common  # noqa: E402
import k02_node  # noqa: E402
import k02_plan  # noqa: E402
import k02_rows  # noqa: E402

REAL = common.RESULTS
COUNT = {'meaning': True, 'numbers_units': True, 'polarity_roles': True, 'entities': True, 'completeness': True, 'naturalness': True}


class FakeTokenizer:
    """A chat template that is its own tokenizer: a mark a turn, a code a character, the end token after the assistant."""
    eos_token_id = 999

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True):
        ids = [1]
        for message in messages:
            ids += [2 if message['role'] == 'user' else 3] + [100 + ord(c) % 800 for c in message['content']]
            if message['role'] == 'assistant':
                ids.append(self.eos_token_id)
        if add_generation_prompt:
            ids.append(3)
        return ids


class Tree:
    """A D03 snapshot, a teacher set with its candidates, the P01 records of the base and a K01 receipt that passed."""

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        common.RESULTS = self.root / 'results'
        self.data = self.root / 'data'
        (self.data / 'd03-v2').mkdir(parents=True)
        tokenizer = FakeTokenizer()
        rows, tokens = [], []
        for role, n in (('fit', 12), ('cal', 3)):
            for direction, index in ((d, i) for d in common.DIRECTIONS for i in range(n)):
                source = '%s sentence number %d of the test' % (direction, index) + (' long' * 60 if role == 'fit' and index == 11 else '')
                target = '%s target %d' % (direction, index)
                row = {'id': '%s-%s-%02d' % (role, direction, index), 'state': 'IN_DATASET', 'kind': 'pair', 'role': role,
                       'track': 'FT', 'direction': direction, 'source': source, 'target': target}
                rows.append(row)
                prompt = k02_rows.render(tokenizer, k02_rows.user_turn(direction, source), True)
                turn = k02_rows.turn_of(tokenizer, k02_rows.user_turn(direction, source) + [{'role': 'assistant', 'content': target}], prompt)
                tokens.append({'id': row['id'], 'prompt_ids': prompt, 'response_ids': turn})
        self.rows, self.tokens, self.tokenizer = rows, tokens, tokenizer
        self.write_snapshot()
        self.candidates = self.root / 'candidates'
        self.candidates.mkdir()
        (self.candidates / 'plan.json').write_text('{}', encoding='utf-8')
        accepted = []
        for row in rows:
            if row['role'] != 'fit':
                continue
            text = 'teacher ' + row['target']
            common.write_new(self.candidates / (common.sha(row['id']) + '.json'),
                             {'id': row['id'], 'plan_sha256': 'plan', 'text': text, 'text_sha256': common.text_sha(text)})
            accepted.append({'id': row['id'], 'direction': row['direction'], 'decision': 'ACCEPT', 'key': common.sha(row['id'])[:12]})
        self.set = self.root / 'set.json'
        common.write_new(self.set, {'node': 'K01', 'part': 'teacher_set', 'status': 'BOUND', 'disputes_left': [], 'undecided': 0,
                                    'rows': accepted, 'candidates_directory': str(self.candidates), 'plan_sha256': 'plan'})
        common.write_new(common.RESULTS / 'P01' / 'hf18-fp16.worker_receipt.json',
                         {'records': {'location': '/v100/p01', 'sha256': 'b' * 64}, 'budget': {'sha256': 'c' * 64}})
        common.write_new(common.RESULTS / 'P01' / 'identity.json', {'models': {'hy-mt3-7b': {'revision': 'r1', 'weights': {'w.safetensors': {'sha256': 'd' * 64}}}}})
        self.k01 = {'node': 'K01', 'status': 'PASS', 'training_admitted': True, 'recorded_at': '2026-12-21T00:00:00Z',
                    'per_direction': {d: {'candidates': 12, 'accepted': 12, 'acceptance_rate': 1.0, 'standing': 'x'} for d in common.DIRECTIONS}}
        return self

    def write_snapshot(self):
        for name, rows in (('rows.jsonl', self.rows), ('tokens-%s.jsonl' % k02_common.MODEL, self.tokens)):
            (self.data / 'd03-v2' / name).write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
        receipt = {'status': 'PASS', 'snapshot': {name: {'sha256': common.sha256_file(self.data / 'd03-v2' / name)}
                                                   for name in ('rows.jsonl', 'tokens-%s.jsonl' % k02_common.MODEL)}}
        common.RESULTS.joinpath('D03').mkdir(parents=True, exist_ok=True)
        (common.RESULTS / 'D03' / 'receipt.json').write_text(json.dumps(receipt) + '\n', encoding='utf-8')

    def __exit__(self, *exc):
        common.RESULTS = REAL
        self.tmp.cleanup()


def receipt(status, **extra):
    return dict({'name': status.lower(), 'status': status, 'semantic': {'read': True}, 'candidate_run': {'adapter': None},
                 'gate': {'steps': {}, 'base': {}}, 'training': {'steps_sha256': 's'}}, **extra)


class Rows(unittest.TestCase):
    def test_both_arms_come_from_the_same_accepted_rows(self):
        with Tree() as tree:
            arms, cal, facts = k02_rows.build([tree.set], tree.data, tree.tokenizer)
            self.assertEqual([r['id'] for r in arms['distill']], [r['id'] for r in arms['reference']])
            self.assertEqual(facts['rows'], {'distill': dict.fromkeys(common.DIRECTIONS, 12), 'reference': dict.fromkeys(common.DIRECTIONS, 12)})
            self.assertEqual(facts['cal_rows'], dict.fromkeys(common.DIRECTIONS, 3))
            self.assertEqual((facts['reference_tokens_reproduced'], facts['accepted_candidates']), (24, 24))
            distill, reference = arms['distill'][0], arms['reference'][0]
            self.assertEqual(distill['input_ids'][:distill['prompt']], reference['input_ids'][:reference['prompt']])
            self.assertNotEqual(distill['labels'], reference['labels'])
            self.assertEqual(distill['labels'][-1], FakeTokenizer.eos_token_id)
            self.assertEqual(sum(label != -100 for label in distill['labels']), len(distill['input_ids']) - distill['prompt'])

    def test_a_reference_that_does_not_tokenize_to_the_snapshot_stops_the_build(self):
        with Tree() as tree:
            tree.tokens[0]['response_ids'] = tree.tokens[0]['response_ids'][:-1]
            tree.write_snapshot()
            with self.assertRaisesRegex(RuntimeError, 'does not tokenize'):
                k02_rows.build([tree.set], tree.data, tree.tokenizer)

    def test_a_candidate_that_is_not_the_file_the_set_read_stops_the_build(self):
        with Tree() as tree:
            path = tree.candidates / (common.sha(tree.rows[0]['id']) + '.json')
            value = common.read_json(path)
            value['text'] += ' changed'
            path.write_text(json.dumps(value), encoding='utf-8')
            with self.assertRaisesRegex(RuntimeError, 'not the file the set read'):
                k02_rows.build([tree.set], tree.data, tree.tokenizer)

    def test_a_row_over_the_sequence_limit_leaves_both_arms(self):
        with Tree() as tree:
            with patch.dict(k02_common.RECIPE, {'max_sequence': 330}):
                arms, _, facts = k02_rows.build([tree.set], tree.data, tree.tokenizer)
            self.assertEqual(len(facts['rows_excluded_over_max_sequence']), 2)
            self.assertEqual(facts['rows']['distill'], dict.fromkeys(common.DIRECTIONS, 11))
            self.assertEqual([r['id'] for r in arms['distill']], [r['id'] for r in arms['reference']])

    def test_a_set_with_disputes_or_a_row_accepted_twice_is_refused(self):
        with Tree() as tree:
            value = common.read_json(tree.set)
            other = dict(value, disputes_left=['abc'])
            common.write_new(tree.root / 'other.json', other)
            with self.assertRaisesRegex(RuntimeError, 'disputes'):
                k02_rows.build([tree.set, tree.root / 'other.json'], tree.data, tree.tokenizer)
            common.write_new(tree.root / 'same.json', value)
            with self.assertRaisesRegex(RuntimeError, 'two sets'):
                k02_rows.build([tree.set, tree.root / 'same.json'], tree.data, tree.tokenizer)


class Steps(unittest.TestCase):
    def test_the_steps_are_the_same_rows_in_the_same_order(self):
        distill = [{'id': '%s-%d' % (d, n), 'direction': d, 'role': 'fit', 'length': 10 + n} for d in common.DIRECTIONS for n in range(20)]
        reference = [dict(r, labels=[1]) for r in distill]
        first, second = k02_common.steps_of(distill, reference, k02_common.RECIPE)
        self.assertEqual(len(first), 20)
        self.assertEqual([[r['id'] for r in s] for s in first], [[r['id'] for r in s] for s in second])
        self.assertTrue(all(len(s) == 16 and sum(r['direction'] == 'zh-my' for r in s) == 8 for s in first))
        self.assertTrue(all(r['labels'] == [1] for s in second for r in s))

    def test_the_recipe_is_the_one_of_f01_except_what_the_node_registers(self):
        changed = {k for k in f01_train.RECIPE if k02_common.RECIPE[k] != f01_train.RECIPE[k]}
        self.assertEqual(changed, {'epochs', 'loss', 'loss_weighting'})
        self.assertEqual(set(k02_common.RECIPE) - set(f01_train.RECIPE), {'modules', 'lora'})
        self.assertEqual(k02_common.GATE, f01_plan.GATE)              # word for word: nothing lowered, nothing raised


def record(key, direction, chrfpp, text):
    return {'key': key.ljust(64, '0'), 'direction': direction, 'family': 'f' + key[-1], 'chrfpp': chrfpp,
            'text': text, 'text_reference': 'ref ' + key, 'text_sha256': common.text_sha(text), 'source_sha256': 's' * 64,
            'screen': True, 'prompt_ids': [1, 2], 'budget': 64, 'finish': 'eos', 'new_tokens': 3,
            'digit_multiset_diff': False, 'wrapped_in_backticks': False, 'stuck_words': False}


class Rule(unittest.TestCase):
    def test_the_distillation_arm_against_the_reference_arm(self):
        distill = [record('z%d' % n, 'zh-my', 30.0 + n, 'd%d' % n) for n in range(4)] + [record('a%d' % n, 'my-zh', 20.0, 'x%d' % n) for n in range(3)]
        reference = [dict(r, chrfpp=r['chrfpp'] + (1.0 if r['chrfpp'] < 33 else -1.0), text='r' + r['key'],
                          text_sha256=common.text_sha('r' + r['key'])) for r in distill]
        table = k02_node.against(distill, reference)
        self.assertEqual(table['zh-my']['rows_distill_worse'], 3)
        self.assertEqual(table['zh-my']['rows_distill_better'], 1)
        self.assertEqual(table['zh-my']['chrfpp_sentence_mean']['difference'], -0.5)
        self.assertEqual(table['zh-my']['chrfpp_sentence_mean']['family_bootstrap_95'], [-1.0, 0.5])          # four families of one row: the resamples reach 0.5, never 1.0
        self.assertEqual(table['my-zh']['chrfpp_sentence_mean']['difference'], -1.0)
        self.assertEqual(table['my-zh']['rows_with_another_text'], 3)
        with self.assertRaisesRegex(RuntimeError, 'same rows'):
            k02_node.against(distill, reference[:-1])

    def test_the_rule_beside_the_gate(self):
        equal = {'zh-my': {'chrfpp_sentence_mean': {'difference': 0.0}}, 'my-zh': {'chrfpp_sentence_mean': {'difference': 0.2}}}
        lower = {'zh-my': {'chrfpp_sentence_mean': {'difference': -0.1}}, 'my-zh': {'chrfpp_sentence_mean': {'difference': 0.2}}}
        marks = lambda majors: [{'key': 'k%d' % n, 'direction': 'zh-my', 'screen': True, 'base': 'minor' if n < majors else 'correct',
                                 'candidate': 'major' if n < majors else 'correct'} for n in range(6)]
        weak = k02_node.not_weaker(equal, marks(2), marks(3))
        self.assertEqual((weak['complete'], weak['holds']), (True, True))
        weak = k02_node.not_weaker(equal, marks(3), marks(2))
        self.assertEqual((weak['complete'], weak['holds'], weak['no_more_rows_turned_major']), (True, False, False))
        weak = k02_node.not_weaker(lower, marks(0), [])
        self.assertEqual((weak['complete'], weak['holds']), (True, False))       # the score alone settles it
        weak = k02_node.not_weaker(equal, marks(0), [])
        self.assertEqual((weak['complete'], weak['holds'], weak['no_more_rows_turned_major']), (False, False, None))

    def test_the_status_of_the_node(self):
        pass_gate, weak = receipt('PASS'), {'complete': True, 'holds': True}
        self.assertEqual(k02_node.decided(pass_gate, receipt('PASS'), weak), ('PASS', True))
        self.assertEqual(k02_node.decided(pass_gate, receipt('PASS'), dict(weak, holds=False)), ('COMPLETE_NEGATIVE', False))
        self.assertEqual(k02_node.decided(pass_gate, receipt('COMPLETE_NEGATIVE'), dict(weak, complete=False)), ('BLOCKED', False))
        self.assertEqual(k02_node.decided(receipt('COMPLETE_NEGATIVE'), receipt('PASS'), dict(weak, complete=False)),
                         ('COMPLETE_NEGATIVE', False))
        self.assertEqual(k02_node.decided(receipt('BLOCKED'), receipt('PASS'), weak), ('BLOCKED', False))


class Plan(unittest.TestCase):
    def plan(self, tree, **kwargs):
        build = k02_rows.build
        with patch.object(k02_plan, 'vocabulary', lambda model: {'length': 100, 'eos_token_id': 999}), \
                patch.object(k02_rows, 'build', lambda sets, root: build(sets, root, tree.tokenizer)), \
                patch.object(common, 'current_receipt', lambda node, results=None: (tree.k01, Path('K01/receipt-x.json'), 'e' * 64)):
            return k02_plan.build([tree.set], 'test', tree.data, **kwargs)

    def test_the_plan_pins_the_sets_the_receipt_the_steps_and_the_gate(self):
        with Tree() as tree:
            value = self.plan(tree)
            self.assertEqual((value['status'], value['steps']['total'], value['steps']['checkpoints']), ('REGISTERED_BEFORE_TRAINING', 10, [10]))
            self.assertEqual(value['data']['rows']['distill'], dict.fromkeys(common.DIRECTIONS, 12))
            self.assertEqual(value['teacher']['k01_receipt']['sha256'], 'e' * 64)
            self.assertEqual(value['teacher']['sets'][0]['sha256'], common.sha256_file(tree.set))
            self.assertTrue(value['teacher']['same_vocabulary'])
            self.assertEqual(value['gate']['screen_64'], f01_plan.GATE['screen_64'])
            self.assertIn('severe_errors', value['gate'])
            self.assertEqual(value['selection'], k02_common.RULE['selection'])
            self.assertEqual(value['data']['inputs']['token_sha256'], k02_rows.build([tree.set], tree.data, tree.tokenizer)[2]['token_sha256'])

    def test_a_number_of_the_recipe_needs_its_reason_and_the_receipt_of_k01_must_pass(self):
        with Tree() as tree:
            with self.assertRaisesRegex(ValueError, 'reason'):
                self.plan(tree, changes={'epochs': '20'})
            value = self.plan(tree, changes={'epochs': '20'}, after='a longer budget')
            self.assertEqual((value['recipe']['epochs'], value['steps']['total']), (20, 20))
            tree.k01['status'] = 'BLOCKED'
            with self.assertRaisesRegex(RuntimeError, 'K01 has not passed'):
                self.plan(tree)


if __name__ == '__main__':
    unittest.main()
