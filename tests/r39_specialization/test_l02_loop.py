"""R39-DENSE-R1 L02: the parameters of an arm, the rule of the node, the lines of two readers and the kinds of the
errors (scripts/r39_specialization/l02_loop/). Torch-free; everything is written into a temporary tree."""
import sys
import tempfile
import unittest

try:
    import torch
except ImportError:  # pragma: no cover - the Windows side has no torch; the V100 runs these too
    torch = None
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'l02_loop',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p01_baseline',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'f01_sft'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import f01_train  # noqa: E402
import l02_common  # noqa: E402
import l02_node  # noqa: E402
import l02_plan  # noqa: E402
import l02_read  # noqa: E402
import l02_rows  # noqa: E402
from tests.r39_specialization.test_k02_distill import receipt  # noqa: E402

REAL = common.RESULTS


class Arms(unittest.TestCase):
    def test_the_parameters_of_an_arm_are_counted_from_the_dimensions(self):
        grouped = {'heads': 16, 'key_value_heads': 4, 'head_dim': 128}              # the 1.8B: F01 counted as many
        self.assertEqual(l02_common.trainable_count(l02_common.LORA, 2048, 32, l02_common.RECIPE, grouped), 6815744)
        self.assertEqual(l02_common.trainable_count(l02_common.LORA, 2048, 32, l02_common.RECIPE), 8388608)      # square projections
        self.assertEqual(l02_common.trainable_count(l02_common.STRUCTURE, 2048, 32, l02_common.RECIPE), 8388608)  # L01 counted as many
        self.assertEqual(set(l02_common.CE_ARMS) | set(l02_common.DISTILL_ARMS), set(l02_common.ARMS))
        self.assertEqual([list(p) for p in l02_common.ATTEMPTS], [['loop', 'equal_compute_nonloop'],
                                                                 ['loop_distill', 'equal_compute_nonloop_distill']])
        self.assertEqual(l02_common.GATE, __import__('f01_plan').GATE)            # word for word


class Rule(unittest.TestCase):
    def test_the_relation_errors_of_a_pair(self):
        kinds = [{'base': 'relation', 'candidate': '-'}, {'base': '-', 'candidate': 'relation'},
                 {'base': 'relation', 'candidate': 'relation'}, {'base': 'number', 'candidate': '-'}]
        errors = l02_node.relation(kinds)
        self.assertEqual((errors['repaired'], errors['broken'], errors['net']), (1, 1, 0))
        self.assertEqual((errors['base_rows_with_a_relation_error'], errors['candidate_rows_with_a_relation_error']), (2, 2))
        self.assertEqual(errors['by_arm']['base'], {'-': 1, 'relation': 2, 'number': 1, 'entity': 0, 'omission': 0, 'other': 0})
        self.assertIsNone(l02_node.relation(None))

    def test_the_status_of_an_attempt(self):
        gate, weak = receipt('PASS'), {'complete': True, 'holds': True}
        self.assertEqual(l02_node.decided(gate, weak, {'net': 1}), ('PASS', True))
        self.assertEqual(l02_node.decided(gate, weak, {'net': 0}), ('COMPLETE_NEGATIVE', False))
        self.assertEqual(l02_node.decided(gate, dict(weak, holds=False), {'net': 3}), ('COMPLETE_NEGATIVE', False))
        self.assertEqual(l02_node.decided(gate, dict(weak, complete=False), None), ('BLOCKED', False))
        self.assertEqual(l02_node.decided(gate, weak, None), ('BLOCKED', False))
        self.assertEqual(l02_node.decided(receipt('COMPLETE_NEGATIVE'), weak, {'net': 1}), ('COMPLETE_NEGATIVE', False))
        self.assertEqual(l02_node.decided(receipt('BLOCKED'), weak, {'net': 1}), ('BLOCKED', False))


class Lines(unittest.TestCase):
    def test_two_readers_become_one_set_of_lines(self):
        first = ['abc123def456 c c', '0123456789ab c M', 'aaaaaaaaaaaa m m n a', '# a comment']
        second = ['abc123def456 c c', '0123456789ab c m', 'aaaaaaaaaaaa m m n a']
        with self.assertRaisesRegex(RuntimeError, 'not adjudicated'):
            l02_read.merge(first, second)
        lines, changed = l02_read.merge(first, second, ['0123456789ab c M # the adjudicator'])
        self.assertEqual(lines, first[:3])
        self.assertEqual(changed, ['0123456789ab'])
        with self.assertRaisesRegex(RuntimeError, 'same rows'):
            l02_read.merge(first, second[:-1])
        with self.assertRaisesRegex(RuntimeError, 'twice'):
            l02_read.merge(first + ['abc123def456 c c'], second)
        with self.assertRaisesRegex(RuntimeError, 'outside the sheet'):
            l02_read.merge(first, second, ['zzzzzzzzzzzz c c'])

    def test_the_kinds_go_back_under_the_arms_as_the_reader_saw_them(self):
        panel = [{'b': {'key': '0' * 64, 'direction': 'zh-my', 'screen': True}, 'c': {}},        # an even first sign: the base is FIRST
                 {'b': {'key': 'b' * 64, 'direction': 'zh-my', 'screen': True}, 'c': {}}]        # an odd one: the candidate is FIRST
        with patch.object(l02_read.f01_read, 'panel', return_value=panel):
            rows = l02_read.bind_kinds(['000000000000 relation -', 'bbbbbbbbbbbb - number'], 'base', 'candidate', blind=True)
        self.assertEqual([(r['base'], r['candidate']) for r in rows], [('relation', '-'), ('number', '-')])
        with patch.object(l02_read.f01_read, 'panel', return_value=panel):
            self.assertEqual([(r['base'], r['candidate']) for r in l02_read.bind_kinds(['bbbbbbbbbbbb - number'], 'b', 'c')], [('-', 'number')])
            with self.assertRaisesRegex(RuntimeError, 'two kinds'):
                l02_read.bind_kinds(['000000000000 relation'], 'b', 'c')
            with self.assertRaisesRegex(RuntimeError, 'two kinds'):
                l02_read.bind_kinds(['000000000000 relation tropical'], 'b', 'c')


class Fixture(unittest.TestCase):
    """A results tree with the L01 receipt passed on a 6-layer model of width 32, a K01 receipt passed and a base
    whose config states four heads of 8 and two key/value heads."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        common.RESULTS = self.root / 'results'
        common.write_new(common.RESULTS / 'L01' / 'plan-x.json', {'hidden_size': 32, 'layers': 6})
        common.write_new(self.root / 'hf' / 'config.json', {'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 8})
        hf = patch.object(l02_plan.p01_budget, 'HF', {l02_common.MODEL: str(self.root / 'hf')})
        hf.start()
        self.addCleanup(hf.stop)
        common.write_new(common.RESULTS / 'P01' / 'hf18-fp16.worker_receipt.json',
                         {'records': {'location': '/v100/p01', 'sha256': 'b' * 64}, 'budget': {'sha256': 'c' * 64}})
        self.l01 = {'node': 'L01', 'status': 'PASS', 'plan': {'file': '/v100/results/L01/plan-x.json'},
                    'window': {'chosen': {'start': 2, 'size': 2, 'layers': [2, 3], 'score': 0.5}}}
        self.k01 = {'node': 'K01', 'status': 'PASS', 'training_admitted': True}
        rows = [{'id': '%s-%d' % (d, n), 'direction': d, 'role': 'fit', 'length': 20 + n} for d in common.DIRECTIONS for n in range(20)]
        self.facts = {'rows.jsonl': 'r' * 64, 'tokens-hy-mt3-1.8b.jsonl': 't' * 64, 'loop_review_sha256': 'l' * 64,
                      'cal_rows': dict.fromkeys(common.DIRECTIONS, 3), 'fit_rows': dict.fromkeys(common.DIRECTIONS, 20),
                      'distill': {'sets': [{'file': '/v100/set.json', 'sha256': 's' * 64}],
                                  'rows': dict.fromkeys(common.DIRECTIONS, 17), 'rows_excluded_over_max_sequence': ['zh-my-3'],
                                  'token_sha256': 'k' * 64}}
        self.groups = {'ce': rows, 'distill': rows[:34]}
    def rows(self, count, role='fit'):
        rows = []
        for d in common.DIRECTIONS:
            for n in range(count):
                ids = [1] + [3 + (n * 7 + k * 13 + len(d)) % 290 for k in range(8 + n % 5)] + [2]
                rows.append({'id': '%s-%s-%d' % (role, d, n), 'direction': d, 'role': role, 'length': len(ids),
                             'input_ids': ids, 'labels': [-100] * 4 + ids[4:]})
        return rows

    def plan(self, sets=(), **kwargs):
        current = lambda node, results=None: {'L01': (self.l01, Path('L01/receipt.json'), 'e' * 64),
                                              'K01': (self.k01, Path('K01/receipt-x.json'), 'f' * 64)}[node]
        with patch.object(common, 'current_receipt', current), \
                patch.object(l02_plan.l02_rows, 'build', lambda data_root, sets=(): (self.groups, [], self.facts)):
            return l02_plan.build(kwargs.pop('name'), 'data', sets, **kwargs)


class Plan(Fixture):
    def test_the_ce_plan_holds_the_four_arms_and_the_window_of_l01(self):
        value = self.plan(name='ce')
        self.assertEqual(sorted(value['arms']), sorted(l02_common.CE_ARMS))
        self.assertEqual((value['structure']['window']['start'], value['structure']['window']['size']), (2, 2))
        self.assertEqual(value['structure']['attention'], {'heads': 4, 'key_value_heads': 2, 'head_dim': 8})
        self.assertEqual(value['structure']['trainable_parameters'], {
            'off': 6 * 16 * (4 * 32 + 2 * 32 + 2 * 16), 'direct': 2048, 'equal_compute_nonloop': 2048, 'loop': 2048})
        self.assertEqual((value['steps']['ce']['per_epoch'], value['steps']['ce']['total']), (2, 20))
        self.assertEqual(value['attempts'], [['loop', 'equal_compute_nonloop']])
        self.assertNotIn('teacher', value)
        self.assertEqual(value['gate']['screen_64'], l02_common.GATE['screen_64'])
        self.assertIn('relation_errors', value['gate'])

    def test_with_teacher_sets_come_the_distillation_arms(self):
        value = self.plan([Path('/v100/set.json')], name='distill')
        self.assertEqual(sorted(value['arms']), sorted(l02_common.ARMS))
        self.assertEqual((value['steps']['distill']['per_epoch'], value['steps']['distill']['total']), (2, 20))
        self.assertEqual(value['attempts'], [list(p) for p in l02_common.ATTEMPTS])
        self.assertEqual(value['teacher']['rows'], dict.fromkeys(common.DIRECTIONS, 17))
        self.k01['status'] = 'BLOCKED'
        with self.assertRaisesRegex(RuntimeError, 'K01 has not passed'):
            self.plan([Path('/v100/set.json')], name='distill2')

    def test_a_replaced_number_needs_its_reason_and_l01_must_have_passed(self):
        with self.assertRaisesRegex(ValueError, 'reason'):
            self.plan(name='x', changes={'epochs': 4})
        self.assertEqual(self.plan(name='x', changes={'epochs': 4}, after='shorter')['steps']['ce']['total'], 8)
        self.l01['status'] = 'COMPLETE_NEGATIVE'
        with self.assertRaisesRegex(RuntimeError, 'L01 has not passed'):
            self.plan(name='y')


@unittest.skipUnless(torch is not None, 'torch is not installed here')
class Training(Fixture):
    """The path l02_train.train takes, on a tiny model on the CPU: four steps an arm, the window of the fixture."""

    def loader(self):
        from transformers import AutoModelForCausalLM, HunYuanDenseV1Config
        torch.manual_seed(0)                                               # the same base at every load
        config = HunYuanDenseV1Config(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256,
                                      bos_token_id=1, eos_token_id=2, pad_token_id=0, tie_word_embeddings=True)
        return AutoModelForCausalLM.from_config(config)

    def registered(self, name, sets=()):
        """A plan of the fixture written where the training reads it, with four rows a direction a step."""
        import l02_train
        fit, cal = self.rows(8), self.rows(3, 'cal')
        self.groups = {'ce': fit, 'distill': fit}
        self.facts['fit_rows'] = l02_rows.by_direction(fit)
        self.facts['cal_rows'] = l02_rows.by_direction(cal)
        value = self.plan(sets, name=name)
        value['recipe'] = dict(value['recipe'], rows_per_direction_per_step=4, microbatch_rows=4, epochs=2)
        total = 2 * (8 // 4)
        for group in value['steps']:
            value['steps'][group] = {'per_epoch': 2, 'total': total, 'warmup': 1, 'checkpoints': [total]}
        common.write_new(common.RESULTS / 'L02' / ('plan-%s.json' % name), value)
        return l02_train, fit, cal, value, total

    def check(self, l02_train, arm, rows, steps, cal, plan, total):
        out = self.root / arm
        trained = l02_train.train(arm, rows, steps, cal, plan, out, (2, 2), pad=0, device='cpu', loader=self.loader)
        self.assertEqual(trained['status'], 'TRAINED')
        self.assertTrue(all(trained['checks'].values()), trained['checks'])
        self.assertEqual(trained['trainable_parameters'], plan['structure']['trainable_parameters'][arm])
        self.assertEqual((trained['data']['steps'], trained['actual_training_updates']), (total, total))
        self.assertEqual(trained['window'], {'start': 2, 'size': 2})
        self.assertEqual(trained['off']['same_argmax'], trained['off']['positions'])      # off, the base answers as the base
        self.assertEqual(trained['reload']['max_abs'], 0.0)                              # saved and reloaded: the trained answers
        self.assertGreater(trained['training_quality']['gradient_norm_max'], 0.0)         # a gradient reached the parameters
        names = {f.name for f in (out / 'candidate').iterdir()}                     # what an arm is saved as
        self.assertTrue({'adapter_config.json', 'adapter_model.safetensors'} <= names
                        if trained['state']['kind'] == l02_common.LORA else {'loop_config.json', 'loop_state.safetensors'} == names)
        self.assertEqual(trained['plan']['sha256'], common.sha256_file(common.RESULTS / 'L02' / ('plan-%s.json' % plan['name'])))
        return trained

    def test_the_four_ce_arms_train_save_and_come_back(self):
        l02_train, fit, cal, plan, total = self.registered('tiny')
        steps = f01_train.steps_of(fit, plan['recipe'])
        self.assertEqual(len(steps), total)
        for arm in l02_common.CE_ARMS:
            with self.subTest(arm=arm):
                trained = self.check(l02_train, arm, fit, steps, cal, plan, total)
                self.assertEqual(trained['state']['kind'], l02_common.ARMS[arm]['kind'])
                self.assertEqual(trained['targets'], 'reference')
        self.assertEqual(plan['structure']['trainable_parameters']['off'],
                         6 * 16 * (2 * 32 + 2 * 16 + 2 * 32 + 2 * 32))                    # what peft wraps on this model

    def test_a_distillation_arm_trains_toward_the_teacher_targets(self):
        l02_train, fit, cal, plan, total = self.registered('tiny-distill', [Path('/v100/set.json')])
        steps = f01_train.steps_of(fit, plan['recipe'])
        trained = self.check(l02_train, 'loop_distill', fit, steps, cal, plan, total)
        self.assertEqual((trained['state']['kind'], trained['targets'], trained['arm']), (l02_common.STRUCTURE, 'teacher', 'loop_distill'))
        self.assertEqual(trained['scope'], 'R39_DENSE_R1_L02_LOOP_DISTILL_TRAINING_NOT_A_QUALITY_RESULT')


if __name__ == '__main__':
    unittest.main()
