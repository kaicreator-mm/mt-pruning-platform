"""R38-R8 L01: the reading of the generation step on toy shards. Standard library only."""
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r7', 'scripts/r38_r6_1', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01',
           'scripts/r38_r4/l02', 'scripts/r38_r8/l01'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

spec = importlib.util.spec_from_file_location('_r8_l01_screen_reading', str(ROOT / 'scripts/r38_r8/l01/screen_reading.py'))
reading = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reading)

screen = reading.screen
KEYS = ['%064d' % index for index in range(64)]
BASE = {'batch': screen.BASE, 'receipt_sha256': 'b' * 64, 'source_commit': 'd' * 40, 'panel_sha256': 'e' * 64,
        'row_keys': KEYS, 'model_sha256': reading.r8_common.MODEL_SHA256}
TRAINING = {'batch': 'r38-r8-l01-train-L5-trainable-v1', 'checkpoint_sha256': 'c' * 64, 'identity': 'i' * 64,
            'step': 32, 'bound': 0.15, 'cal_change': -0.01}


def line(index, identical=True, delta=0.0):
    return {'token_record_sha256': KEYS[index], 'group': 'g%d' % index,
            'direction': 'my-zh' if index % 2 == 0 else 'zh-my',
            'panel': 'DEV_KNOWLEDGE' if index % 4 < 2 else 'DEV_RETENTION',
            'family': 'f%d' % (index // 2), 'start': 10, 'cap': 64, 'generated_tokens': 9, 'eos': True,
            'capped': False, 'generated_ids_sha256': ('a' if identical else 'b') + '%063d' % index,
            'base_generated_ids_sha256': 'a%063d' % index, 'identical_to_base': identical,
            'chrfpp': 30.0 + delta, 'base_chrfpp': 30.0, 'seconds': 1.0}


def identity(**extra):
    # what the worker writes: the training batch under its own key, next to the checkpoint
    return dict({key: value for key, value in TRAINING.items() if key != 'batch'}, train_batch=TRAINING['batch'],
                **extra)


def receipt(phase, module, index, lines, **override):
    item = {'batch': screen.batch_name(phase, module, index, 1), 'phase': phase, 'source_commit': 'c' * 40,
            'status': screen.STATUS[phase], 'module': module if phase == 'screen' else None,
            'pairing_of': module if phase == 'off' else None, 'arm': screen.loop_worker.parse(module)[0],
            'shard': index, 'shards': screen.SHARDS, 'order': 'reverse' if phase == 'off' else 'panel',
            'rows': lines, 'row_keys': [entry['token_record_sha256'] for entry in lines],
            'identical': sum(entry['identical_to_base'] for entry in lines), 'by_direction': {},
            'module_identity': identity(off={'output_projection': 'zero'}) if phase == 'off' else identity(),
            'base': {key: BASE[key] for key in ('batch', 'receipt_sha256', 'source_commit')},
            'panel_sha256': BASE['panel_sha256'], 'model_sha256': BASE['model_sha256'], 'decoder': 'full_prefix',
            'grouped_experts': True, 'registration': {}, 'seconds': 100.0, 'memory': {}, 'scope': 'x',
            'promotion_eligible': False}
    item['changed'] = len(lines) - item['identical']
    item.update(override)
    return item


class ShardTests(unittest.TestCase):
    def check(self, phase, module='L5-trainable', index=0, **override):
        lines = [line(i) for i in (range(32) if phase == 'screen' else range(63, 31, -1))]
        item = receipt(phase, module, index, lines, **override)
        return reading.problems(item, phase, module, index, item['batch'], TRAINING, BASE)

    def test_a_well_formed_shard_has_no_problem_and_each_defect_is_named(self):
        self.assertEqual(self.check('screen'), [])
        self.assertEqual(self.check('off'), [])
        self.assertEqual(self.check('screen', status='L01_OFF_PAIRING_SHARD_COMPLETE'), ['status'])
        self.assertEqual(self.check('screen', order='reverse'), ['order'])
        self.assertEqual(self.check('screen', grouped_experts=False), ['decoder'])
        self.assertEqual(self.check('screen', module_identity=identity(checkpoint_sha256='f' * 64)),
                         ['checkpoint'])
        self.assertEqual(self.check('off', module_identity=identity()), ['off'])
        self.assertEqual(self.check('off', order='panel'), ['order'])
        self.assertEqual(self.check('screen', panel_sha256='0' * 64), ['base'])
        self.assertEqual(self.check('screen', identical=5), ['counts'])
        lines = [line(0), line(1)]
        twisted = [dict(lines[0], identical_to_base=False)]
        self.assertEqual(reading.problems(receipt('screen', 'L5-trainable', 0, twisted), 'screen', 'L5-trainable', 0,
                                          screen.batch_name('screen', 'L5-trainable', 0, 1), TRAINING, BASE),
                         ['identical'])   # the flag and the hashes disagree; the counts follow the flag
        self.assertEqual(reading.shard_name('off', 'shared-fixed', 1, 1, {'off:shared-fixed:1': 3}),
                         'r38-r8-l01-screen-off-shared-s1-v3')

    def test_the_rows_of_a_pass_are_the_screen_rows_once_in_their_order(self):
        first = receipt('screen', 'L5-trainable', 0, [line(i) for i in range(32)])
        second = receipt('screen', 'L5-trainable', 1, [line(i) for i in range(32, 64)])
        self.assertEqual(len(reading.assemble([first, second], 'screen', KEYS)), 64)
        with self.assertRaises(RuntimeError):
            reading.assemble([second, first], 'screen', KEYS)
        first['rows'], second['rows'] = [line(i) for i in range(32, 64)], [line(i) for i in range(32)]
        with self.assertRaises(RuntimeError):
            reading.assemble([first, second], 'off', KEYS)
        first['rows'], second['rows'] = [line(i) for i in range(63, 31, -1)], [line(i) for i in range(31, -1, -1)]
        self.assertEqual(len(reading.assemble([first, second], 'off', KEYS)), 64)


class ModuleTests(unittest.TestCase):
    def test_a_module_is_read_against_the_base(self):
        same = reading.read_module([line(i) for i in range(64)])
        self.assertEqual((same['changed'], same['no_effect'], same['mechanical_pass']), (0, True, False))
        self.assertEqual((same['mean_paired_delta'], same['interval']['lower'], same['interval']['upper']), (0.0, 0.0, 0.0))
        lines = [line(i, identical=i % 8 > 1, delta=0.5 if i % 8 == 0 else (-0.25 if i % 8 == 1 else 0.0))
                 for i in range(64)]
        mixed = reading.read_module(lines)
        self.assertEqual((mixed['changed'], mixed['no_effect'], mixed['mechanical_pass']), (16, False, False))
        self.assertEqual((mixed['changed_by_direction']['my-zh'], mixed['changed_by_direction']['zh-my']), (8, 8))
        self.assertAlmostEqual(mixed['by_direction']['my-zh']['mean_paired_delta'], 4.0 / 32)
        self.assertAlmostEqual(mixed['by_direction']['zh-my']['mean_paired_delta'], -2.0 / 32)
        self.assertAlmostEqual(mixed['mean_paired_delta'], 2.0 / 64)
        self.assertEqual((mixed['by_direction']['my-zh']['improved'], mixed['by_direction']['zh-my']['worsened']), (8, 8))
        self.assertEqual(sum(item['rows'] for item in mixed['by_panel'].values()), 64)
        self.assertEqual(len(mixed['changed_rows']), 16)
        lines = [line(i, identical=i % 8 != 0, delta=0.5) for i in range(64)]
        self.assertTrue(reading.read_module(lines)['mechanical_pass'])
        lines = [line(i, identical=i % 8 != 0, delta=-0.5) for i in range(64)]
        self.assertFalse(reading.read_module(lines)['mechanical_pass'])

    def test_the_registered_reading(self):
        same = {'changed': 0, 'no_effect': True, 'mechanical_pass': False}
        lost = {'changed': 4, 'no_effect': False, 'mechanical_pass': False}
        passed = {'changed': 4, 'no_effect': False, 'mechanical_pass': True}
        held = {'L5': {'holds': True}, 'shared': {'holds': True}, 'direct': {'holds': True}}
        self.assertEqual(reading.decide({'a': lost, 'b': passed}, held), reading.REVIEW)
        self.assertEqual(reading.decide({'a': lost, 'b': lost}, held), reading.NO_PASS)
        self.assertEqual(reading.decide({'a': same, 'b': same}, held), reading.NO_CHANGE)
        self.assertEqual(reading.decide({'a': passed}, dict(held, L5={'holds': False})), reading.FAILED)
        self.assertEqual(reading.decide({'a': same}, dict(held, direct={'holds': False})), reading.FAILED)


class RecordTests(unittest.TestCase):
    def collected(self, status):
        """What the terminal shards give the reading, shaped so that the status comes out as asked."""
        lines = {'my-zh': [line(i, identical=i % 8 != 0, delta=0.5 if status != reading.NO_PASS else -0.5)
                           for i in range(0, 64, 2)],
                 'zh-my': [line(i, identical=i % 8 != 0, delta=0.5 if status == reading.REVIEW else -0.5)
                           for i in range(1, 64, 2)]}
        whole = [entry for pair in zip(lines['my-zh'], lines['zh-my']) for entry in pair]
        modules = {name: dict(reading.read_module(whole), identity='i' * 64, arm=screen.loop_worker.parse(name)[0])
                   for name in screen.SCREENED}
        if status == reading.NO_CHANGE:
            modules = {name: dict(reading.read_module([line(i) for i in range(64)]), identity='i' * 64, arm='L5')
                       for name in screen.SCREENED}
        pairing = {arm: {'pairs': [m for m in screen.SCREENED if screen.loop_worker.parse(m)[0] == arm], 'rows': 64,
                        'identical': 64, 'changed_rows': [], 'seconds': 2000.0, 'holds': arm != 'shared'}
                   for arm in ('L5', 'shared', 'direct')}
        if status != reading.FAILED:
            pairing['shared'] = dict(pairing['shared'], holds=True)
        passes = {'%s:%s' % (module, phase): {'module': module, 'phase': phase, 'rows': 64, 'seconds': 2000.0,
                                              'shards': [{'batch': 'b', 'seconds': 1000.0}, {'batch': 'c', 'seconds': 1000.0}]}
                  for phase, module in screen.PLAN}
        return {'modules': modules, 'off_pairing': pairing, 'passes': passes, 'base': BASE,
                'registration': screen.REGISTRATION, 'families': 32,
                'smoke': {'batch': 'r38-r8-l01-screen-smoke-v1', 'off_equals_base': True, 'on_equals_base': {}},
                'training': {name: {'batch': 'b', 'checkpoint_sha256': 'c' * 64, 'identity': 'i' * 64}
                             for name in screen.SCREENED}}

    def test_every_status_is_written_with_its_findings_and_an_experience_record(self):
        actions = {reading.FAILED: 'new identities', reading.NO_CHANGE: 'ends as a negative result',
                   reading.NO_PASS: 'ends as a negative result', reading.REVIEW: 'semantic review'}
        for status, scope in ((reading.FAILED, 'R38_R8_TECHNICAL_FAILURE_NOT_A_NEGATIVE_RESULT'),
                              (reading.NO_CHANGE, 'R38_R8_DEVELOPMENT_ONLY_NOT_INDEPENDENT_QUALITY'),
                              (reading.NO_PASS, 'R38_R8_DEVELOPMENT_ONLY_NOT_INDEPENDENT_QUALITY'),
                              (reading.REVIEW, 'R38_R8_DEVELOPMENT_ONLY_NOT_INDEPENDENT_QUALITY')):
            record = reading.record_of(self.collected(status), 'a' * 40)   # the assembly main writes
            self.assertEqual((record['status'], record['schema'], record['node']), (status, 'R38-R8-L01-SCREEN-v1', 'L01'))
            experience = reading.experience_record(record, 'a' * 40)
            reading.r8_common.experience(experience)
            self.assertEqual(experience['scope'], scope)
            self.assertEqual(reading.decide(record['modules'], record['off_pairing']), status)
            self.assertIn(actions[status], experience['next_action'])
            self.assertTrue(any(text.startswith('L5-trainable: ') for text in experience['negative_findings']))
            self.assertIn('18 shards', experience['actual_generation'])
            self.assertIn('18 shards, 18000 s', experience['resource_usage'])
            if status == reading.FAILED:
                self.assertTrue(any('OFF pairing of the arm shared differs from the base' in text
                                    for text in experience['negative_findings']))
                self.assertIn('are not read', experience['next_action'])
            else:
                self.assertTrue(any('not an independent evaluation' in text for text in experience['negative_findings']))
                self.assertTrue(any('reproduces the base generation' in text for text in experience['positive_findings']))
        with self.assertRaises(RuntimeError):
            reading.record_of(dict(self.collected(reading.NO_PASS), off_pairing={'L5': {'holds': True}}), 'a' * 40)

    def test_the_plan_is_covered(self):
        self.assertEqual(reading.screen.SHARDS * len(reading.screen.PLAN), 18)
        self.assertEqual((reading.ARTIFACT, reading.STATUSES[0]), ('screen.json', reading.FAILED))

    def test_every_attribute_of_the_reading_modules_resolves(self):
        sys.path.insert(0, str(ROOT / 'tests/r38_r8'))
        import test_static_names
        known = {'r8_common': reading.r8_common, 'loop_worker': reading.loop_worker,
                 'loop_reading': reading.loop_reading, 'screen': reading.screen}
        self.assertEqual(test_static_names.attribute_errors(
            Path(reading.__file__).read_text(encoding='utf-8'), known), [])


if __name__ == '__main__':
    unittest.main()
