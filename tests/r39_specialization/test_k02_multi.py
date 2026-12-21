"""R39-DENSE-R1 K02A to K02E: the distillation arms of the multi-teacher increment over the common sources of K01E
(scripts/r39_specialization/k02_distill/k02_multi.py). Synthetic teachers, sets and receipts; nothing is read from
the data root and nothing is written into the real tree."""
import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'k02_distill',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'k01_teacher',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p01_baseline',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'f01_sft'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import f01_node  # noqa: E402
import k02_multi  # noqa: E402
import k02_node  # noqa: E402
import k02_rows  # noqa: E402
import k02_train  # noqa: E402
from tests.r39_specialization.test_k02_distill import Tree  # noqa: E402

TEACHERS = ('gemini', 'k128', 'hy-mt3-7b')
REJECTED = {'k128': ['fit-my-zh-00']}                 # the rows a teacher does not qualify on: out of the common sources
KEPT = {'k128': ['fit-zh-my-01'], 'gemini': ['fit-zh-my-02']}   # rows where the rule keeps a teacher sequence
RUN = {'name': 'run-x', 'status': 'PASS', 'gate': {'base': {}, 'mechanical': {}},
       'candidate_run': {'adapter': {'files': {'adapter_model.safetensors': 'a' * 64}},
                         'speed': {'wall_seconds': 1.0, 'peak_allocated_mib': 1}},
       'semantic': {'read': False, 'sets': None},
       'training': {'trainable_parameters': 1, 'data': {'rows_trained_on': 23},
                    'cal_readings': [{'selection_reading': 2.0}, {'selection_reading': 1.0}],
                    'actual_training_updates': 10, 'actual_training_tokens': 100, 'wall_seconds': 1.0,
                    'training_quality': {'loss_first_step': 3.0, 'loss_mean_last_10': 1.5}, 'checks': {'a': True}}}
NOT_WEAKER = {'complete': True, 'holds': True, 'chrfpp_not_lower_in_each_direction': True, 'rows_turned_major_against_the_base': {}}


def setup(tree, teachers=('k128', 'hy-mt3-7b')):
    """Two bound teacher sets over the fit rows of the tree, the selection of K01E over their common sources and the
    receipts the plans read (K01A, K01C, K01D, K01E)."""
    fit = [row for row in tree.rows if row['role'] == 'fit']
    sets = {}
    for name in teachers:
        directory = tree.root / name
        directory.mkdir()
        (directory / 'plan.json').write_text('{}', encoding='utf-8')
        accepted = []
        for row in fit:
            if row['id'] in REJECTED.get(name, []):
                continue
            text = '%s ' % name + row['target']
            common.write_new(directory / (common.sha(row['id']) + '.json'),
                             {'id': row['id'], 'plan_sha256': 'plan-%s' % name, 'text': text, 'text_sha256': common.text_sha(text)})
            accepted.append({'id': row['id'], 'direction': row['direction'], 'decision': 'ACCEPT', 'key': common.sha(row['id'])[:12]})
        file = tree.root / ('%s-set.json' % name)
        common.write_new(file, {'node': 'K01', 'part': 'teacher_set', 'status': 'BOUND', 'disputes_left': [], 'undecided': 0,
                                'rows': accepted, 'candidates_directory': str(directory), 'plan_sha256': 'plan-%s' % name})
        sets[name] = [{'file': str(file), 'sha256': common.sha256_file(file)}]
    common_rows = [row for row in fit if all(row['id'] not in REJECTED.get(name, []) for name in teachers)]
    selection = []
    for row in common_rows:
        kept = [name for name in KEPT if name in teachers and row['id'] in KEPT[name]]
        selection.append({'id': row['id'], 'direction': row['direction'], 'label': 'FT', 'teacher': kept[0] if kept else 'reference',
                          'standing': {}, 'reason': 'kept' if kept else 'the verified reference'})
    ids = [row['id'] for row in common_rows]
    arms = {name: [{'id': i, 'teacher': name, 'candidates_directory': str(tree.root / name)} for i in ids] for name in teachers}
    arms['reference'] = [{'id': i, 'teacher': 'reference'} for i in ids]
    arms['multi'] = [dict(r, candidates_directory=str(tree.root / r['teacher']) if r['teacher'] != 'reference' else None) for r in selection]
    value = {'node': 'K01E', 'teachers_compared': sorted(teachers), 'interim_without_gemini': 'gemini' not in teachers, 'sets': sets,
             'common_rows': len(ids), 'selection': selection, 'arms': arms,
             'best_teacher': dict.fromkeys(common.DIRECTIONS, 'reference')}       # as k01e_node writes it: no count by teacher
    file = common.RESULTS / 'K01E' / 'selection-test.json'
    common.write_new(file, value)
    reading = {d: {'candidates': 12, 'accepted': 12, 'acceptance_rate': 1.0, 'common': 11, 'standing': {'equal': 11}} for d in common.DIRECTIONS}
    receipt = {'node': 'K01E', 'status': 'PASS', 'recorded_at': '2026-12-21T00:30:00Z', 'rule': {'file': 'selection-rule-v1.json', 'sha256': 'f' * 64},
               'selection': {'file': file.name, 'sha256': common.sha256_file(file)}, 'sets': sets,
               'readings': {'teachers': {name: reading for name in teachers},
                            'selected_by_teacher': dict(Counter(r['teacher'] for r in selection))}}
    common.write_new(common.RESULTS / 'K01E' / 'receipt-test.json', receipt)
    for node, name in (('K01C', 'k128'), ('K01B', 'gemini'), ('K01D', 'hy-mt3-7b')):
        if name in sets:
            common.write_new(common.RESULTS / node / 'receipt.json',
                             {'node': node, 'status': 'PASS', 'training_admitted': node != 'K01D', 'recorded_at': '2026-12-21T00:20:00Z',
                              'teacher_set': sets[name][0], 'sets': [{'name': name, **sets[name][0]}]})
    common.write_new(common.RESULTS / 'K01A' / 'receipt.json', {'node': 'K01A', 'status': 'PASS', 'recorded_at': '2026-12-21T00:10:00Z'})
    return file


def building(tree):
    """k02_rows.build with the tokenizer of the tree."""
    real = k02_rows.build
    return patch.object(k02_multi.k02_rows, 'build', lambda sets, root, only=None, chosen=None: real(sets, root, tree.tokenizer, only=only, chosen=chosen))


class Multi(unittest.TestCase):
    def test_the_rows_of_the_multi_selection_train_the_reference_where_the_rule_kept_it(self):
        with Tree() as tree:
            file = setup(tree)
            prov = k02_multi.provenance('K02C', file)
            with building(tree):
                arms, _, facts = k02_rows.build([], tree.data, chosen=prov['chosen'])
            self.assertEqual(sorted(prov['chosen']), sorted(r['id'] for r in arms['distill']))
            self.assertEqual([r['id'] for r in arms['distill']], [r['id'] for r in arms['reference']])
            self.assertEqual((len(arms['distill']), prov['teacher']['rows_kept_the_reference']), (23, 22))
            index = {r['id']: n for n, r in enumerate(arms['distill'])}
            kept = arms['distill'][index['fit-zh-my-01']]           # the rule kept the k128 sequence: the arms differ
            plain = arms['distill'][index['fit-my-zh-01']]          # the rule kept the reference: both arms hold its text
            self.assertNotEqual(kept['labels'], arms['reference'][index['fit-zh-my-01']]['labels'])
            self.assertEqual(plain['labels'], arms['reference'][index['fit-my-zh-01']]['labels'])
            self.assertEqual(facts['rows'], {'distill': dict.fromkeys(common.DIRECTIONS, 11) | {'zh-my': 12},
                                             'reference': dict.fromkeys(common.DIRECTIONS, 11) | {'zh-my': 12}})
            self.assertEqual(sorted(Path(s['file']).name for s in facts['sets']), ['k128-set.json', 'selection-test.json'])       # the teacher the rule kept, and the selection

    def test_the_plan_of_a_teacher_node_reads_the_selection_by_hash_and_the_receipt_that_admitted_the_teacher(self):
        with Tree() as tree:
            file = setup(tree)
            with building(tree):
                value, digest = k02_multi.build_plan('K02B', 'k128', file, tree.data)
            self.assertEqual((value['status'], value['node'], sorted(value['arms'])), ('REGISTERED_BEFORE_TRAINING', 'K02B', ['distill', 'reference']))
            self.assertEqual(value['teacher']['admitted_by']['node'], 'K01C')
            self.assertEqual(value['common']['sha256'], common.sha256_file(file))
            self.assertEqual(value['data']['rows'], {'distill': {'zh-my': 12, 'my-zh': 11}, 'reference': {'zh-my': 12, 'my-zh': 11}})
            self.assertEqual(value['data']['inputs']['restricted_to'], sorted(r['id'] for r in common.read_json(file)['arms']['k128']))
            self.assertEqual((value['steps']['total'], value['steps']['per_epoch'], value['interim_without_gemini']), (10, 1, True))
            self.assertEqual(sorted(value['steps']['sha256_by_arm']), ['distill', 'reference'])
            self.assertEqual(digest, common.sha256_file(common.RESULTS / 'K02B' / 'plan-k128.json'))
            self.assertEqual(value['gate']['screen_64'], k02_multi.k02_common.GATE['screen_64'])
            with building(tree), self.assertRaises(FileExistsError):
                k02_multi.build_plan('K02B', 'k128', file, tree.data)

    def test_the_reference_control_of_every_node_is_one_and_the_same_training(self):
        with Tree() as tree:
            file = setup(tree)
            with building(tree):
                reference, _ = k02_multi.build_plan('K02D', 'refs', file, tree.data)
                self.assertEqual((sorted(reference['arms']), reference['teacher']['k01a_receipt'].keys()), (['reference'], {'file', 'sha256'}))
                for node, name in (('K02B', 'k128'), ('K02C', 'multi'), ('K02E', 'seven')):
                    value, _ = k02_multi.build_plan(node, name, file, tree.data)
                    self.assertEqual(value['steps']['sha256_by_arm']['reference'], reference['steps']['sha256_by_arm']['reference'], node)
                    self.assertEqual(value['data']['rows']['reference'], reference['data']['rows']['reference'])
            seven = common.read_json(common.RESULTS / 'K02E' / 'plan-seven.json')
            self.assertEqual(seven['teacher']['admitted_by']['node'], 'K01D')
            self.assertEqual([Path(s['file']).name for s in seven['data']['inputs']['sets']], ['hy-mt3-7b-set.json'])
            multi = common.read_json(common.RESULTS / 'K02C' / 'plan-multi.json')
            self.assertEqual((multi['teacher']['selected_by_teacher'], multi['teacher']['rows_kept_the_reference']), ({'reference': 22, 'k128': 1}, 22))
            self.assertEqual(len(multi['data']['inputs']['sets']), 2)            # the set of the teacher it kept and the selection
            # a receipt of K01E that carries no count by teacher: counted again from the rows of the selection
            path = common.RESULTS / 'K01E' / 'receipt-test.json'
            value = common.read_json(path)
            del value['readings']['selected_by_teacher']
            path.write_text(json.dumps(value), encoding='utf-8')
            self.assertEqual(k02_multi.provenance('K02C', file)['teacher']['selected_by_teacher'], {'reference': 22, 'k128': 1})

    def test_training_trains_the_arms_that_have_rows_and_no_arm_twice(self):
        trained = []

        def fake(arm, rows, steps, cal, plan, out, **kw):
            trained.append((kw['node'], arm, len(steps)))
            out.mkdir(parents=True)
            common.write_new(out / 'train_receipt.json', {'node': kw['node'], 'arm': arm})
            return {'status': 'TRAINED', 'checks': {}, 'training_quality': {}, 'actual_training_tokens': 0, 'wall_seconds': 0.0}

        with Tree() as tree:
            file = setup(tree, TEACHERS)
            with building(tree):
                k02_multi.build_plan('K02D', 'refs', file, tree.data)
                k02_multi.build_plan('K02B', 'k', file, tree.data)
                with patch.object(k02_multi.k02_train, 'train', fake):
                    k02_multi.train('K02D', 'refs', tree.root / 't-d', tree.data)                  # the reference arm alone: no distillation step
                    self.assertEqual(trained, [('K02D', 'reference', 10)])
                    k02_multi.train('K02B', 'k', tree.root / 't-b', tree.data, wanted=['distill'])  # the arm of the teacher, under the control of K02D
                    self.assertEqual(trained[-1], ('K02B', 'distill', 10))
                    k02_multi.train('K02B', 'k', tree.root / 't-b', tree.data)                       # both arms in the node: the first one is not repeated
                    self.assertEqual(trained[-2:], [('K02B', 'distill', 10), ('K02B', 'reference', 10)])

    def test_nothing_is_planned_from_an_interim_selection_or_from_a_teacher_that_is_not_admitted(self):
        with Tree() as tree:
            file = setup(tree)
            with building(tree), self.assertRaisesRegex(RuntimeError, 'compares no gemini'):
                k02_multi.build_plan('K02A', 'g', file, tree.data)
            path = common.RESULTS / 'K01C' / 'receipt.json'
            path.write_text(json.dumps(dict(common.read_json(path), status='BLOCKED', training_admitted=False)) + '\n', encoding='utf-8')
            with building(tree), self.assertRaisesRegex(RuntimeError, 'K01C has not passed'):
                k02_multi.build_plan('K02B', 'k128', file, tree.data)
            common.write_new(common.RESULTS / 'K01E' / 'receipt-later.json', dict(common.read_json(common.RESULTS / 'K01E' / 'receipt-test.json'),
                                                                                 status='COMPLETE_NEGATIVE', recorded_at='2026-12-21T01:00:00Z'))
            with self.assertRaisesRegex(RuntimeError, 'K01E did not pass'):
                k02_multi.provenance('K02D', file)
            with Tree() as other:
                full = setup(other, TEACHERS)
                prov = k02_multi.provenance('K02A', full)
                self.assertEqual((prov['interim'], prov['teacher']['admitted_by']['node'], len(prov['only'])), (False, 'K01B', 23))

    def test_the_receipt_reads_only_runs_trained_on_the_registered_steps_and_shares_the_control(self):
        fake, weak = RUN, NOT_WEAKER
        with Tree() as tree:
            file = setup(tree)
            with building(tree):
                reference, _ = k02_multi.build_plan('K02D', 'refs', file, tree.data)
                plan, _ = k02_multi.build_plan('K02B', 'k128', file, tree.data)

            def run(node, arm, digest, name):
                out = tree.root / name
                common.write_new(out / 'train_receipt.json', {'node': node, 'data': {'steps_sha256': digest}, 'log': [0] * plan['steps']['total']})
                return str(out)

            control = run('K02D', 'reference', reference['steps']['sha256_by_arm']['reference'], 'control')
            distill = run('K02B', 'distill', plan['steps']['sha256_by_arm']['distill'], 'distill')
            with patch.object(f01_node, 'candidate', lambda *a, **k: dict(fake)), patch.object(f01_node, 'separate', lambda results: []), \
                    patch.object(k02_node, 'against', lambda a, b: {'zh-my': {'chrfpp_sentence_mean': {'difference': 0.1}, 'rows': 96,
                                                                              'rows_with_another_text': 3}}), \
                    patch.object(k02_multi.f01_gate, 'records', lambda path: []), \
                    patch.object(k02_node, 'not_weaker', lambda *a: dict(weak)):
                value, _ = k02_multi.build_receipt('K02B', 'k128', {'distill': distill, 'reference': control}, {}, out_name='test')
                self.assertEqual((value['status'], value['new_candidate'], value['control']['trained_by'], value['control']['shared_from_another_node']),
                                 ('PASS', True, 'K02D', True))
                self.assertTrue(value['same_steps_in_both_arms'])
                self.assertIn('interim', ' '.join(value['not_proven']))
                alone, _ = k02_multi.build_receipt('K02D', 'refs', {'reference': control}, {}, out_name='test')
                self.assertEqual((alone['status'], alone['new_candidate'], alone['comparison'], alone['control']['trained_by']), ('PASS', True, None, 'K02D'))
                import r39_experience
                keys = sorted(r39_experience.routed('K01', 'x')({'work': 'w', 'code_commit': 'c', 'condition': 'c', 'dependencies': {},
                                                                 'detail': 'd', 'failed_on': 'K01', 'acceptance': 'a', 'scope': 's',
                                                                 'recorded_at': '2026-12-20T00:00:00Z'}, []))
                for node, written in (('K02B', value), ('K02D', alone)):
                    record = r39_experience.multi_distillation(written, [], node)
                    self.assertEqual(sorted(record), keys)
                    self.assertTrue(r39_experience.emit(record).startswith('experiment_id:'))
                self.assertIn('K02D', r39_experience.multi_distillation(value, [], 'K02B')['positive_findings'][-1])
                self.assertIn('interim', ' '.join(r39_experience.multi_distillation(value, [], 'K02B')['negative_findings']))
                self.assertNotIn('distillation arm against', ' '.join(r39_experience.multi_distillation(alone, [], 'K02D')['positive_findings']))
            other = run('K02B', 'distill', 'f' * 64, 'other')
            with patch.object(f01_node, 'candidate', lambda *a, **k: dict(fake)), self.assertRaisesRegex(RuntimeError, 'not trained on the steps'):
                k02_multi.build_receipt('K02B', 'k128', {'distill': other, 'reference': control}, {}, out_name='other')
            with self.assertRaisesRegex(RuntimeError, 'without a run'):
                k02_multi.build_receipt('K02B', 'k128', {'reference': control}, {}, out_name='missing')
            self.assertEqual(k02_multi.k02_train.steps_digest([[{'id': 'a'}]])[:12], k02_train.steps_digest([[{'id': 'a'}]])[:12])

    def test_a_second_plan_over_another_selection_of_k01e_is_read_beside_the_first_and_never_becomes_the_receipt_of_the_node(self):
        with Tree() as tree:
            every = setup(tree, TEACHERS)
            # K01E for Gemini alone against the reference: its own selection and receipt, recorded after the comparison of every teacher
            alone = common.read_json(every)
            alone.update(teachers_compared=['gemini'], sets={'gemini': alone['sets']['gemini']},
                         selection=[dict(r, teacher='reference', standing={'gemini': 'equal'},
                                         reason='the verified reference: no candidate stands teacher_better (gemini equal)') for r in alone['selection']],
                         selected_by_teacher={'reference': alone['common_rows']})
            second = common.RESULTS / 'K01E' / 'selection-alone.json'
            common.write_new(second, dict(alone, tag='alone'))
            receipt = common.read_json(common.RESULTS / 'K01E' / 'receipt-test.json')
            common.write_new(common.RESULTS / 'K01E' / 'receipt-zz-alone.json',
                             dict(receipt, recorded_at='2026-12-21T00:40:00Z', teachers_compared=['gemini'], sets={'gemini': receipt['sets']['gemini']},
                                  primary=False, selection={'file': second.name, 'sha256': common.sha256_file(second)}))
            self.assertEqual(common.current_receipt('K01E')[1].name, 'receipt-test.json')     # the comparison of every teacher stays the receipt of K01E
            with building(tree):
                first, _ = k02_multi.build_plan('K02A', 'every', every, tree.data)
                plan, _ = k02_multi.build_plan('K02A', 'alone', second, tree.data)
            self.assertEqual((first['common']['teachers_compared'], plan['common']['teachers_compared'], plan['common']['file']),
                             (sorted(TEACHERS), ['gemini'], 'selection-alone.json'))
            self.assertEqual((plan['steps']['total'], plan['recipe']), (first['steps']['total'], first['recipe']))  # the recipe word for word
            self.assertEqual(k02_multi.provenance('K02A', every)['k01e_receipt']['file'], 'receipt-test.json')
            self.assertEqual(k02_multi.provenance('K02A', second)['k01e_receipt']['file'], 'receipt-zz-alone.json')

            def run(arm, digest, name):
                out = tree.root / name
                common.write_new(out / 'train_receipt.json', {'node': 'K02A', 'data': {'steps_sha256': digest}, 'log': [0] * 10})
                return str(out)

            with patch.object(f01_node, 'candidate', lambda *a, **k: dict(RUN)), patch.object(f01_node, 'separate', lambda results: []), \
                    patch.object(k02_node, 'against', lambda a, b: {}), patch.object(k02_multi.f01_gate, 'records', lambda path: []), \
                    patch.object(k02_node, 'not_weaker', lambda *a: dict(NOT_WEAKER)):
                runs = {arm: run(arm, first['steps']['sha256_by_arm'][arm], 'every-' + arm) for arm in ('distill', 'reference')}
                k02_multi.build_receipt('K02A', 'every', runs, {}, out_name='test')
                runs = {arm: run(arm, plan['steps']['sha256_by_arm'][arm], 'alone-' + arm) for arm in ('distill', 'reference')}
                beside, _ = k02_multi.build_receipt('K02A', 'alone', runs, {}, out_name='zz-alone', supplementary=True)
            self.assertEqual((beside['primary'], beside['control']['shared_from_another_node'], sorted(beside['arms'])), (False, False, ['distill', 'reference']))
            import r39_experience
            record = r39_experience.multi_distillation(beside, [], 'K02A')
            self.assertTrue(record['experiment_id'].endswith('-alone'), record['experiment_id'])     # the plan beside the first, its own record
            self.assertIn('selection-alone.json', record['historical_basis'])
            self.assertEqual(common.current_receipt('K02A')[1].name, 'receipt-test.json')          # written last, the supplementary one does not count
            # a comparison that ran again is read by its newest receipt, and only over the selection it names
            common.write_new(common.RESULTS / 'K01E' / 'receipt-later.json', dict(receipt, status='COMPLETE_NEGATIVE', recorded_at='2026-12-21T02:00:00Z'))
            with self.assertRaisesRegex(RuntimeError, 'K01E did not pass'):
                k02_multi.provenance('K02A', every)
            self.assertEqual(k02_multi.provenance('K02A', second)['k01e_receipt']['file'], 'receipt-zz-alone.json')


if __name__ == '__main__':
    unittest.main()
