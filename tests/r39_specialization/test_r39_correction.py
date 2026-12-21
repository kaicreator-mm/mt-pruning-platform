"""Adversarial cases for #153. Only synthetic data in this module."""
import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

S = Path(__file__).resolve().parents[2] / 'scripts' / 'r39_specialization'
for directory in (S, S / 'f01_sft', S / 'e02_engram', S / 'k01_teacher', Path(__file__).parent):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import admission
import common
import e02_node
import f01_gate
import f01_node
from test_f01_sft import arm, complete_marks, REF, WORSE


def pair(n, **values):
    return dict(dict(id=str(n), group='g', family='f', role='fit', direction='zh-my',
                     track='L', state='IN_DATASET', kind='pair', source='s%d' % n, target='t%d' % n), **values)


def review(group, use='loop'):
    return {'purpose': use, 'snapshot_sha256': 'abc', 'reviews': [
        {'decision': 'ACCEPT', 'unit': admission.identity(group, use), 'reviewer': 'synthetic-test',
         'checks': dict.fromkeys(admission.required(use), True), 'evidence': 'fixture'}]}


class Admission(unittest.TestCase):
    def test_complete_group_or_nothing(self):
        rows = [pair(1), pair(2)]
        doc = review(rows)
        self.assertEqual(admission.reviewed(rows, 'abc', 'loop', doc), rows)
        for bad in [[pair(1)], rows + [pair(3)], [pair(1), pair(2, role='cal')],
                    [pair(1), pair(2, role='dev_probe')], [pair(1), pair(2, target='t1')],
                    [pair(1), pair(2, direction='my-zh')], [pair(1), pair(2, group='other')],
                    [pair(1), pair(2, source='changed')]]:
            with self.assertRaises(RuntimeError):
                admission.reviewed(bad, 'abc', 'loop', doc)
        for changes in ({'decision': 'PENDING'}, {'reviewer': ''}, {'evidence': ''},
                        {'checks': {'meaning': True}}, {'unit': admission.identity(rows[:1], 'loop')}):
            bad = copy.deepcopy(doc)
            bad['reviews'][0].update(changes)
            with self.assertRaises(RuntimeError):
                admission.reviewed(rows, 'abc', 'loop', bad)
        for purpose, digest in [('sft', 'abc'), ('loop', 'old')]:
            with self.assertRaises(RuntimeError):
                admission.reviewed(rows, digest, purpose, doc)

    def test_exclude_repeated_sources_and_other_roles(self):
        rows = [pair(1, track='FT'), pair(2, track='B2', source='s1'), pair(3, track='B6'),
                pair(4, track='FT', role='dev_probe'), pair(5, track='FT', state='ISOLATED_EVALUATION_OVERLAP')]
        groups, held = admission.units(rows, 'teacher_source')
        self.assertEqual((groups, held), ([[rows[2]]], rows[:2]))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(admission, 'snapshot', return_value=(rows, 'abc')):
            p = Path(tmp) / 'review'
            pin = common.write_new(p, review(groups[0], 'teacher_source'))
            name = 'R39_TEACHER_SOURCE_REVIEW'
            with mock.patch.dict(os.environ, {name: str(p), name + '_SHA256': pin}):
                self.assertEqual(admission.admitted(tmp, 'teacher_source'), (groups[0], pin))
                p.write_text('{}')
                with self.assertRaises(RuntimeError):
                    admission.admitted(tmp, 'teacher_source')

    def test_b5_needs_two_distinct_variants(self):
        rows = [pair(i, track='B5', variant_id='A') for i in (1, 2)]
        self.assertFalse(admission.units(rows, 'loop')[0])
        rows[1]['variant_id'] = 'B'
        self.assertEqual(admission.units(rows, 'loop')[0], [rows])


class Decisions(unittest.TestCase):
    def test_missing_controls_do_not_imply_attribution(self):
        def arm_value(gain):
            return {'gate': {'base': {'sha256': 'same'}}, 'semantic': {'read': True,
                    'sets': {'all': {d: {'candidate': {'correct': 90, 'major': 0}, 'net_repairs': gain}
                                     for d in common.DIRECTIONS}}}}
        arms = {'memory': arm_value(1)}
        self.assertIsNone(e02_node.attribution(arms))
        arms.update({name: arm_value(0) for name in ('shuffled', 'adapter', 'hint')})
        self.assertTrue(e02_node.attribution(arms))
        arms['hint'] = arm_value(1)
        self.assertFalse(e02_node.attribution(arms))
        arms['adapter']['semantic']['read'] = False
        self.assertIsNone(e02_node.attribution(arms))

    def test_pair_identity_including_hint(self):
        a = dict(key='k', prompt_ids=[1, 2, 3], budget=60)
        b = dict(a, prompt_ids=[9, 8, 7, 6], budget=1,
                 hint=dict(base_prompt_sha256=f01_gate.prompt_digest(a['prompt_ids']), appended_tokens=1))
        self.assertFalse(f01_gate.same_decoding([a], [b], True))
        self.assertFalse(f01_gate.same_decoding([a], [b], True, expected={'k': ([1, 2, 3], 60, [1, 2, 4, 3], 60, b['hint'])}))
        with self.assertRaises(RuntimeError):
            f01_gate.paired([a, a], [b])

    def test_live_record_pair_gate_and_mark_binding(self):
        marks = complete_marks()
        def records(text):
            return [dict(row, **{k: m[k] for k in ('key', 'direction', 'screen')})
                    for row, m in zip(arm(192, text), marks)]
        base, other = records(WORSE), records(REF)
        # Reduce only bootstrap cost. Recompute actual scores, pairing, semantic counts and file hashes.
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(common, 'RESULTS', Path(tmp)), \
                mock.patch.object(f01_gate, 'family_bootstrap', return_value=[0, 0]), \
                mock.patch.object(f01_gate, 'row_bootstrap', return_value=[0, 0]):
            root = Path(tmp)
            base_pin = common.write_new(root / 'base', base)
            other_pin = common.write_new(root / 'records.json', other)
            plan = {'base': {'baseline_records': str(root / 'base'), 'baseline_records_sha256': base_pin,
                             'baseline_budget_sha256': 'budget', 'arm': 'hf18-fp16'}}
            digest = common.write_new(root / 'F01' / 'plan.json', plan)
            train = {'plan': {'file': 'plan.json', 'sha256': digest}}
            worker = dict(arm='hf18-fp16', variant='candidate', status='RUN_COMPLETE', budget={'sha256': 'budget'}, records={'sha256': other_pin})
            gate = dict(f01_gate.gate(base, other), base={'sha256': base_pin}, candidate={'sha256': other_pin})
            envelope = dict(marks=marks, base_sha256=base_pin, candidate_sha256=other_pin,
                            marks_sha256=common.sha(common.canonical(marks)))
            path = root / 'marks'
            common.write_new(path, envelope)

            def run():
                return f01_node.evidence(root, 'F01', train, plan, worker, gate, path, None)

            panel, bound = run()
            self.assertEqual(f01_node.decide(gate, bound, panel)[0], 'PASS')
            for key in ('base_sha256', 'candidate_sha256', 'marks_sha256'):
                path.write_text(json.dumps(dict(envelope, **{key: 'stale'})))
                with self.assertRaises(RuntimeError):
                    run()
            path.write_text(json.dumps(envelope))
            gate['mechanical']['screen_64'] = False
            with self.assertRaisesRegex(RuntimeError, 'gate replay'):
                run()
            (root / 'records.json').write_text('[]')
            with self.assertRaisesRegex(RuntimeError, 'hashes'):
                run()


class Rerun(unittest.TestCase):
    def test_completed_candidates_resume_without_model_and_detect_damage(self):
        import rerun
        if not __import__('importlib').util.find_spec('torch'):
            self.skipTest('torch unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / (common.sha('k') + '.json')
            prompt = [('k', [100], 10)]
            entry = {'id': 'k', 'plan_sha256': 'p', 'text': 'test',
                     'text_sha256': common.text_sha('test')}
            common.write_new(path, entry)
            self.assertEqual(rerun.run_teacher({}, prompt, root, 'p', 1), 0)
            with self.assertRaises(RuntimeError):
                rerun.run_teacher({}, prompt, root, 'new', 1)
            entry['text'] = 'changed'
            path.write_text(json.dumps(entry))
            with self.assertRaises(RuntimeError):
                rerun.run_teacher({}, prompt, root, 'p', 1)

    def test_isolated_cli_imports(self):
        import subprocess
        for entry in ('admission.py', 'rerun.py', 'r39_route.py', 'f01_sft/f01_gate.py', 'f01_sft/f01_node.py'):
            with self.subTest(entry=entry):
                result = subprocess.run([sys.executable, '-I', '-B', str(S / entry), '--help'],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
