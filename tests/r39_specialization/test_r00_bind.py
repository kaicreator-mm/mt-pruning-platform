"""R39-DENSE-R1: R00 decides from what it reads (scripts/r39_specialization/r00_bind.py). No network."""
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import r00_bind  # noqa: E402


def a_base():
    return {'target_tip_equals_planning_commit': True, 'other_i152_branches': [],
            'ancestors_of_planning_commit': {'dag_baseline': True, 'r39_d01': True},
            'worktree': {'planning_commit_is_ancestor': True, 'changed_tracked_paths': 0}}


def a_pack():
    return {name: {'worktree_equals_commit': True} for name in r00_bind.TASK_PACK}


def a_check():
    return {'exit': 0, 'stdout': 'PASS 19 nodes, 33 dependencies, 8 routing checks (planning only)'}


def a_v100():
    return {'status': 'READ', 'gpu': 'Tesla V100-SXM2-16GB, 0 MiB, 16384 MiB, 0 %, 580.196.07', 'compute_apps': [],
            'lease': {'lease': None}, 'wave_or_batch_services': []}


class Decide(unittest.TestCase):
    def test_everything_read_and_quiet_passes(self):
        checks = r00_bind.decide(a_base(), a_pack(), a_check(), a_v100())
        self.assertTrue(all(checks.values()), checks)

    def test_one_failed_reading_fails_its_own_check(self):
        cases = {
            'target_tip_is_the_planning_commit': ('base', lambda b: b.update(target_tip_equals_planning_commit=False)),
            'no_other_i152_branch': ('base', lambda b: b.update(other_i152_branches=['refs/heads/task/x-i152-y'])),
            'dag_baseline_and_r39_d01_are_ancestors': ('base', lambda b: b['ancestors_of_planning_commit'].update(r39_d01=False)),
            'worktree_descends_from_the_planning_commit_without_tracked_change':
                ('base', lambda b: b['worktree'].update(changed_tracked_paths=1)),
            'task_pack_files_equal_the_planning_commit':
                ('pack', lambda p: p[next(iter(p))].update(worktree_equals_commit=False)),
            'dag_check_passes': ('check', lambda c: c.update(exit=1, stdout='')),
            'v100_read': ('v100', lambda v: v.update(status='UNKNOWN')),
            'v100_lease_free_and_gpu_idle': ('v100', lambda v: v['lease'].update(lease={'project': 'audio-kg'})),
            'no_wave_or_batch_service_active': ('v100', lambda v: v.update(wave_or_batch_services=['r8l01-screen3.service'])),
        }
        for name, (part, change) in cases.items():
            parts = {'base': a_base(), 'pack': a_pack(), 'check': a_check(), 'v100': a_v100()}
            change(parts[part])
            checks = r00_bind.decide(parts['base'], parts['pack'], parts['check'], parts['v100'])
            self.assertFalse(checks[name], name)
            # a V100 that cannot be read takes its three readings with it; anything else fails alone
            expected = {'v100_read', 'v100_lease_free_and_gpu_idle', 'no_wave_or_batch_service_active'} \
                if name == 'v100_read' else {name}
            self.assertEqual({k for k, ok in checks.items() if not ok}, expected, name)

    def test_the_preparation_units_of_this_batch_are_not_a_conflicting_wave(self):
        v100 = a_v100()
        v100['wave_or_batch_services'] = ['mt-r39r1-weights-v1.service', 'mt-r39r1-venv-v2.service']
        self.assertTrue(r00_bind.decide(a_base(), a_pack(), a_check(), v100)['no_wave_or_batch_service_active'])
        services = r00_bind.conflicting_services(v100)
        self.assertEqual(services['conflicting'], [])
        self.assertEqual(len(services['own_preparation']), 2)
        v100['wave_or_batch_services'].append('r8l01-screen3.service')
        self.assertEqual(r00_bind.conflicting_services(v100)['conflicting'], ['r8l01-screen3.service'])
        v100['wave_or_batch_services'] = ['mt-r39r2-something.service']
        self.assertEqual(r00_bind.conflicting_services(v100)['conflicting'], ['mt-r39r2-something.service'])
        self.assertEqual(r00_bind.conflicting_services({'status': 'UNKNOWN'}),
                         {'found': [], 'own_preparation': [], 'conflicting': []})

    def test_a_busy_gpu_or_an_unread_lease_is_not_quiet(self):
        v100 = a_v100()
        v100['gpu'] = 'Tesla V100-SXM2-16GB, 2351 MiB, 16384 MiB, 0 %, 580.196.07'
        self.assertFalse(r00_bind.decide(a_base(), a_pack(), a_check(), v100)['v100_lease_free_and_gpu_idle'])
        v100 = a_v100()
        v100['lease'] = {'status': 'UNKNOWN', 'output': '...'}
        self.assertFalse(r00_bind.decide(a_base(), a_pack(), a_check(), v100)['v100_lease_free_and_gpu_idle'])
        v100 = a_v100()
        v100['compute_apps'] = ['1234 python 1000 MiB']
        self.assertFalse(r00_bind.decide(a_base(), a_pack(), a_check(), v100)['v100_lease_free_and_gpu_idle'])
        self.assertIsNone(r00_bind.gpu_memory_used({'status': 'UNKNOWN'}))


class ReadFunctions(unittest.TestCase):
    def test_the_task_pack_is_the_one_at_the_planning_commit(self):
        pack = r00_bind.task_pack()
        self.assertEqual(len(pack), 5)
        self.assertTrue(all(f['worktree_equals_commit'] for f in pack.values()))
        dag = pack['docs/research/r39-specialization/task-dag.json']
        self.assertEqual(dag['blob'], '4fa994360e0ed4476196081192dd48217d2121a9')
        # the working file may be checked out with CRLF; its bytes as committed equal the blob
        self.assertEqual(common.code_sha(common.PLAN), dag['sha256'])

    def test_the_standard_pin_and_what_is_not_run(self):
        pin = r00_bind.standard(None)
        self.assertEqual(pin['version'], '4.19.0')
        self.assertEqual(pin['revision'], '933c4fd3e0e1b9f1a73ed6a9b552077baaf5376c')
        self.assertEqual(pin['repository'], 'kaicreator-mm/ai-development-standard')
        self.assertEqual(pin['revision_resolves_in_mirror'], 'NOT_RUN')

    def test_model_availability_is_read_from_the_v100_listing(self):
        v100 = {'models': {'gguf_dir': {'Hy-MT3-1.8B-Q8_0.gguf': 1908528448, 'Hy-MT3-7B-Q4_K_M.gguf': 5145531232},
                           'hf_home_hub': ['models--tencent--Hy-MT3-30B-A3B'],
                           'dense_manifest': {'status': 'DENSE_FILES_VERIFIED'}}}
        models = r00_bind.models(v100)
        self.assertTrue(models['Hy-MT3-1.8B']['gguf_on_v100'])
        self.assertFalse(models['Hy-MT3-1.8B']['hf_weights_on_v100'])
        self.assertFalse(models['Hy-MT3-7B']['hf_weights_on_v100'])
        self.assertTrue(models['Hy-MT3-30B-A3B K128']['hf_weights_on_v100'])
        self.assertEqual(models['dense_files_manifest'], 'DENSE_FILES_VERIFIED')
        self.assertEqual(r00_bind.models({})['dense_files_manifest'], None)

    def test_an_unreadable_v100_is_unknown_with_the_reason(self):
        self.assertEqual(r00_bind.v100_facts(''), {'status': 'UNKNOWN', 'reason': 'no --v100 given'})

    def test_a_flaky_remote_is_read_again_and_a_dead_one_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / 'attempts'
            command = [sys.executable, '-I', '-c', 'import pathlib,sys\n'
                       'p = pathlib.Path(sys.argv[1])\n'
                       'n = (int(p.read_text()) if p.exists() else 0) + 1\n'
                       'p.write_text(str(n))\n'
                       'sys.exit(0 if n >= 3 else 1)\n', str(marker)]
            self.assertEqual(r00_bind.retried(*command, attempts=5, pause=0), (True, '', '', 3))
        dead = r00_bind.retried(sys.executable, '-I', '-c', 'import sys;sys.exit(2)', attempts=3, pause=0)
        self.assertEqual(dead, (False, '', '', 3))

    def test_the_receipt_names_every_node_identity_and_no_raw_text(self):
        self.assertEqual(r00_bind.PLANNING_COMMIT, '6df1fa212649d793ca30db6ca56ddadeb218a556')
        self.assertEqual(r00_bind.OPERATOR['claim'], '#152@7884402743')
        sources = list(r00_bind.DATA_ROLES)
        for needed in ('FT', 'E1', 'E2', 'E3', 'L', 'E4', 'Gemini Wave01', 'ALT reference candidates'):
            self.assertIn(needed, sources)
        protected = [k for k in r00_bind.DATA_ROLES if 'holdout' in k]
        self.assertEqual(len(protected), 1)
        self.assertEqual(r00_bind.DATA_ROLES[protected[0]]['read_by'], 'nobody')
        self.assertEqual(len(r00_bind.MODEL_ROLES), 4)
        self.assertTrue(r00_bind.PENDING)


if __name__ == '__main__':
    unittest.main()
