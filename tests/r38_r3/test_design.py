"""Static design contract checks; no model or execution authority."""
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[2]
D=json.loads((ROOT/'docs/research/r38-r3/task-dag.json').read_text())
TASKS={t['id']:t for t in D['tasks']}

class Design(unittest.TestCase):
    def test_acyclic_exact_graph(self):
        self.assertEqual(len(D['tasks']),18)
        self.assertEqual(len(TASKS),18)
        self.assertEqual(sum(len(t['dependencies']) for t in TASKS.values()),40)
        seen=set()
        while len(seen)<len(TASKS):
            ready={i for i,t in TASKS.items() if i not in seen and all(e['task'] in seen for e in t['dependencies'])}
            self.assertTrue(ready,'cycle or missing dependency')
            seen.update(ready)
        for t in TASKS.values():
            self.assertEqual(len({e['task'] for e in t['dependencies']}),len(t['dependencies']))
            self.assertTrue(all(e['mode'] in ('POSITIVE','TERMINAL_ONLY') for e in t['dependencies']))
    def test_transition_and_no_dispatch(self):
        self.assertEqual(D['status'],'OWNER_DIRECTION_DESIGN_CANDIDATE_NOT_ACTIVATED')
        self.assertEqual(D['l01_snapshot']['status'],'NONTERMINAL_EXTERNAL_SNAPSHOT')
        self.assertEqual(TASKS['R00']['dependencies'],[])
        for i,t in TASKS.items():
            if i!='R00':self.assertTrue(t['dependencies'])
            self.assertTrue(t['cap']['jit_required'])
        self.assertIn('No V100 interruption',D['common_contract']['resource'])
        self.assertIn('HOLD nonterminal',D['common_contract']['routing'])
    def test_loop_independent_memory(self):
        def ancestors(i):
            a=set()
            for e in TASKS[i]['dependencies']:
                a.add(e['task']);a.update(ancestors(e['task']))
            return a
        self.assertFalse({'NG01','NG02','NG03','X01'} & ancestors('J01'))
        self.assertTrue({'EL07','NG03'} <= ancestors('X01'))
        self.assertTrue({'X01','J01'} <= ancestors('F01'))
        self.assertIn('FULL_TARGET',TASKS['Q01']['deliverable'])
        self.assertEqual(set(e['task'] for e in TASKS['Z01']['dependencies']),set(TASKS)-{'Z01'})
    def test_caps_and_write_scope(self):
        for i,t in TASKS.items():
            c=t['cap']
            self.assertTrue(all(type(c[k]) is int and c[k]>=0 for k in ('candidate_arms','optimizer_steps_all_arms','new_free_generation_requests')))
            self.assertLessEqual(c['candidate_arms'],6)
            if t['resource']=='CPU':self.assertEqual(sum(c[k] for k in ('candidate_arms','optimizer_steps_all_arms','new_free_generation_requests')),0)
            self.assertEqual(t['branch'],'task/r38-r3-'+i.lower())
            self.assertEqual(t['write_set'],[f'{p}/r38-r3/{i.lower()}/' if p=='docs/research' else f'{p}/r38_r3/{i.lower()}/' for p in ('docs/research','scripts','tests')])
        self.assertEqual(TASKS['Q01']['cap']['new_free_generation_requests'],1806)
        self.assertEqual(sum(t['cap']['optimizer_steps_all_arms'] for t in TASKS.values()),5400)
        self.assertEqual(sum(t['cap']['new_free_generation_requests'] for t in TASKS.values()),6158)

if __name__=='__main__':unittest.main()
