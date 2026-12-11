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

    def test_exact_candidate_convergence(self):
        c=D['common_contract']['candidate_convergence']
        self.assertEqual(set(c['identity_fields']),{'architecture_sha256','weights_manifest_sha256','runtime_sha256','policy_sha256','physical_inventory_sha256','tokenizer_sha256','decoding_sha256'})
        required={'exact_identity','native_receipt','quality_receipt','resource_receipt','adaptive_receipt','three_mechanism_ablation_receipt','exact_baseline_lineage'}
        self.assertEqual(set(TASKS['X01']['candidate_handoff']['full_requires']),required)
        f=TASKS['F01']['candidate_handoff']
        self.assertEqual(set(f['requires']),required)
        self.assertEqual(f['full_source'],'X01 FULL_TARGET_POSITIVE only')
        self.assertEqual(f['identity_match'],'all receipts same exact candidate')
        self.assertTrue(f['partial_not_positive'])
        self.assertEqual(TASKS['EL08']['candidate_handoff']['output'],'distinct exact identity if physical change')
        self.assertEqual(set(TASKS['EL08']['candidate_handoff']['positive_requires']),{'exact_identity','native_receipt','quality_receipt','resource_receipt'})
        self.assertIn('no future implicit switch',TASKS['X01']['candidate_handoff']['baseline'])
        self.assertTrue(TASKS['J01']['candidate_handoff']['no_full_target'])
        self.assertTrue(TASKS['Q01']['candidate_handoff']['require_exact_match'])
        self.assertTrue(TASKS['Q01']['candidate_handoff']['no_repair_on_holdout'])
        self.assertEqual(TASKS['Q01']['dependencies'],[{'task':'F01','mode':'POSITIVE'}])
    def test_data_authority_continuity(self):
        a=D['common_contract']['data_authority']
        self.assertEqual(a['transition']['A01']['issue'],94)
        self.assertEqual(a['transition']['A02C']['issue'],120)
        self.assertEqual(a['transition']['A02']['issue'],95)
        self.assertIn('HOLD',a['transition']['A02']['current'])
        self.assertIn('do not park/orphan',a['transition']['A02']['required'])
        self.assertEqual(TASKS['R00']['data_entry']['handoff'],['A01','A02C','A02'])
        for i in ('EL03','EL04','EL05','EL06'):
            self.assertEqual(TASKS[i]['data_entry']['required'],['CORE_LIMITED'])
            self.assertEqual(TASKS[i]['data_entry']['if_expansion'],['EXPANDED_FIT'])
        for i in ('EL07','EL08'):
            self.assertEqual(set(TASKS[i]['data_entry']['required']),{'CORE_LIMITED','FRESH_RETENTION'})
            self.assertEqual(TASKS[i]['data_entry']['if_expansion'],['EXPANDED_FIT'])
        self.assertEqual(set(TASKS['NG02']['data_entry']['before_actual_table_fit']),{'CORE_LIMITED','EXPANDED_FIT'})
        for i in ('NG03','X01'):
            self.assertEqual(set(TASKS[i]['data_entry']['required']),{'CORE_LIMITED','EXPANDED_FIT','FRESH_RETENTION'})
        self.assertEqual(set(TASKS['Q01']['data_entry']['required']),{'FINAL_NEW','NATIVE200_PROTECTED'})
        self.assertEqual(TASKS['Q02']['data_entry']['required'],['Q13_PRIVATE'])
        for i in ('J01','F01','Z01'):
            self.assertTrue(TASKS[i]['data_entry']['receipts_only'])
        for t in TASKS.values():
            for v in t['data_entry'].values():
                if isinstance(v,list) and v!=['A01','A02C','A02']:
                    self.assertTrue(set(v)<=set(a['receipt_types']))
        self.assertIn('Missing authority HOLD',a['gate_rule'])

    def test_owner_stop_unproven_route(self):
        r=D['common_contract']['l01_owner_stop_routing']
        self.assertEqual(r['administrative_terminal'],'OWNER_STOPPED_INCOMPLETE_SUPERSEDED')
        self.assertEqual(r['runtime_terminal'],'HOLD_NO_REPLAY_IMMUTABLE')
        self.assertEqual((r['completed'],r['unfinished']),(105,87))
        self.assertFalse(r['positive_inheritance'])
        self.assertFalse(r['replay_discontinued_panel'])
        self.assertEqual(set(r['matched_controls']),{'nonloop','shared-loop'})
        self.assertIn('PENDING_INDEPENDENT_ACCEPTANCE',r['status'])
        self.assertIn('OWNER_STOPPED_INCOMPLETE_SUPERSEDED',D['common_contract']['routing'])
        self.assertEqual(TASKS['EL03']['dependencies'],[{'task':'EL02','mode':'POSITIVE'}])
        self.assertEqual(TASKS['EL03']['cap']['optimizer_steps_all_arms'],0)
        self.assertEqual(TASKS['EL03']['cap']['new_free_generation_requests'],0)
        self.assertEqual(TASKS['EL03']['data_entry']['required'],['CORE_LIMITED'])

if __name__=='__main__':unittest.main()
