import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/reference_eval'))
from direct_feasibility import work,screen
from request_registry import ARMS
class TestDirectFeasibility(unittest.TestCase):
    def fixture(self):
        p=dict(max_new_generation_requests=192,base_sha256='b'*64,arms=[dict(id=k,updates=0 if k=='FUSION_OFF' else 22,extra_physical_block_visits=4 if k.startswith('L15') else 1 if k.startswith('L3_') and k!='L3_RESIDUAL' else 0) for k in ARMS],eval_roles={})
        ev={}
        for role in ('calibration','selection'):
            items=[]
            for i in range(16):
                g=f'{role}-{i}';q=dict(group=g,direction='my-zh' if i<8 else 'zh-my',request_sha256='a'*64)
                items.append(q);ev[g]=dict(**q,role=role,ids=[1]*150)
            p['eval_roles'][role]=items
        return p,ev,{k:'c'*64 for k in ARMS if k!='FUSION_OFF'}
    def test_cost_arithmetic(self):
        self.assertEqual(work(150,12),(1866,sum(i*(i+1)//2 for i in range(150,162))))
        self.assertEqual(work(1408)[0],640*1408+640*639//2)
        with self.assertRaises(ValueError):work(1409)
    def test_all_rows_no_implicit_pass(self):
        p,e,c=self.fixture();r=screen(p,e,c,'d'*64)
        self.assertEqual(len(r['rows']),192)
        self.assertEqual(r['summary']['qualified'],0)
        self.assertEqual(r['rows'][95]['role'],'calibration')
        self.assertEqual(r['rows'][96]['role'],'selection')
        self.assertTrue(all(not x['time_bound_qualified'] for x in r['rows']))
    def test_identity_drift(self):
        p,e,c=self.fixture();e['calibration-0']['role']='selection'
        with self.assertRaises(ValueError):screen(p,e,c,'d'*64)
