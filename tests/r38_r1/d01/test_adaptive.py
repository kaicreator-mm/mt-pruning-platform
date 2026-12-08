import unittest,json,pathlib
from mtpruning.r38_r1.routing.adaptive import Calibration,select,plan_visits,execute_sparse
R=pathlib.Path(__file__).resolve().parents[3]
class Router(unittest.TestCase):
 def setUp(self):
  self.kw=dict(ids=(2,3,5,7,11,13,17,19),weights=(.8,.5,.4,.3,.25,.24,.2,.136),bank_ids=tuple(range(64)),checkpoint='fixture',layer=18,visit=0,stratum='zh-my:known',memory_accepted=True,current_context_supported=True,sparse_supported=True)
 def cal(self,k,error=.02,checkpoint='fixture'):
  return Calibration(checkpoint,18,0,'zh-my:known',k,error,8,'fixture-receipt')
 def test_fallback_exact(self):
  x=select(**self.kw);self.assertEqual(x.ids,self.kw['ids']);self.assertEqual(x.weights,self.kw['weights']);self.assertEqual(x.k,8)
 def test_only_calibrated_k(self):
  x=select(**self.kw,calibration=[self.cal(4,.08),self.cal(6)])
  self.assertEqual(x.k,6);self.assertAlmostEqual(sum(x.weights),sum(self.kw['weights']))
 def test_true_reference_call_count(self):
  x=select(**self.kw,calibration=[self.cal(4)]);calls=[]
  def expert(e,v):calls.append(e);return v*e
  y,r=execute_sparse(x,expert,2)
  self.assertEqual(calls,list(self.kw['ids'][:4]));self.assertEqual(r['routed_calls'],4)
  self.assertAlmostEqual(y,sum(2*e*w for e,w in zip(x.ids,x.weights)))
 def test_checkpoint_and_kernel(self):
  self.assertEqual(select(**self.kw,calibration=[self.cal(4,checkpoint='stale')]).k,8)
  self.assertEqual(select(**dict(self.kw,sparse_supported=False),calibration=[self.cal(4)]).k,8)
  self.assertEqual(select(**dict(self.kw,memory_accepted=False),calibration=[self.cal(4)]).k,8)
 def test_loop_sequence_policy(self):
  self.assertEqual(plan_visits(loop_requested=True,sequence_cache_policy_proven=False,extra_visit_calibrated=True),(0,))
  self.assertEqual(plan_visits(loop_requested=True,sequence_cache_policy_proven=True,extra_visit_calibrated=True),(0,1))
 def test_invalid_bank(self):
  with self.assertRaises(ValueError):select(**dict(self.kw,ids=(2,)*8))
 def test_actual_negative(self):
  x=json.loads((R/'docs/research/r38-r1/d01/replay-result.json').read_text())
  self.assertEqual(x['positions'],48);self.assertEqual(x['source_groups'],16)
  self.assertEqual(x['current_evaluation_rows'],0)
  self.assertTrue(all(v['positions_le_5pct']==0 for a in x['summary'].values() for v in a.values()))
  self.assertLessEqual(x['route_weight_bridge_max'],.02);self.assertLessEqual(x['captured_moe_bridge_max'],.15)
if __name__=='__main__':unittest.main()
