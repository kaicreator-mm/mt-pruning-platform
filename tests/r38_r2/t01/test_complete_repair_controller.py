import pathlib,json,sys,unittest
R=pathlib.Path(__file__).resolve().parents[3];sys.path.insert(0,str(R/'scripts/r38_r2/t01'))
from complete_repair_controller import ordered,preflight,ledger_state,output_identity
D=R/'docs/research/r38-r2/t01/complete-witness-delta'
P=json.loads((D/'bound-plan.json').read_text());G=json.loads((D/'gate-binding-status.json').read_text())
class Controller(unittest.TestCase):
 def test_no_authority(self):
  x=preflight(P,G);self.assertEqual(x['status'],'HOLD_PRELAUNCH');self.assertEqual(x['model_launches'],0)
  self.assertIn('logical_kv_causal',x['blockers']);self.assertIn('NO_ACTIVE_DELTA',x['blockers'])
  self.assertEqual(len(x['order']),29)
 def test_count_and_stop(self):
  a,b=[c['id'] for c in ordered(P)[:2]];l=[{'event':'LAUNCH','config':a,'cumulative_consumed':10}]
  self.assertTrue(ledger_state(P,l)['hold'])
  self.assertIsNone(ledger_state(P,l)['next'])
  with self.assertRaises(AssertionError):ledger_state(P,l+[{'event':'LAUNCH','config':b,'cumulative_consumed':11}])
  l.append({'event':'RESULT','config':a,'verdict':'HOLD'})
  self.assertEqual(ledger_state(P,l)['consumed'],10)
  with self.assertRaises(AssertionError):ledger_state(P,l+[{'event':'LAUNCH','config':b,'cumulative_consumed':11}])
 def test_order_and_parity(self):
  a=ordered(P);self.assertEqual(len(a),29);self.assertEqual(a[0]['id'],'direct_repaired__original')
  self.assertTrue(output_identity({'a':'x'},{'a':'x'})['pass'])
  self.assertFalse(output_identity({'a':'x'},{'a':'x','b':'y'})['pass'])
  self.assertFalse(output_identity({'a':'z'},{'a':'x'})['pass'])
 def test_actual_historical_failure(self):
  r=json.loads((D/'historical-loop-zero-gate.json').read_text())
  self.assertEqual(r['positions'],103);self.assertTrue(r['cache_exact'])
  self.assertFalse(r['pass']);self.assertEqual(r['zero_failed_positions'],[{'row':0,'position':228},{'row':1,'position':185},{'row':2,'position':244}])
  self.assertEqual(r['original_absolute_gt_0_02'],100)
