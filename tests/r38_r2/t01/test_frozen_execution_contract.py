import pathlib as P,json,hashlib,unittest,sys
R=P.Path(__file__).resolve().parents[3];D=R/'docs/research/r38-r2/t01/complete-witness-delta';S=R/'scripts/r38_r2/t01';sys.path.insert(0,str(S))
from dispatch_repaired_arm import admission
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class FrozenContract(unittest.TestCase):
 def test_actual_replays(self):
  a=json.loads((D/'direct-matrix-replay.json').read_text());b=json.loads((D/'single-bridge-replay.json').read_text())
  self.assertEqual(len(a['rows']),8);self.assertTrue(all(r['cache_exact'] for r in a['rows']))
  self.assertEqual([r['arm'] for r in a['rows'] if not r['numeric_pass']],['loop_zero','engram_zero','engram_reject'])
  self.assertEqual(len(b['rows']),5);self.assertTrue(all(r['exact_historical_per_arm_result'] for r in b['rows']))
  self.assertEqual(sum(r['positions'] for r in b['rows']),1030);self.assertEqual(sum(r['index_count'] for r in b['rows']),9899)
  self.assertFalse(a['repaired_model_qualification'] or b['repaired_model_qualification'])
 def test_identity_and_no_authority(self):
  x=json.loads((D/'frozen-execution-contract.json').read_text())
  self.assertEqual(x['consumed_before']+x['additional_configurations'],38)
  self.assertFalse(x['launch_allowed']);self.assertEqual(x['cap_current'],17)
  self.assertEqual([k for k,v in x['gates'].items() if v['state']!='BOUND'],['exact_activation'])
  for n,h in x['evidence_sha256'].items():self.assertEqual(sha(D/n),h)
  for n,h in x['runtime_scripts'].items():self.assertEqual(sha(S/n),h)
  with self.assertRaisesRegex(RuntimeError,'HOLD'):admission(D/'bound-plan.json',x,{'status':'ACTIVE_EXACT_REVIEWED_DELTA'})
