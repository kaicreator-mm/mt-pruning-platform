import json,pathlib,hashlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r2/t01/repair-witness-preflight'
class Preflight(unittest.TestCase):
 def test_actual_asset_identity(self):
  p=D/'asset-preflight.json';x=json.loads(p.read_text())
  self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),'fd910f432493a9352c299ade8f3007f111435eab30cddefe02e2d88bad85c767')
  self.assertEqual(len(x['arms']),8)
  self.assertEqual(sum(a['historical_outputs_verified'] for a in x['arms']),2602)
  self.assertEqual(sum(a.get('prior_bridge_observed_tensors',0) for a in x['arms']),4326)
  self.assertEqual(sum(a['bridge_required'] for a in x['arms']),5)
  self.assertTrue(all(a['repaired_bridge_parity']=='UNMEASURED' for a in x['arms'] if a['bridge_required']))
  self.assertEqual(x['consumed']+x['reserved'],x['cap'])
  self.assertEqual(x['new_updates']+x['new_generation_requests']+x['model_configurations_new'],0)
  self.assertFalse(x['model_execution_authorized'])
