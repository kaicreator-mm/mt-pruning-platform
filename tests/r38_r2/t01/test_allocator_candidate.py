import hashlib,json,pathlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r2/t01/repair-candidate-v1'
class AllocatorCandidate(unittest.TestCase):
 def test_actual_fixture_and_identity(self):
  x=json.loads((D/'summary.json').read_text());r=json.loads((D/'fixture-v1/result.json').read_text())
  for p,h in x['receipt_hashes'].items():self.assertEqual(hashlib.sha256((D/p).read_bytes()).hexdigest(),h)
  self.assertEqual(x['candidate_count'],1);self.assertFalse(x['model_execution_authorized']);self.assertEqual(x['model_configurations_new'],0)
  a,b=[r['results'][k]['rows'] for k in ('original','candidate')]
  self.assertEqual(len(a),16);self.assertEqual(set(a),set(b))
  for k in a:
   if k.startswith(('target ','scheduler_target ')):
    self.assertEqual((a[k]['overlap'],b[k]['overlap']),(1,0));self.assertEqual(b[k]['bytes']-a[k]['bytes'],3072)
   else:self.assertEqual(a[k],b[k])
 def test_no_hidden_configs(self):
  x=json.loads((D/'eight-config-gate-map.json').read_text())
  self.assertEqual(len(set(x['arms'])),8);self.assertEqual(x['consumed_before']+x['remaining'],17)
  self.assertFalse(x['model_execution_authorized']);self.assertTrue(x['status'].startswith('MODEL_EXECUTION_HOLD'))
if __name__=='__main__':unittest.main()
