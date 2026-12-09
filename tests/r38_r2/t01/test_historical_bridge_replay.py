import pathlib,json,hashlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r2/t01/complete-witness-delta'
class Replay(unittest.TestCase):
 def test_exact_historical(self):
  p=D/'historical-bridge-replay.json';x=json.loads(p.read_text())
  self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),'e8c8e4c6c70c0f853844bee48db1f54f5d37a69cb5b1b17c4c2041882e2e4d61')
  self.assertEqual(x['repaired_bridge_parity'],'NOT_RUN')
  self.assertEqual(x['model_configs_new'],0)
  self.assertEqual([x['results'][k]['rows'] for k in ('loop','engram')],[412,618])
  self.assertEqual(x['results']['engram']['actual_access_count'],9899)
  for a in x['results'].values():
   self.assertEqual(a['prior_sha256'],a['new_sha256'])
   self.assertTrue(a['exact_previous_evaluation'])
   self.assertLessEqual(a['max_residual'],.005)
   self.assertTrue(all(v['failed']==0 for v in a['arms'].values()))
