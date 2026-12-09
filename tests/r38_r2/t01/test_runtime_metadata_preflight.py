import pathlib,json,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r2/t01/complete-witness-delta'
class ActualMetadata(unittest.TestCase):
 def test_actual(self):
  x=json.loads((D/'runtime-metadata-preflight.json').read_text())
  self.assertEqual(len(x['configs']),29)
  self.assertEqual(sum(a['causal_direct'] for a in x['configs']),8)
  self.assertEqual(len(x['historical_controls']),8)
  for a in x['historical_controls']:
   n=52 if a['arm'] in ('loop_zero','loop_trained') else 48
   self.assertEqual(a['logical_kv_layers'],n);self.assertEqual(a['kv_mib'],4*n)
  self.assertEqual(x['model_launches'],0);self.assertEqual(x['actual_repaired_causal'],'NOT_RUN')
  c=json.loads((D/'causal-build.json').read_text());self.assertEqual(c['model_configs'],0)
