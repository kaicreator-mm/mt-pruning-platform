import json,pathlib,unittest,hashlib,math
ROOT=pathlib.Path(__file__).resolve().parents[3];D=ROOT/'docs/research/r38-r2/a01'
class Analysis(unittest.TestCase):
 def test_actual(self):
  x=json.loads((D/'layer-analysis-wave2.json').read_text());a=json.loads((D/'layers-aggregate.json').read_text())
  self.assertEqual(x['aggregate_sha256'],hashlib.sha256((D/'layers-aggregate.json').read_bytes()).hexdigest())
  self.assertEqual(a['rows'],29184);self.assertEqual(x['physical_layers'],48);self.assertEqual(x['lease_rc'],0)
  for i,v in enumerate(x['layer_results']):
   self.assertEqual(v['layer'],i);self.assertEqual(v['metrics'],a['layers'][i]['metrics'])
   self.assertEqual(len(v['metrics']),4)
   for m in v['metrics'].values():
    self.assertEqual(m['sources'],6)
    self.assertTrue(all(math.isfinite(y) for y in m.values()))
    self.assertAlmostEqual(m['fusion_minus_base'],m['fusion_teacher_relative']-m['base_teacher_relative'])
  self.assertEqual(set(x['largest_gap_by_direction_phase'].values()),{47})
 def test_scope(self):
  x=json.loads((D/'layer-analysis-wave2.json').read_text())
  self.assertEqual(x['prior_fit_technical_witness']['first_differing_tensor'],'ffn_shared_out-47')
  self.assertEqual(x['teacher_calls_new'],0);self.assertEqual(x['updates_new'],0)
  self.assertTrue(x['final_candidate_selection'].startswith('HOLD'))
  self.assertTrue(all(r['causal_language_function']=='UNKNOWN' for r in x['layer_results']))
if __name__=='__main__':unittest.main()
