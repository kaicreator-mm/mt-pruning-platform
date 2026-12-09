import importlib.util,json,pathlib,unittest
ROOT=pathlib.Path(__file__).resolve().parents[3]
p=ROOT/'scripts/r38_r2/a01/build_evidence_map.py';s=importlib.util.spec_from_file_location('map',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Map(unittest.TestCase):
 def test_reproduce(self):
  r=m.make(ROOT/'docs/research');self.assertEqual(r,json.loads((ROOT/'docs/research/r38-r2/a01/historical-layer-map.json').read_text()))
  self.assertEqual([x['layer'] for x in r['layers']],list(range(48)))
  self.assertEqual(r['historical_route_layer_count'],47);self.assertEqual(r['historical_layer_rows'],29184)
  self.assertEqual(r['historical_same_state_oracle_layers'],[3,15,30,33])
 def test_unknown_and_bounded(self):
  r=m.make(ROOT/'docs/research')
  self.assertTrue(all(x['causal_language_function']=='UNKNOWN' and x['band_context_not_layer_measurement'] for x in r['layers']))
  self.assertEqual(r['new_fit_cal_groups'],0);self.assertEqual(r['new_teacher_calls'],0)
  self.assertLessEqual(len(r['candidate_hypotheses']['loop']),3);self.assertLessEqual(len(r['candidate_hypotheses']['engram']),3)
  self.assertTrue(r['candidate_hypotheses']['selection_status'].startswith('HYPOTHESES_ONLY'))
if __name__=='__main__':unittest.main()
