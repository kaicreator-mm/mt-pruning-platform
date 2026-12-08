import hashlib,json,pathlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r1/l01'
def read(n):return json.loads((D/n).read_text())
class LayerTrace(unittest.TestCase):
 def setUp(self):self.x=read('layer-trace-result.json')
 def test_source_binding(self):
  self.assertEqual(self.x['plan_sha256'],hashlib.sha256((D/'layer-trace-plan.json').read_bytes()).hexdigest())
  self.assertEqual(read('layer-trace-plan.json')['prior_result_sha256'],hashlib.sha256((D/'native-cache-result.json').read_bytes()).hexdigest())
 def test_observer_effect_control(self):
  self.assertEqual(self.x['exit'],0);self.assertTrue(self.x['observer_preserves_production'])
  self.assertTrue(all(q['bit_exact'] for r in self.x['rows'] for q in r['observer_control'].values()))
 def test_localization(self):
  for r in self.x['rows']:
   self.assertEqual(r['trace_count'],288)
   self.assertEqual(r['first_observed_relative_l2_gt_1e_5'],'attn_out-0')
   self.assertTrue(r['trace_comparisons']['attn_norm-0']['bit_exact'])
   self.assertGreater(r['trace_comparisons']['attn_out-0']['relative_l2'],1e-5)
   self.assertGreater(r['trace_comparisons']['l_out-47']['relative_l2'],r['trace_comparisons']['attn_out-0']['relative_l2'])
 def test_gate_not_waived(self):
  self.assertFalse(self.x['original_gate_waived']);self.assertEqual(self.x['new_free_generation_requests'],0)
  self.assertTrue(all(r['observed_logits_chunk_token']['relative_l2']>.02 for r in self.x['rows']))
if __name__=='__main__':unittest.main()
