import hashlib,json,pathlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r1/l01'
def read(n):return json.loads((D/n).read_text())
def sha(n):return hashlib.sha256((D/n).read_bytes()).hexdigest()
class Diagnose(unittest.TestCase):
 def test_attention_actual_control(self):
  x=read('attention-trace-result.json');self.assertEqual(x['exit'],0);self.assertTrue(x['observer_preserves_production'])
  self.assertEqual(x['plan_sha256'],sha('attention-trace-plan.json'))
  for r in x['rows']:
   self.assertEqual(r['trace_count'],6)
   self.assertTrue(all(v['bit_exact'] for v in r['observer_control'].values()))
   t=r['trace_comparisons'];self.assertTrue(t['attn_norm-0']['bit_exact'])
   self.assertTrue(all(t[k+'cur-0']['relative_l2']>1e-5 for k in ('Q','K','V')))
   self.assertGreater(t['kqv_out-0']['relative_l2'],t['Qcur-0']['relative_l2'])
 def test_native_route_observer_limit(self):
  x=read('router-trace-result.json');self.assertEqual(x['plan_sha256'],sha('router-trace-plan.json'))
  self.assertEqual(x['exit'],0);self.assertFalse(x['observer_preserves_production']);self.assertEqual(x['causal_attribution'],'DIAGNOSTIC_ONLY')
  self.assertEqual(sum(v['bit_exact'] for r in x['rows'] for v in r['observer_control'].values()),1)
  self.assertEqual(x['rows'][0]['route_comparisons']['ffn_moe_topk-9']['common'],7)
 def test_exact_weight_replay(self):
  x=read('router-replay-result.json');self.assertEqual(x['trace_result_sha256'],sha('layer-trace-result.json'))
  self.assertEqual(x['model_sha256'],'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170')
  self.assertEqual(len(x['rows']),6);self.assertEqual(len(x['l0_projection_layouts']),4)
  self.assertTrue(all(v['type']=='F16' for v in x['l0_projection_layouts'].values()))
  for r in x['rows']:
   self.assertEqual(r['common'],7 if r['directions']=='my-zh' else 8)
   self.assertTrue(all(len(v['slots'])==len(set(v['original_ids']))==8 and v['boundary_margin']>=0 for v in r['arms'].values()))
   if r['directions']=='my-zh':self.assertLess(r['arms']['chunk']['boundary_margin'],.001)
 def test_no_gate_change(self):
  for n in ('attention','router'):
   x=read(n+'-trace-result.json');self.assertFalse(x['original_gate_waived']);self.assertEqual(x['new_free_generation_requests'],0)
  self.assertEqual(read('router-replay-result.json')['new_model_requests'],0)
if __name__=='__main__':unittest.main()
