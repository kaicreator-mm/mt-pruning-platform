import hashlib,json,pathlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r1/l01'
class ShapeDiagnosis(unittest.TestCase):
 def setUp(self):
  self.p=json.loads((D/'cuda-shape-diagnosis-plan.json').read_text())
  self.x=json.loads((D/'cuda-shape-diagnosis-result.json').read_text())
 def test_predeclared_single_factors(self):
  self.assertEqual(self.p['variants'],{'no_fusion':{'GGML_CUDA_DISABLE_FUSION':'1'},'cublas_f32':{'GGML_CUDA_CUBLAS_COMPUTE_TYPE':'f32'}})
  self.assertEqual(self.p['absolute_rel_l2_limit'],.02)
  self.assertEqual(hashlib.sha256((D/'cuda-shape-diagnosis-plan.json').read_bytes()).hexdigest(),self.x['plan_sha256'])
 def test_actual_negative(self):
  for a in self.x['results'].values():
   self.assertEqual(a['exit'],0);self.assertFalse(a['absolute_cache_gate'])
   self.assertEqual(len(a['rows']),2);self.assertEqual(len(a['logit_hashes']),8)
   for r in a['rows']:
    self.assertGreater(r['chunk_token']['relative_l2'],.02)
    self.assertTrue(r['chunk_token']['argmax_equal'])
    self.assertTrue(r['chunk_reset']['bit_exact']);self.assertTrue(r['token_rewind']['bit_exact'])
 def test_scope(self):
  self.assertEqual(self.x['new_free_generation_requests'],0)
  self.assertEqual(self.x['qualification'],'NOT_ESTABLISHED')
  self.assertEqual(self.p['prior_result_sha256'],hashlib.sha256((D/'native-cache-result.json').read_bytes()).hexdigest())
if __name__=='__main__':unittest.main()
