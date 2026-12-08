import json,hashlib,pathlib,unittest
R=pathlib.Path(__file__).resolve().parents[3];D=R/'docs/research/r38-r1/l01'
def read(n):return json.loads((D/n).read_text())
class Native(unittest.TestCase):
 def test_build(self):
  b=read('native-build-result.json')
  self.assertEqual(b['status'],'ACTUAL_NATIVE_TRAINABLE_STATE_RUNTIME_BUILD')
  self.assertEqual(hashlib.sha256((D/'native-build-plan.json').read_bytes()).hexdigest(),b['plan_sha256'])
  self.assertEqual(hashlib.sha256((R/'scripts/r38_r1/l01/native_state_input.hpp').read_bytes()).hexdigest(),b['header_sha256'])
 def test_actual_primary_negative(self):
  x=read('native-cache-result.json')
  self.assertEqual(hashlib.sha256((D/'native-cache-plan.json').read_bytes()).hexdigest(),x['plan_sha256'])
  self.assertEqual(x['status'],'ACTUAL_NATIVE_TECHNICAL_WITNESS_NEGATIVE')
  self.assertEqual(x['gates'],dict(off_exact=True,zero_identity=True,nonzero_effect=True,cache=False,memory=True,full_context=True))
  self.assertFalse(x['trained_candidate'])
 def test_cache_baseline_also_fails(self):
  x=read('native-cache-result.json')
  for a in ('original','off','zero','nonzero'):
   for r in x['cache'][a]:
    self.assertGreater(r['chunk_token']['relative_l2'],.02)
    self.assertTrue(r['chunk_reset']['bit_exact']);self.assertTrue(r['token_rewind']['bit_exact'])
 def test_matched_shape_posthoc(self):
  x=read('native-cache-delta-result.json')
  self.assertEqual(x['raw_logit_hashes_verified'],33);self.assertEqual(x['log_hashes_verified'],4)
  self.assertTrue(all(r['original_off']['bit_exact'] for r in x['rows']))
  self.assertTrue(all(r['off_zero']['argmax_equal'] for r in x['rows']))
  self.assertGreater(max(r['off_zero']['relative_l2'] for r in x['rows']),0)
  self.assertFalse(x['absolute_gate_unchanged'])
 def test_no_free_generation(self):
  self.assertEqual(read('native-cache-result.json')['new_free_generation_requests'],0)
  self.assertTrue(read('native-cache-result.json')['runs']['nonzero']['actual_context2048'])
if __name__=='__main__':unittest.main()
