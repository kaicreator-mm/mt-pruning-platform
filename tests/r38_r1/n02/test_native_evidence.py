import hashlib,json,pathlib,unittest
R=pathlib.Path(__file__).resolve().parents[3];D=R/'docs/research/r38-r1/n02'
def read(n):return json.loads((D/n).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class NativeEvidence(unittest.TestCase):
 def test_exact_build(self):
  p=read('native-build-plan.json');x=read('native-build-result.json')
  self.assertEqual(x['plan_sha256'],sha(D/'native-build-plan.json'))
  self.assertEqual(p['header_sha256'],sha(R/'mtpruning/r38_r1/engram/native_memory.hpp'))
  self.assertEqual(p['hash_header_sha256'],sha(R/'mtpruning/r38_r1/engram/native_hash.hpp'))
 def test_actual_negative_preserved(self):
  x=read('native-witness-result.json');p=read('native-witness-plan.json')
  self.assertEqual(x['plan_sha256'],sha(D/'native-witness-plan.json'))
  self.assertEqual(p['same_schedule_off_zero_reject'],'BIT_EXACT')
  self.assertEqual(x['status'],'ACTUAL_NATIVE_ENGRAM_TECHNICAL_NEGATIVE')
  self.assertEqual(x['gates'],dict(all_arms=True,cache=True,lookup=True,memory=True,nonzero_effect=True,off_exact=True,rejected_exact=False,zero_exact=False))
 def test_lookup_and_assets(self):
  x=read('native-witness-result.json');p=read('native-witness-plan.json')
  self.assertEqual(sum(v['bytes'] for v in p['assets']['nonzero'].values()),7519352)
  self.assertEqual(x['arms']['off']['lookup_batches'],0);self.assertEqual(x['arms']['off']['asset_loads'],0)
  for n in ('zero','nonzero','reject'):
   a=x['arms'][n];self.assertEqual(a['lookup_batches'],542);self.assertTrue(a['lookup_counts_equal']);self.assertEqual(a['asset_loads'],1)
   self.assertEqual(a['lookup_orders'],0 if n=='reject' else 2547)
 def test_matched_shapes(self):
  x=read('native-witness-result.json')
  for n in ('zero','reject'):
   for i in range(2):
    self.assertTrue(x['parity'][n][f'{i}-chunk']['bit_exact'])
    self.assertFalse(x['parity'][n][f'{i}-token']['bit_exact'])
    self.assertTrue(x['parity'][n][f'{i}-token']['argmax_equal'])
  self.assertEqual(x['parity']['zero'],x['parity']['reject'])
  self.assertTrue(all(v['bit_exact'] for v in x['parity']['off'].values()))
 def test_cache_and_limits(self):
  x=read('native-witness-result.json')
  for n,a in x['arms'].items():
   self.assertEqual(a['exit'],0);self.assertEqual(len(a['logits_hashes']),8)
   self.assertLessEqual(a['peak_sampled_mib'],16384)
  self.assertTrue(all(r['reset']['bit_exact'] and r['rewind']['bit_exact'] for rows in x['cache'].values() for r in rows))
  self.assertFalse(x['trained_candidate']);self.assertEqual(x['evaluation_rows'],0);self.assertEqual(x['new_free_generation_requests'],0)
if __name__=='__main__':unittest.main()
