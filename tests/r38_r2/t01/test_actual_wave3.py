import hashlib,json,pathlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r2/t01/actual-wave3'
def read(n):return json.loads((D/n).read_text())
class ActualWave(unittest.TestCase):
 def test_receipts(self):
  x=read('summary.json')
  for n,h in x['receipt_hashes'].items():self.assertEqual(hashlib.sha256((D/n).read_bytes()).hexdigest(),h)
  self.assertEqual(x['six_configuration_cap_consumed'],6);self.assertEqual(x['new_free_generation_requests'],0);self.assertEqual(x['new_optimizer_updates'],0)
  self.assertEqual(read('build-result.json')['original_objects_unchanged'],150)
  self.assertEqual(x['gpu_rc'],0);self.assertTrue(x['gpu_tree_terminated'])
 def test_actual_pairs(self):
  w=read('witness-result.json');self.assertEqual(len(w['arms']),6)
  for k in ('original','loop_zero','engram_zero'):
   a=w['arms'][k];o=w['arms'][k+'_observer']
   self.assertEqual(a['exit'],0);self.assertEqual(o['exit'],0)
   self.assertEqual(len(a['hashes']),325);self.assertEqual(a['hashes'],o['hashes'])
   self.assertTrue(a['historical_exact'] and o['historical_exact'])
   self.assertEqual(o['route_status'],'ACTUAL_HOST_DISPATCH_ROUTE_OBSERVED')
   self.assertEqual({(r['row'],r['position']) for r in o['routes']},{(0,227),(0,228),(1,184),(1,185),(2,243),(2,244)})
   self.assertEqual({r['route'] for r in o['routes']},{'FUSED_MMVF3' if k=='original' else 'ORDINARY'})
   self.assertLessEqual(max(a['peak_mib'],o['peak_mib']),16384)
if __name__=='__main__':unittest.main()
