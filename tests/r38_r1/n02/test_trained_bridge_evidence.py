import hashlib,json,pathlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r1/n02'
def read(n):return json.loads((D/n).read_text())
class Bridge(unittest.TestCase):
 def test_actual_bridge(self):
  x=read('trained-bridge-bridge-evaluation.json')
  self.assertTrue(x['local_bridge_pass'])
  self.assertTrue(x['observer_parity_all'])
  self.assertEqual(sum(v['index_count'] for v in x['arms'].values()),9899)
  for a,v in x['arms'].items():
   self.assertEqual(v['count'],206);self.assertEqual(v['failed'],0)
   self.assertTrue(v['actual_access_indices_and_mask_exact'] and v['gather_exact'])
   if a!='trained':self.assertTrue(all(t['zero_exact'] for t in v['rows']))
  self.assertTrue(x['arms']['trained']['active_both_directions'])
 def test_integrity_and_hold(self):
  s=read('trained-bridge-summary.json')
  for n,h in s['evidence_sha256'].items():self.assertEqual(hashlib.sha256((D/n).read_bytes()).hexdigest(),h)
  self.assertFalse(read('prospective-native-result.json')['gates']['zero_bounded'])
  self.assertFalse(read('prospective-native-result.json')['gates']['reject_bounded'])
  self.assertEqual(s['qualification'],'HOLD_UNCHANGED_GLOBAL_NATIVE_ZERO_REJECT_GATE_FAIL')
