import hashlib,json,pathlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r1/l01'
def read(n):return json.loads((D/n).read_text())
class Bridge(unittest.TestCase):
 def test_actual_bridge(self):
  x=read('trained-bridge-bridge-evaluation.json')
  self.assertTrue(x['local_bridge_pass'] and x['observer_parity_all'])
  for a,v in x['arms'].items():
   self.assertEqual(v['count'],206);self.assertEqual(v['failed'],0)
   self.assertTrue(all(t['transition_rel_l2']<=.005 for t in v['rows']))
   if a=='zero':self.assertTrue(all(t['zero_exact'] for t in v['rows']))
  self.assertTrue(x['arms']['trained']['active_both_directions'])
 def test_integrity_and_hold(self):
  s=read('trained-bridge-summary.json')
  for n,h in s['evidence_sha256'].items():self.assertEqual(hashlib.sha256((D/n).read_bytes()).hexdigest(),h)
  self.assertFalse(read('prospective-native-result.json')['gates']['zero_bounded'])
  self.assertEqual(s['qualification'],'HOLD_UNCHANGED_GLOBAL_NATIVE_ZERO_GATE_FAIL')
