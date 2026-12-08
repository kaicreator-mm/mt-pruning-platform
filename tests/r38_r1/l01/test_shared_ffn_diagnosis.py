import hashlib,json,pathlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r1/l01'
def read(n):return json.loads((D/n).read_text())
class SharedFFN(unittest.TestCase):
 def test_observer_is_negative(self):
  r=read('shared-ffn-observer-result.json')
  self.assertFalse(r['observer_parity_all'])
  self.assertEqual(len(r['arms']['original']['different_outputs']),6)
  self.assertTrue(all(r['arms'][k]['observer_exact'] for k in ('loop_zero','engram_zero')))
  self.assertEqual(len(r['positions']),6)
  self.assertTrue(all(t['exact'] for v in r['positions'] for a in v['tensors'].values() for t in a.values()))
 def test_reference_and_hold(self):
  x=read('shared-ffn-reference.json');s=read('shared-ffn-diagnosis-summary.json')
  self.assertEqual(len(x['rows']),6)
  self.assertTrue(all(v['same_input_exact'] and v['loop_engram_output_exact'] for v in x['rows']))
  for n,h in s['evidence_sha256'].items():self.assertEqual(hashlib.sha256((D/n).read_bytes()).hexdigest(),h)
  self.assertEqual(s['technical_qualification'],'HOLD_UNCHANGED')
  self.assertFalse(read('prospective-native-result.json')['gates']['zero_bounded'])
