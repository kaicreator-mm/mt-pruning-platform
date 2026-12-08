import hashlib,json,pathlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r1/l01'
class Pair(unittest.TestCase):
 def test_prior_hash_bound(self):
  p=json.loads((D/'paired-zero-hash-diagnostic.json').read_text())
  self.assertEqual(hashlib.sha256((D/'prospective-native-result.json').read_bytes()).hexdigest(),p['source_loop_sha256'])
  for k in ('original','off','zero','engram_zero_reject'):
   self.assertEqual(p['pairs'][k]['exact'],325)
   self.assertEqual(p['pairs'][k]['different'],[])
  self.assertEqual(p['pairs']['loop_original_zero']['different_by_schedule'],{'token':103,'rewind':16})
 def test_original_gate_preserved(self):
  r=json.loads((D/'prospective-native-result.json').read_text())
  self.assertFalse(r['gates']['zero_bounded'])
  self.assertEqual(sum(not x['zero']['pass'] for x in r['rows']),3)
if __name__=='__main__':unittest.main()

class Observers(unittest.TestCase):
 def test_exact_observers_and_localization(self):
  for n in ('observer','boundary','tail'):
   r=json.loads((D/f'paired-zero-{n}-result.json').read_text())
   p=D/f'paired-zero-{n}-plan.json'
   self.assertEqual(r['plan_sha256'],hashlib.sha256(p.read_bytes()).hexdigest())
   self.assertTrue(r['observer_parity_all'])
   self.assertEqual(len(r['positions']),6)
   self.assertTrue(all(x['observer_exact'] and x['output_count']==325 for x in r['arms'].values()))
  for v in r['positions']:
   self.assertEqual({k for k,t in v['tensors'].items() if not all(x['exact'] for x in t.values())},{'ffn_shared_out-47','ffn_out-47','l_out-47'})
 def test_summary_integrity(self):
  s=json.loads((D/'paired-zero-localization-summary.json').read_text())
  for n,h in s['evidence_sha256'].items():
   self.assertEqual(hashlib.sha256((D/n).read_bytes()).hexdigest(),h)
  self.assertEqual(s['technical_qualification'],'HOLD_UNCHANGED')
