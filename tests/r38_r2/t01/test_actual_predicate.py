import hashlib,json,pathlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r2/t01/predicate-wave4'
class ActualPredicate(unittest.TestCase):
 def test_actual_receipts(self):
  s=json.loads((D/'summary.json').read_text());w=json.loads((D/'witness-v1/result.json').read_text())
  for p,h in s['receipt_hashes'].items():self.assertEqual(hashlib.sha256((D/p).read_bytes()).hexdigest(),h)
  self.assertEqual((s['consumed'],s['cap'],s['repair_reserved_not_authorized']),(9,17,8))
  self.assertFalse(s['repair_executed']);self.assertEqual(s['actual_exact_output_hashes'],975)
  for k in ('original','loop_zero','engram_zero'):
   a=w['arms'][k+'_predicate_observer'];self.assertEqual(a['exit'],0);self.assertEqual(a['same_arm_matches'],325)
   self.assertTrue(a['same_arm_exact']);self.assertEqual(len(a['routes']),6)
   self.assertEqual(a['reject_stage'],'ELIGIBLE' if k=='original' else 'MEMORY_RANGE')
   for r in a['routes']:
    self.assertIn('PRED shape=1',r['events'])
    if k!='original':
     self.assertIn('PRED range=0',r['events'])
     for c in ('ffn_gate-47','ffn_up-47'):
      self.assertIn(f'PRED overlap dst=ffn_swiglu-47 src=ffn_norm-47 consumer={c} src_slot=1',r['events'])
if __name__=='__main__':unittest.main()
