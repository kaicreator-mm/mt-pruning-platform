import copy,unittest
import decide as d
class A01Tests(unittest.TestCase):
 def setUp(self):
  self.a=d.pin(d.PREFIX/'d04/evidence/d04-execution-result.json',d.EXEC)
  self.b=d.pin(d.PREFIX/'d04/evidence/score-result.json',d.SCORE)
  self.c=d.pin(d.PREFIX/'d02/common-research-contract.json',d.CONTRACT)
 def go(self):return d.evaluate(self.a,self.b,self.c)
 def test_actual(self):
  x=self.go();self.assertEqual(x['status'],'NO_GO');self.assertEqual(x['qualified_candidates'],[]);self.assertFalse(x['anchor']['selected_for_product'])
  self.assertEqual(x['branch_admission'],{'L02':False,'N02':False})
 def test_wrong_contract(self):
  self.a['contract_sha256']='0'*64
  with self.assertRaises(ValueError):self.go()
 def test_wrong_anchor(self):
  self.c['models']['student']['sha256']='0'*64
  with self.assertRaises(ValueError):self.go()
 def test_gate_mutation(self):
  self.a['comparisons']['donor_vs_fusion']['gates']['gain_fresh']=True
  with self.assertRaises(ValueError):self.go()
 def test_wrong_semantic_count(self):
  self.a['comparisons']['direct_vs_fusion']['semantic_detail']['counts']['new_serious_error_rows']=0
  with self.assertRaises(ValueError):self.go()
 def test_wrong_delta(self):
  self.a['comparisons']['donor_vs_direct']['by_role']['fresh_zh-my']['delta']=0
  with self.assertRaises(ValueError):self.go()
 def test_false_promotion(self):
  self.a['donor_mechanism_proven']=True
  with self.assertRaises(ValueError):self.go()
 def test_flag_mismatch(self):
  self.b['arms']['donor']['flag_ids']['degenerate_repetition'].pop()
  with self.assertRaises(ValueError):self.go()
if __name__=='__main__':unittest.main()
