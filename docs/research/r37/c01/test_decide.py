import unittest, decide as d
class Tests(unittest.TestCase):
 def setUp(self):self.a,self.c,self.t=d.load()
 def go(self):return d.evaluate(self.a,self.c,self.t)
 def test_actual(self):
  r=self.go();self.assertEqual(r['status'],'NO_GO_ZERO_CANDIDATES');self.assertIsNone(r['selected_candidate']);self.assertEqual(r['new_generation_requests'],0)
 def test_no_fake_composition(self):
  self.a['branch_admission']['L02']=True
  with self.assertRaises(ValueError):self.go()
 def test_no_candidate_promotion(self):
  self.a['qualified_candidates']=['unexpected']
  with self.assertRaises(ValueError):self.go()
 def test_missing_predecessor(self):
  self.t['predecessors'].pop()
  with self.assertRaises(ValueError):self.go()
 def test_resumable_not_terminal(self):
  self.t['predecessors'][1]['state']='open'
  with self.assertRaises(ValueError):self.go()
 def test_skip_not_pass(self):
  self.t['predecessors'][1]['execution']='PASS'
  with self.assertRaises(ValueError):self.go()
 def test_wrong_native_edge(self):
  self.t['native_blocked_by']=[51,52]
  with self.assertRaises(ValueError):self.go()
 def test_wrong_contract(self):
  self.a['common_contract_sha256']='0'*64
  with self.assertRaises(ValueError):self.go()
if __name__=='__main__':unittest.main()
