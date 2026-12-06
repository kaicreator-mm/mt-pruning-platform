import unittest
from i55_capacity_evidence import paired,verify_request
class Test(unittest.TestCase):
 def test_identity(self):
  x=paired([1,2,3],[1,2,3],n=100);self.assertEqual(x['ci95'],[0,0]);self.assertEqual(x['ties'],3)
 def test_constant(self):
  x=paired([3,4],[1,2],n=100);self.assertEqual(x['ci95'],[2,2]);self.assertEqual(x['wins'],2)
 def test_request_mismatch(self):
  with self.assertRaises(AssertionError):verify_request({'prompt':[1],'top_k':1},{'prompt':[1],'top_k':2})
 def test_size(self):
  with self.assertRaises(AssertionError):paired([1],[])
if __name__=='__main__':unittest.main()
