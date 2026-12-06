import unittest
from r33_d03_prepare import span_indices
class T(unittest.TestCase):
 def test_multiple(self):
  x,r=span_indices('a b a',[(0,1),(1,2),(2,3),(3,4),(4,5)],['a'])
  self.assertEqual(x,[0,4]);self.assertEqual(len(r),2)
 def test_partial_token_and_missing(self):
  self.assertEqual(span_indices('abc',[(0,2),(2,3)],['b'])[0],[0])
  with self.assertRaises(AssertionError):span_indices('abc',[(0,1)],['bc'])
if __name__=='__main__':unittest.main()
