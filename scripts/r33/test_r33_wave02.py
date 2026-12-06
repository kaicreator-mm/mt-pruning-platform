import unittest
from r33_wave02 import choose,contiguous
class T(unittest.TestCase):
 def e(self,s,t,n=5):return dict(source=list(s),target=list(t),support=n,dominance=.95)
 def test_match_and_refuse(self):
  e=self.e('ab','xy')
  self.assertIs(choose([e],tuple('zabz'))[0],e)
  self.assertIsNone(choose([e],tuple('abab'))[0])
  self.assertIsNone(choose([e,self.e('bc','zz')],tuple('abc'))[0])
 def test_source_only_rank(self):
  e=self.e('ab','xy');f=self.e('cd','zz',9)
  self.assertIs(choose([e,f],tuple('abcd'))[0],f)
  self.assertTrue(contiguous(tuple('axyb'),tuple('xy')))
  self.assertFalse(contiguous(tuple('xay'),tuple('xy')))
if __name__=='__main__':unittest.main()
