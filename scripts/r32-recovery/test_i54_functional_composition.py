import unittest
from i54_functional_composition import validate_roles,validate_pairs,PAIRS,REPLAY,HELD,RETENTION,full
class Test(unittest.TestCase):
 def roles(self):return {'precision_fit':[r[0] for r in PAIRS],'ordinary_fit':[r[1] for r in PAIRS],'replay':list(REPLAY),'held':list(HELD),'retention':list(RETENTION)}
 def test_roles(self):validate_roles(self.roles())
 def test_duplicate(self):
  d=self.roles();d['retention'][0]=d['precision_fit'][0]
  with self.assertRaises(AssertionError):validate_roles(d)
 def test_direction(self):
  d=self.roles();d['retention'][0]='my-zh-fake'
  with self.assertRaises(AssertionError):validate_roles(d)
 def test_pair(self):
  b={full(i):dict(direction=i[:5],domain='x') for row in PAIRS for i in row[:2]};validate_pairs(b)
  b[full(PAIRS[0][1])]['domain']='y'
  with self.assertRaises(AssertionError):validate_pairs(b)
if __name__=='__main__':unittest.main()
