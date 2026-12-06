import unittest
from r33_d03_eval import source_isolation
class T(unittest.TestCase):
 def test_disjoint(self):
  source_isolation([dict(id='a',source='abc',article='g1')],[[dict(id='b',source='def',group='g2')]])
 def test_collision(self):
  a=[dict(id='a',source='abc',article='g1')]
  for b in [dict(id='a',source='def',group='g2'),dict(id='b',source='abc',group='g2'),dict(id='b',source='def',group='g1')]:
   with self.assertRaises(AssertionError):source_isolation(a,[[b]])
if __name__=='__main__':unittest.main()
