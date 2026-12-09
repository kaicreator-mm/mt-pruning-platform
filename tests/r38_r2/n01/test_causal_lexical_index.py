import sys,unittest
from pathlib import Path
root=Path.cwd()
sys.path[:0]=[str(root/'scripts/r38_r2/n01'),str(root/'scripts/r38_r1/n01')]
from causal_lexical_index import *
class TestIndex(unittest.TestCase):
 def test_future(self):
  a=[1,2,3,4,5];b=[1,2,3,9,10]
  decode=lambda x:' '.join(map(str,x))
  self.assertEqual(feature_keys(a,3,decode,{}),feature_keys(b,3,decode,{}))
 def test_last_unit(self):
  self.assertEqual(completed_units('abc def'),['L:lex:abc'])
  self.assertEqual(completed_units('ＡＢＣ '),['L:lex:abc'])
 def test_myanmar_pending(self):
  self.assertEqual(completed_units('ကခ'),[])
  self.assertTrue(completed_units('ကခဂ '))
 def test_disjoint(self):
  s2=signature(('x','y'),2);s3=signature(('x','y','z'),3)
  self.assertTrue(all(i<16384 for i in s2));self.assertTrue(all(i>=16384 for i in s3))
 def test_reject(self):
  self.assertEqual(verdict({'a':{1}},None),'unsupported')
  self.assertEqual(verdict({'a':{1},'b':{2}},None),'continuation_ambiguous')
  self.assertEqual(verdict({'a':{1},'b':{1}},None,True),'hash_ambiguous')
  self.assertEqual(verdict({'a':{1},'b':{1}},None),'supported_unambiguous_proxy')
  self.assertEqual(verdict({'a':{1},'b':{1}},'a'),'unsupported')
if __name__=='__main__':unittest.main()
