import unittest
from i58_training_plan import make_schedule,DIRS,KINDS
class Test(unittest.TestCase):
 def rows(self):
  return [dict(id=f'{d}-{k}-{i}',source_sha256=f'{d}-{k}-{i}',direction=d,stratum=k,role='replay' if k=='ordinary' else 'fit') for d in DIRS for k in KINDS for i in range(12)]
 def test_all(self):
  r=self.rows();v={x['id']:'P' for x in r};a,b=make_schedule(r,v);self.assertEqual(len(a),72);self.assertEqual(len(b),18)
 def test_exclude(self):
  r=self.rows();v={x['id']:'P' for x in r};v[r[0]['id']]='H';a,b=make_schedule(r,v);self.assertNotIn(r[0]['id'],{x['id'] for x in a})
 def test_insufficient(self):
  r=self.rows();v={x['id']:'P' for x in r}
  for x in r[:4]:v[x['id']]='F'
  with self.assertRaises(AssertionError):make_schedule(r,v)
if __name__=='__main__':unittest.main()
