import unittest
from i59_semantic_gate import gate
class Test(unittest.TestCase):
 def fixture(self):
  b=[];p=[];v=[]
  for d,n in [('zh-my',4),('my-zh',6)]:
   for i in range(20):
    id=f'{d}-{i}';role='held' if i<12 else 'retention';old='F' if i<n else 'P' if i<n+(9 if d=='zh-my' else 10) else 'H'
    b.append(dict(id=id,role=role,target='P',primary_fusion=old,fusion=old));p.append(dict(id=id,role=role,direction=d,primary_direct_finish='eos'));v.append(dict(id=id,role=role,fact='P' if old=='P' or i==0 else old,collateral_primary='P',collateral_fusion='P',note='test'))
  return b,p,v
 def test_pass(self):self.assertTrue(gate(*self.fixture())['admitted'])
 def test_collateral(self):
  b,p,v=self.fixture();v[0]['collateral_fusion']='H';self.assertFalse(gate(b,p,v)['admitted'])
 def test_no_recovery(self):
  b,p,v=self.fixture();v[0]['fact']='F';self.assertFalse(gate(b,p,v)['admitted'])
 def test_loss(self):
  b,p,v=self.fixture();v[4]['fact']='F';self.assertFalse(gate(b,p,v)['admitted'])
 def test_length(self):
  b,p,v=self.fixture();p[1]['primary_direct_finish']='length';self.assertFalse(gate(b,p,v)['admitted'])
 def test_missing(self):
  b,p,v=self.fixture()
  with self.assertRaises(AssertionError):gate(b,p,v[:-1])
if __name__=='__main__':unittest.main()
