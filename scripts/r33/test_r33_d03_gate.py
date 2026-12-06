import unittest,copy
from r33_d03_gate import gate
class T(unittest.TestCase):
 def fixture(self):
  p={};v={}
  for panel,n in [('fixed',40),('dev',32),('gap',10)]:
   p[panel]=[];v[panel]=[]
   for j in range(n):
    d='zh-my' if j<n//2 else 'my-zh';k=j%(n//2)
    fail=(panel=='fixed' and k<(4 if d=='zh-my' else 6)) or (panel=='gap' and k==0)
    i=panel+str(j);a=dict(id=i,direction=d,role='held',baseline_verdict=dict(target='P',fusion='F' if fail else 'P',primary_fusion='F' if fail else 'P'),fusion='bad' if fail else 'good',primary_fusion='bad' if fail else 'good',ce='bad' if fail else 'good',fact='good',finishes=dict(ce='eos',fact='eos'))
    b=dict(id=i,direction=d,fact=dict(fusion='F' if fail else 'P',primary_fusion='F' if fail else 'P',ce='F' if fail else 'P',fact='P'),collateral={a:{b:'P' for b in ('fusion','primary_fusion')} for a in ('ce','fact')},note='fixture')
    p[panel].append(a);v[panel].append(b)
  return p,v
 def test_transfer_and_protection(self):
  p,v=self.fixture();r=gate(p,v);self.assertEqual(r['admitted'],dict(ce=False,fact=True));self.assertTrue(r['fact_objective_superiority_scoped'])
  v['dev'][0]['collateral']['fact']['fusion']='H';self.assertFalse(gate(p,v)['admitted']['fact'])
 def test_identical_conflicting_review_rejects(self):
  p,v=self.fixture();v['dev'][0]['fact']['fact']='F'
  with self.assertRaises(AssertionError):gate(p,v)
if __name__=='__main__':unittest.main()
