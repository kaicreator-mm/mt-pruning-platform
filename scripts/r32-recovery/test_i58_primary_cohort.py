import unittest
from i58_primary_cohort import eligible_target,stratum,validate,DIRS,STRATA
class Test(unittest.TestCase):
 def test_strict(self):
  r={'review_evidence':{'kind':'PRIOR_STRICT_SEMANTIC_SCREEN_CORROBORATED','prior':{'assessment':{'a':4,'f':2,'uncertain':False,'e':[],'evidence_status':'not_required'}}}}
  self.assertTrue(eligible_target(r));r['review_evidence']['prior']['assessment']['uncertain']=True;self.assertFalse(eligible_target(r))
 def test_strata(self):
  self.assertEqual(stratum({'review_evidence':{'risk':['logic','quantity_identifier']}}),'quantity_identifier')
  self.assertEqual(stratum({'review_evidence':{'risk':['long']}}),'other')
 def rows(self):
  rows=[]
  for d in DIRS:
   for k in STRATA:
    for role,n in ([('fit',12),('held',4)] if k!='ordinary' else [('replay',12),('retention',8)]):
     for i in range(n):
      id=str(len(rows));rows.append(dict(id=id,article=id,direction=d,stratum=k,role=role))
  return rows
 def test_roles(self):validate(self.rows())
 def test_duplicate(self):
  r=self.rows();r[0]['article']=r[1]['article']
  with self.assertRaises(AssertionError):validate(r)
 def test_direction(self):
  r=self.rows();r[0]['direction']='my-zh'
  with self.assertRaises(AssertionError):validate(r)
if __name__=='__main__':unittest.main()
