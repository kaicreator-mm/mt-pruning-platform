import importlib.util
import pathlib
import unittest
import numpy as np
spec=importlib.util.spec_from_file_location("accounting",pathlib.Path(__file__).with_name("i46-directional-accounting-v1.py"))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
accounting=m.accounting
class TestAccounting(unittest.TestCase):
 def setUp(self):
  rng=np.random.default_rng(47)
  self.x=rng.normal(size=(48,2048));self.y=self.x.copy();self.mx=rng.normal(size=(47,2048));self.my=self.mx.copy();self.g=rng.normal(size=2048);self.n=rng.uniform(.5,1.5,2048);self.eps=1e-5
 def call(self):return accounting(self.x,self.y,self.mx,self.my,self.g,self.n,self.eps)
 def test_identical(self):
  r=self.call();self.assertEqual(r['interaction'],0);self.assertEqual(r['normalization_term'],0);self.assertTrue(all(z['residual']==0 for z in r['layers']))
 def test_local_moe(self):
  d=.1*self.g;self.y[42:]+=d;self.my[41]+=d;r=self.call();self.assertAlmostEqual(r['layers'][42]['residual'],r['layers'][42]['moe']);self.assertAlmostEqual(r['layers'][42]['other'],0)
 def test_cancel(self):
  d=.1*self.g;self.y[12:20]+=d;r=self.call();self.assertAlmostEqual(r['interaction'],0);self.assertAlmostEqual(r['layers'][12]['residual'],-r['layers'][20]['residual'])
 def test_final_normalization(self):
  self.y*=2;r=self.call();self.assertGreater(abs(r['normalization_term']),1e-4);self.assertAlmostEqual(r['residual_total']+r['normalization_term'],r['interaction'])
 def test_random_reference(self):
  self.y+=np.random.default_rng(11).normal(size=self.y.shape);self.my*=.5;r=self.call();g=self.g*self.n
  ref=g@self.y[-1]/np.sqrt(np.mean(self.y[-1]**2)+self.eps)-g@self.x[-1]/np.sqrt(np.mean(self.x[-1]**2)+self.eps);self.assertAlmostEqual(ref,r['interaction'])
if __name__=='__main__':unittest.main()
