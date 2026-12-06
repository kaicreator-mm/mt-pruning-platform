import unittest
import importlib.util
import pathlib
import numpy as np
spec=importlib.util.spec_from_file_location("i48",pathlib.Path(__file__).with_name("i48-selective-direction-v1.py"))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
split=m.split
class Tests(unittest.TestCase):
 def test_known(self):
  p,c=split([3,4],[1,0]);np.testing.assert_allclose(p,[3,0]);np.testing.assert_allclose(c,[0,3])
 def test_direction_scaling(self):
  a,b=split([1,2,3],[1,2,0]);p,c=split([1,2,3],[-4,-8,0]);np.testing.assert_allclose(a,p);np.testing.assert_allclose(b,c)
 def test_zero_projection(self):
  p,c=split([0,3],[1,0]);np.testing.assert_equal(p,[0,0]);np.testing.assert_equal(c,[0,0])
 def test_parallel_fails(self):
  with self.assertRaises(AssertionError):split([2,0],[1,0])
 def test_nonfinite_fails(self):
  with self.assertRaises(AssertionError):split([1,float('nan')],[1,0])
 def test_realistic_dimensions(self):
  r=np.random.default_rng(48);x=r.normal(size=2048);u=r.normal(size=2048);p,c=split(x,u);self.assertAlmostEqual(np.linalg.norm(p),np.linalg.norm(c));self.assertAlmostEqual(float(p@c),0);self.assertAlmostEqual(float((x-p)@u),0,places=9)
if __name__=='__main__':unittest.main()
