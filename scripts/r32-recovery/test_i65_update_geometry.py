import unittest,torch
from i65_update_geometry import geom,inner
class Test(unittest.TestCase):
 def test_dense_parity(self):
  g=torch.Generator().manual_seed(11)
  a,b,c,d=[torch.randn(s,generator=g,dtype=torch.float64) for s in ((8,13),(17,8),(8,13),(17,8))]
  self.assertAlmostEqual(inner(a,b,c,d),float(((2*b@a)*(2*d@c)).sum()),places=10)
  x,y=2*b@a,2*d@c;r=geom(a,b,c,d)
  self.assertAlmostEqual(r['relative_difference'],float((y-x).norm()/x.norm()),places=12)
  self.assertAlmostEqual(r['cosine'],float((x*y).sum()/x.norm()/y.norm()),places=12)
 def test_identical(self):
  a=torch.ones(8,3,dtype=torch.float64);b=torch.ones(5,8,dtype=torch.float64);r=geom(a,b,a,b)
  self.assertEqual(r['cosine'],1);self.assertEqual(r['relative_difference'],0);self.assertEqual(r['norm_ratio'],1)
 def test_opposite(self):
  a=torch.ones(8,3,dtype=torch.float64);b=torch.ones(5,8,dtype=torch.float64);r=geom(a,b,a,-b)
  self.assertEqual(r['cosine'],-1);self.assertEqual(r['relative_difference'],2)
if __name__=='__main__':unittest.main()
