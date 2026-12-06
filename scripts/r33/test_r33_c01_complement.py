import unittest,numpy as np
from r33_c01_complement import route,combine,errors,summary
class T(unittest.TestCase):
 def test_route(self):
  p=np.arange(1,129,dtype=np.float32)[None,:]
  ids,w=route(p,p,range(64))
  self.assertEqual(ids.tolist(),[[63,62,61,60,59,58,57,56]])
  self.assertAlmostEqual(float(w.sum()),2.826,places=5)
 def test_combine(self):
  p=np.ones((2,128),np.float32);ids,w=route(p,p,range(64))
  y=np.ones((2,64,3),np.float32)
  z=combine(ids,w,y,{i:i for i in range(64)})
  np.testing.assert_allclose(z,2.826,rtol=1e-6)
  np.testing.assert_allclose(errors(z,z),0)
 def test_source_balance(self):
  a=np.array([2,2,4,2]);b=np.array([1,1,2,2])
  m=[dict(id=x,direction='my-zh',split='fit') for x in ('a','a','b','c')]
  s=summary(a,b,m,'fit')['my-zh'];self.assertEqual(s['n'],3);self.assertAlmostEqual(s['base'],8/3);self.assertEqual(s['improved'],2)
if __name__=='__main__':unittest.main()
