import unittest,numpy as np
from r33_d03_fact_export import preserve,validate_steps
class T(unittest.TestCase):
 def test_zero(self):
  w=np.array([-0.,1.,2.],np.float16);z=np.array([0.,1.,3.],np.float16);a=preserve(w,z,np.array([0.,0.,1.],np.float32))
  self.assertTrue(np.signbit(a[0]));self.assertEqual(a.tolist(),[0.,1.,3.])
 def test_finite(self):
  with self.assertRaises(AssertionError):preserve(np.array([0.],np.float16),np.array([np.inf],np.float16),np.array([1.],np.float32))
if __name__=='__main__':unittest.main()
