import unittest
import numpy as np
from i59_export_v2 import preserve_zero_delta
class Test(unittest.TestCase):
 def test_signed_zero(self):
  w=np.array([-0.,1.,2.],dtype=np.float16);z=np.array([0.,1.,3.],dtype=np.float16);zero=np.array([0.,1.,2.],dtype=np.float16)
  out,n,k=preserve_zero_delta(w,zero,z,np.array([0.,0.,1.],dtype=np.float32))
  self.assertEqual((n,k),(1,2));self.assertEqual(out.view(np.uint16)[0],0x8000);self.assertEqual(out[2],3)
 def test_nonzero_discrepancy(self):
  w=np.array([1.],dtype=np.float16)
  with self.assertRaises(AssertionError):preserve_zero_delta(w,np.array([2.],dtype=np.float16),w,np.array([0.],dtype=np.float32))
 def test_all_zero(self):
  w=np.array([-0.,0.,-1.,1.],dtype=np.float16);zero=w+np.zeros_like(w)
  z,n,k=preserve_zero_delta(w,zero,zero,np.zeros(4,dtype=np.float32));self.assertEqual(z.tobytes(),w.tobytes());self.assertEqual(k,4)
if __name__=='__main__':unittest.main()
