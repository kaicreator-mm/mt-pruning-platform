import unittest,numpy as np
from r33_f01_complement_export import splice
class T(unittest.TestCase):
 def test_original_id_splice(self):
  p=np.array([[11,12],[21,22],[31,32]])
  f=np.array([[41,42],[31,32],[11,12]])
  np.testing.assert_array_equal(splice([1,4,3],[1,2,3],[4,3,1],p,f),[[11,12],[41,42],[31,32]])
 def test_common_mismatch_reject(self):
  p=np.array([[1],[2]]);f=np.array([[4],[9]])
  with self.assertRaises(AssertionError):splice([1,4],[1,2],[4,1],p,f)
if __name__=='__main__':unittest.main()
