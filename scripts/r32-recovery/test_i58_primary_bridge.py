import unittest
from i58_primary_bridge import expert_keys
class Test(unittest.TestCase):
 def mask(self):return {str(l):list(range(64)) for l in range(1,48)}
 def test_count(self):
  a=list(expert_keys(self.mask()));self.assertEqual(len(a),9024);self.assertEqual(len({x[0] for x in a}),9024)
 def test_original_ids(self):
  m=self.mask();m['1']=list(range(64,128));a=list(expert_keys(m));self.assertTrue(a[0][0].endswith('experts.64.gate_proj.weight'))
 def test_duplicate(self):
  m=self.mask();m['47'][-1]=m['47'][-2]
  with self.assertRaises(AssertionError):list(expert_keys(m))
 def test_shape(self):
  a=list(expert_keys(self.mask()));self.assertEqual(a[0][1],(768,2048));self.assertEqual(a[2][1],(2048,768))
if __name__=='__main__':unittest.main()
