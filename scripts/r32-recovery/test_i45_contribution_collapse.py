import importlib.util
import pathlib
import unittest
spec=importlib.util.spec_from_file_location("prepare",pathlib.Path(__file__).with_name("i45-semantic-propagation-prepare-v1.py"))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
collapse=m.collapse

def e(label,offset,token,value):return dict(label=label,offset=offset,token=token,signed_interaction=value)
class Tests(unittest.TestCase):
 def test_cancel_shared(self):
  r=collapse([e('correct',0,7,100),e('contrast',0,7,-100),e('correct',1,8,3),e('contrast',1,9,2)],1)
  self.assertEqual((r['cancelled_shared_positions'],r['absolute_mass'],r['net']),(1,5,5))
 def test_distinct_pair_cancel(self):
  r=collapse([e('correct',0,8,3),e('contrast',0,9,-2)],0)
  self.assertEqual((r['absolute_mass'],r['net']),(1,1))
 def test_post_divergence_not_aligned(self):
  r=collapse([e('correct',0,8,1),e('contrast',0,9,2),e('correct',1,7,6),e('contrast',1,7,-4)],0)
  self.assertEqual((r['absolute_mass'],r['net']),(13,5))
 def test_shared_mismatch(self):
  with self.assertRaises(AssertionError):collapse([e('correct',0,7,1),e('contrast',0,7,-2),e('correct',1,8,3),e('contrast',1,9,2)],1)
 def test_duplicate(self):
  with self.assertRaises(AssertionError):collapse([e('correct',0,8,1),e('correct',0,8,1),e('contrast',0,9,2)],0)
if __name__=='__main__':unittest.main()
