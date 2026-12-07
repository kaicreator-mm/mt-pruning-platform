import importlib.util,pathlib,unittest
p=pathlib.Path(__file__).resolve().parents[2]/'scripts/r37/memory_coverage.py'
s=importlib.util.spec_from_file_location('memory_coverage',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class TestMemoryCoverage(unittest.TestCase):
 def test_source_only(self):
  a=[dict(direction='zh-my',article='a',original_id='x',source='联合国与政府',target='ignored'),dict(direction='my-zh',article='a',original_id='x',source='ကုလသမဂ္ဂ',target='ignored')]
  r=m.summarize(a);a[0]['target']='医院';self.assertEqual(r,m.summarize(a))
  self.assertEqual(r['linked_source_surface_same_seed'],{'united_nations':1})
  self.assertEqual(r['directions']['zh-my']['multi_candidate_hit'],1)
 def test_no_match(self):self.assertEqual(m.hits('abc','zh-my'),[])
 def test_duplicate_group(self):
  a=dict(direction='zh-my',article='a',original_id='x',source='政府')
  with self.assertRaises(AssertionError):m.summarize([a,a])
if __name__=='__main__':unittest.main()
