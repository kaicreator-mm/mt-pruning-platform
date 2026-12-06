import unittest
from i50_literal_protection import protect,restore
class Test(unittest.TestCase):
 def test_id_date(self):
  s,v=protect('批号LT-20260815，2026年7月1日，14.1条。');self.assertEqual(v,['LT-20260815','2026','7','1','14.1']);self.assertEqual(restore(s,v,'zh-my'),'批号LT-20260815，2026年7月1日，14.1条。')
 def test_my(self):
  s,v=protect('မနက် ၆ နာရီ ၃၀ မိနစ်');self.assertEqual(v,['၆','၃၀']);self.assertEqual(restore(s,v,'my-zh'),'မနက် 6 နာရီ 30 မိနစ်')
 def test_missing_duplicate_reorder_unknown(self):
  for s in ['[[N1]]','[[N1]][[N1]][[N2]]','[[N2]][[N1]]','[[N1]][[N2]][[N3]]','[[N1]][[N2]][[Nbad]]','[N1][[N2]]']:self.assertIsNone(restore(s,['1','2'],'zh-my'),s)
 def test_no_number(self):self.assertEqual(protect('奶奶去公园'),('奶奶去公园',[]));self.assertEqual(restore('祖母',[],'my-zh'),'祖母')
 def test_collision(self):
  with self.assertRaises(ValueError):protect('[[N1]]')
 def test_partial_identifier(self):self.assertEqual(protect('AB123 和 3.25%'),('AB123 和 [[N1]]%',['3.25']))
if __name__=='__main__':unittest.main()
