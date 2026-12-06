import unittest
from random import Random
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
 def test_malformed_residue(self):
  for s in ['[[N1]] [[n2]]','[[N1]] [N2]','[[N1]] [[X2]]','[[N1]] [[','[[N1]] ]]']:
   self.assertIsNone(restore(s,['1'],'zh-my'),s)
  for s in ['[[n2]]','[N2]','[[X2]]']:
   with self.assertRaises(ValueError):protect(s)
 def test_seeded_roundtrip_and_mutations(self):
  rng=Random(30)
  spans=['2026','၂၀၂၆','LT-20260815','14.1','07:15','1,480','၃.၂','12/06','3-5','0']
  contexts=['第{a}条，编号{b}。','မနက် {a} နာရီ၊ အမှတ် {b}။','amount {a}; id {b}','{a} 与 {b} 不同']
  for _ in range(1000):
   src=rng.choice(contexts).format(a=rng.choice(spans),b=rng.choice(spans));marked,vals=protect(src)
   self.assertEqual(len(vals),2)
   self.assertEqual(restore(marked,vals,'zh-my'),src)
   for mutated in [marked.replace('[[N1]]','',1),marked.replace('[[N1]]','[[N99]]',1),marked+'[[N1]]',marked.replace('[[N1]]','[[N2]]',1)]:
    self.assertIsNone(restore(mutated,vals,'zh-my'))
if __name__=='__main__':unittest.main()
