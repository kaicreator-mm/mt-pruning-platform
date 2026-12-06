import unittest
from i51_temporal_protection import protect,number
from i50_literal_protection import restore
class Test(unittest.TestCase):
 def test_clock(self):
  a,v,n=protect('MU2031航班9月6日下午一点四十分起飞。','zh-my')
  self.assertEqual(v,['MU2031','9','6','1','40']);self.assertEqual(restore(a,v,'zh-my'),n)
  self.assertEqual(n,'MU2031航班9月6日下午1点40分起飞。')
 def test_half(self):
  a,v,n=protect('上午八点半到下午五点半。','zh-my');self.assertEqual(v,['8','5']);self.assertEqual(n,'上午8点半到下午5点半。')
 def test_duration(self):
  a,v,n=protect('保质期为十八个月，本授权为期三年。','zh-my');self.assertEqual(v,['18','3'])
 def test_ambiguous(self):
  for s in ['浇一点水','三年级','三年后','上午十三点','上午九点十五','下午三点一刻','AB123','为期三年级']:
   self.assertEqual(protect(s,'zh-my'),(s,[],s),s)
 def test_unsupported_minutes(self):
  self.assertEqual(protect('下午两点九十九分','zh-my')[1],[])
 def test_transport(self):
  self.assertEqual(protect('D8714次列车、G2873次高铁、MU2031航班','zh-my')[1],['D8714','G2873','MU2031'])
 def test_myanmar_unchanged(self):
  self.assertEqual(protect('မနက် ၆ နာရီ','my-zh'),('မနက် [[N1]] နာရီ',['၆'],'မနက် ၆ နာရီ'))
 def test_collision(self):
  with self.assertRaises(ValueError):protect('[[n1]]','zh-my')
 def test_numeric_range(self):
  for i,s in enumerate('一 二 三 四 五 六 七 八 九 十 十一 十二 十三 十四 十五 十六 十七 十八 十九 二十 二十一'.split(),1):self.assertEqual(number(s),i)
if __name__=='__main__':unittest.main()
