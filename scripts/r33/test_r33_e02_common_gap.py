import unittest
from r33_e02_common_gap import features,category,digits
class T(unittest.TestCase):
 def test_digits(self):
  self.assertEqual(digits('၁,၂၃၄.၅၀'),digits('1234.5'))
  self.assertNotEqual(digits('48'),digits('40'))
 def test_source_only(self):
  a=dict(direction='zh-my',source='48小时之前完成订单',target='၄၈ နာရီ အော်ဒါ')
  b=dict(a,target='错误')
  self.assertEqual(category(features(a)),category(features(b)))
  self.assertEqual(features(a)['literal_status'],'ALL_SOURCE_LITERAL_VALUES_PRESENT')
  self.assertEqual(features(b)['literal_status'],'SOURCE_LITERAL_VALUES_NOT_ALL_PRESENT_REVIEW')
 def test_relation(self):
  x=features(dict(direction='my-zh',source='မလိုဘဲ သွားနိုင်ပါတယ်',target='无需即可前往'))
  self.assertEqual(category(x),'relation');self.assertIn('no_need',x['target_relation_cues'])
if __name__=='__main__':unittest.main()
