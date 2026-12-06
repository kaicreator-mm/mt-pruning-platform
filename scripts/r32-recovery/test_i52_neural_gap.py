import unittest,hashlib
from i52_neural_gap import select
def row(i,src,domain='daily',d='zh-my'):
 return dict(id=str(i),article=str(i),direction=d,domain=domain,source=src,target='target',source_sha256=hashlib.sha256(src.encode()).hexdigest(),target_sha256=hashlib.sha256(b'target').hexdigest(),response_start=1,input_ids=[1,2],teacher='gemini')
class Test(unittest.TestCase):
 def test_selection_disjoint_deterministic(self):
  tr=[row(1,'苹果香蕉'),row(2,'运输合同'),row(3,'软件开发'),row(4,'苹果香蕉'),row(5,'another source',d='my-zh'),row(6,'different text',d='my-zh')]
  p=[row(0,'苹果香蕉')]
  a=select(tr,p,{'2'},{'daily':1});b=select(list(reversed(tr)),p,{'2'},{'daily':1})
  self.assertEqual(a,b);self.assertEqual(a[0]['id'],'3');self.assertEqual(len(a),2)
 def test_insufficient(self):
  with self.assertRaises(AssertionError):select([],[],set(),{'daily':1})
 def test_source_hash(self):
  tr=[row(1,'abc'),row(2,'def',d='my-zh')];tr[0]['source_sha256']='wrong'
  with self.assertRaises(AssertionError):select(tr,[],set(),{'daily':1})
if __name__=='__main__':unittest.main()
