import copy,json,sys,unittest
from pathlib import Path
root=Path.cwd()
sys.path.insert(0,str(root/'scripts/r38_r2/a02c'))
from verify_core_roles import main,validate_roles,AUTH
class TestCore(unittest.TestCase):
 def setUp(self):
  base=root/'docs/research/r38-r1/a01'
  self.c=json.loads((base/'final-research-contract.json').read_text())
  self.f=json.loads((base/'final-fit-metadata.json').read_text())
  self.e=json.loads((base/'reviewed-role-binding.json').read_text())
  self.a=json.loads((root/'docs/research/r38-r2/a02c/current-source-assets.json').read_text())
 def check(self,authority=AUTH):return validate_roles(self.c,self.f,self.e,self.a,authority)
 def test_actual(self):
  x=main(root);self.assertEqual(x['stats']['rows'],254);self.assertEqual(x['request_bindings_verified'],144)
 def test_eval_training_rejected(self):
  next(x for x in self.c['rows'] if x['role']!='fit')['train_allowed']=True
  with self.assertRaises(ValueError):self.check()
 def test_synthetic_rejected(self):
  next(x for x in self.c['rows'] if x['role']=='fit')['source_corpus']='E4'
  with self.assertRaises(ValueError):self.check()
 def test_duplicate_group_rejected(self):
  self.c['rows'][1]['group']=self.c['rows'][0]['group']
  with self.assertRaises(ValueError):self.check()
 def test_missing_asset_rejected(self):
  self.a['assets'].pop()
  with self.assertRaises(ValueError):self.check()
 def test_drift_rejected(self):
  self.a['assets'][0]['sha256']='0'*64
  with self.assertRaises(ValueError):self.check()
 def test_missing_current_authority(self):
  with self.assertRaises(ValueError):self.check('#30/7523601987')
 def test_missing_original_license(self):
  next(x for x in self.c['rows'] if x['source_corpus']=='TICO19')['provenance']['original_license']='UNKNOWN'
  with self.assertRaises(ValueError):self.check()
 def test_collision_rejected_even_if_prior_matches(self):
  f=self.c['rows'][0]; e=next(x for x in self.c['rows'] if x['role']!='fit')
  e['source_sha256']=f['source_sha256']
  next(x for x in self.e['selected'] if x['group']==e['group'])['source_sha256']=f['source_sha256']
  with self.assertRaises(ValueError):self.check()
if __name__=='__main__':unittest.main()
