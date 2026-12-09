import unittest,copy,sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[3]/'scripts/r38_r2/a02'))
from e3_delta_guard import *
S={'S1':{'gloss':'a','target_equivalents':['a']},'S2':{'gloss':'b','target_equivalents':['b']}}
C={'case_id':'C','source_text':'甲乙丙。','target_text':'test','query_span':'乙','visible_context':'甲乙','source_or_target_prefix':'甲乙','visibility_phase':'prefix_sufficient','expected_action':'ACCEPT','expected_sense_id':'S1','negative_sense_ids':['S2'],'reason':'hidden'}
class Test(unittest.TestCase):
 def test_ok(self): self.assertEqual(case_flags(C,S),[])
 def test_conflict(self): self.assertIn('POSITIVE_NEGATIVE_CONFLICT',case_flags(dict(C,negative_sense_ids=['S1']),S))
 def test_no_target(self): self.assertIn('ACCEPT_TARGET_MISSING',case_flags(dict(C,target_text=None),S))
 def test_full(self): self.assertIn('FULL_SOURCE_MISMATCH',case_flags(dict(C,visibility_phase='full_source_required'),S))
 def test_full_prefix(self): self.assertIn('NO_MEANINGFUL_SOURCE_SUFFIX',case_flags(dict(C,visible_context='甲乙丙',source_or_target_prefix='甲乙丙'),S))
 def test_future(self): self.assertIn('VISIBLE_PREFIX_MISMATCH',case_flags(dict(C,visible_context='甲乙丙'),S))
 def test_stale(self):
  with self.assertRaises(ValueError):apply_atomic({'C':C},[{'case_id':'C','before_sha256':'wrong','after':C}],{'C':S})
 def test_duplicate(self):
  p={'case_id':'C','before_sha256':digest(C),'after':C}
  with self.assertRaises(ValueError):apply_atomic({'C':C},[p,p],{'C':S})
 def test_partial(self):
  with self.assertRaises(ValueError):apply_atomic({'C':C},[{'case_id':'C','before_sha256':digest(C),'after':{'case_id':'C'}}],{'C':S})
 def test_atomic(self):
  b=copy.deepcopy(C);p={'case_id':'C','before_sha256':digest(C),'after':dict(C,reason='new')};r=apply_atomic({'C':C},[p],{'C':S});self.assertEqual(C,b);self.assertEqual(r['C']['reason'],'new')
 def test_version(self):
  with self.assertRaises(ValueError):scoped_labels(C,S,None,'wrong')
 def test_scope(self):
  r=dict(C,expected_action='REJECT',expected_sense_id=None,target_text=None)
  with self.assertRaises(ValueError):scoped_labels(r,S,'REJECT_ALL_EXISTING_CANDIDATES',digest(S))
  self.assertEqual(scoped_labels(r,S,'REJECT_SPECIFIC_CANDIDATES',digest(S)),{'S1':'UNSUPERVISED','S2':'REJECT'})
 def test_projection_permutation(self):
  labs=scoped_labels(C,S,None,digest(S));results=[]
  for seed in range(8):
   x,y=project_for_check(C,S,labs,seed);self.assertEqual(set(x),{'visible_context','query_span','candidates'});self.assertEqual(set(x['candidates'][0]),{'gloss','target_equivalents'});results.append([f['gloss'] for f in x['candidates']]);self.assertEqual({f['gloss']:l for f,l in zip(x['candidates'],y)},{'a':'ACCEPT','b':'REJECT'})
  self.assertGreater(len({tuple(x) for x in results}),1)
 def test_abstain(self):
  r=dict(C,expected_action='ABSTAIN',expected_sense_id=None,target_text=None,negative_sense_ids=[])
  self.assertEqual(set(scoped_labels(r,S,None,digest(S)).values()),{'UNSUPERVISED'})
 def test_duplicate_json(self):
  with self.assertRaises(ValueError):strict_json('{"a":1,"a":2}')
if __name__=='__main__':unittest.main()
