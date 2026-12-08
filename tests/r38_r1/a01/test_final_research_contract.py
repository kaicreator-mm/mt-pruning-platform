import copy,hashlib,importlib.util,json,pathlib,unittest
ROOT=pathlib.Path(__file__).resolve().parents[3];D=ROOT/'docs/research/r38-r1/a01'
def load(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
r=load('data_roles_final','mtpruning/r38_r1/contracts/data_roles.py')
AUTH='#30/7523601987'
class FinalContract(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.c=json.loads((D/'final-research-contract.json').read_text())
 def test_actual_all_rows(self):
  self.assertEqual(self.c['counts'],{'fit':110,'evaluation':144,'all':254,'Omni_eval':134,'TICO_eval':10,'new_admitted':0})
  actual=json.loads((D/'combined-role-hash-result.json').read_text())
  self.assertEqual(actual['rows'],254);self.assertEqual(actual['collisions'],[])
 def test_pending_validator(self):
  self.assertEqual(r.validate_pending_research_roles(self.c['rows'],authority_ref=AUTH),self.c['structural_validation'])
  with self.assertRaises(r.ContractError):r.validate_frozen_roles(self.c['rows'])
 def test_authority_missing(self):
  rows=copy.deepcopy(self.c['rows']);rows[0]['qualification_authority_ref']=''
  with self.assertRaises(r.ContractError):r.validate_pending_research_roles(rows,authority_ref=AUTH)
 def test_no_fake_custody(self):
  rows=copy.deepcopy(self.c['rows']);rows[0]['private_custody_status']='ESTABLISHED'
  with self.assertRaises(r.ContractError):r.validate_pending_research_roles(rows,authority_ref=AUTH)
 def test_no_suspected_protected(self):
  rows=copy.deepcopy(self.c['rows']);rows[0]['protected_classification']='UNKNOWN'
  with self.assertRaises(r.ContractError):r.validate_pending_research_roles(rows,authority_ref=AUTH)
 def test_omni_no_fit(self):
  rows=copy.deepcopy(self.c['rows']);a=next(x for x in rows if x['source_corpus']=='OmniL2L');a['train_allowed']=True
  with self.assertRaises(r.ContractError):r.validate_pending_research_roles(rows,authority_ref=AUTH)
 def test_omni_no_raw_redistribution(self):
  rows=copy.deepcopy(self.c['rows']);next(x for x in rows if x['source_corpus']=='OmniL2L')['raw_redistribution_allowed']=True
  with self.assertRaises(r.ContractError):r.validate_pending_research_roles(rows,authority_ref=AUTH)
 def test_bound_evidence(self):
  for n,v in self.c['evidence'].items():self.assertEqual(hashlib.sha256((ROOT/v['path']).read_bytes()).hexdigest(),v['sha256'],n)
 def test_formal_not_established(self):
  self.assertFalse(self.c['product_qualification'])
  self.assertEqual(self.c['scope']['private_custody'],'DEFERRED_TO_Q02_NOT_ESTABLISHED')
  self.assertEqual(self.c['optional']['reserved_eval_groups'],384)
if __name__=='__main__':unittest.main()
