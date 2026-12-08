import collections,hashlib,importlib.util,json,pathlib,unittest
ROOT=pathlib.Path(__file__).resolve().parents[3];D=ROOT/'docs/research/r38-r1/a01'
def read(n):return json.loads((D/n).read_text())
def load(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
roles=load('data_roles','mtpruning/r38_r1/contracts/data_roles.py')
combined=load('combined','scripts/r38_r1/a01/check_combined_role_hashes.py')
class FinalBinding(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.a=read('reviewed-role-binding.json');cls.rows=cls.a['selected']
 def test_exact_counts(self):
  self.assertEqual(len(self.rows),144)
  self.assertEqual(collections.Counter((r['direction'],r['role']) for r in self.rows),{(d,r):n for d in ('my-zh','zh-my') for r,n in [('pilot',8),('fresh',32),('retention',16),('calibration',8),('selection',8)]})
 def test_inherited_unchanged(self):
  old=read('quota-replacement-candidate.json')['inherited_proposed_rows'];actual={r['group']:r for r in self.rows}
  self.assertEqual(len(old),107)
  for r in old:
   for k in ('source_sha256','reference_sha256','direction','review_receipt','tags'):self.assertEqual(actual[r['group']][k],r[k])
   self.assertEqual(actual[r['group']]['role'],r['proposed_final_role'])
 def test_new_exposure_and_selection(self):
  r=self.a['replacement_exposure_ledger'];self.assertEqual(collections.Counter(x['disposition'] for x in r),{'ACCEPT_RESEARCH_REFERENCE':37,'HOLD':10,'REJECT':2,'NOT_REVIEWED_QUEUE_REMAINDER':34})
  new={x['group'] for x in self.rows if x['review_receipt']=='#69/7522398083'}
  self.assertEqual(new,{x['group'] for x in r if x['disposition']=='ACCEPT_RESEARCH_REFERENCE'})
 def test_request_bindings(self):
  actual={r['group']:r for r in read('candidate-tokenization.json')['rows']+read('quota-source-host-result.json')['tokenization']['rows']}
  self.assertEqual(len({r['request_sha256'] for r in self.rows}),144)
  for r in self.rows:
   for k in ('source_sha256','reference_sha256','direction','request_sha256','prompt_token_sha256','prompt_text_sha256','prompt_tokens'):self.assertEqual(r[k],actual[r['group']][k])
   self.assertLessEqual(r['prompt_tokens']+640,2048)
 def test_eval_not_train_or_admitted(self):
  self.assertTrue(all(r['train_allowed'] is False and 'NOT_ADMITTED' in r['status'] for r in self.rows))
  self.assertEqual(self.a['counts']['new_admitted'],0)
  with self.assertRaises(roles.ContractError):roles.validate_frozen_roles(self.rows)
 def test_raw_and_normalized_unique(self):
  seen={}
  for r in self.rows:
   for k in ('source_sha256','reference_sha256','source_normalized_sha256','reference_normalized_sha256'):self.assertEqual(seen.setdefault(r[k],r['group']),r['group'])
 def test_missing_actual_fit_fails_closed(self):
  with self.assertRaises(ValueError):combined.check({},self.a)
 def test_fixture_combined_collision(self):
  def h(s):return hashlib.sha256(s.encode()).hexdigest()
  fit=[]
  for i in range(110):
   r={'group':f'fixture-{i}','source_id':f'fixture-{i}','role':'fit'}
   r.update({k:h(str(i)+k) for k in combined.HASH_FIELDS});fit.append(r)
  f={'status':'ACTUAL_FIT_METADATA_RECONSTRUCTED_NOT_R38_ADMISSION','fit_reconstruction':{'fit_verified':110},'rows':fit}
  self.assertEqual(combined.check(f,self.a)['collisions'],[])
  fit[0]['target_normalized_sha256']=self.rows[0]['reference_normalized_sha256']
  self.assertEqual(combined.check(f,self.a)['status'],'HOLD_COLLISION')
if __name__=='__main__':unittest.main()
