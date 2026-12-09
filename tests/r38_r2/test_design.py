import hashlib,json,pathlib,subprocess,unittest
ROOT=pathlib.Path(__file__).resolve().parents[2]; D=ROOT/'docs/research/r38-r2'
def read(n):return json.loads((D/n).read_text())
def git(*a):return subprocess.check_output(['git','-C',str(ROOT),*a])
class Design(unittest.TestCase):
 def setUp(self):
  self.x=read('task-dag.json'); self.t={t['id']:t for t in self.x['tasks']}
 def test_acyclic_exact_edges(self):
  self.assertEqual(len(self.t),23);self.assertEqual(len(self.x['tasks']),23)
  self.assertEqual(sum(len(t['dependencies']) for t in self.t.values()),53)
  seen=set()
  for t in self.x['tasks']:
   deps=[d['task'] for d in t['dependencies']]
   self.assertEqual(len(deps),len(set(deps)));self.assertTrue(set(deps)<=seen)
   self.assertTrue(all(d['mode'] in ('POSITIVE','TERMINAL_ONLY') for d in t['dependencies']))
   seen.add(t['id'])
  self.assertEqual({d['task'] for d in self.t['Z01']['dependencies']},set(self.t)-{'Z01'})
  self.assertTrue(all(d['mode']=='TERMINAL_ONLY' for d in self.t['Z01']['dependencies']))
 def test_optional_vs_positive(self):
  self.assertEqual({d['task']:d['mode'] for d in self.t['J01']['dependencies']},{'C04':'POSITIVE','M02':'TERMINAL_ONLY','P01':'TERMINAL_ONLY'})
  self.assertEqual({d['task'] for d in self.t['C01']['dependencies']},{'L02','N05','T01'})
  def ancestors(k):
   return {d['task'] for d in self.t[k]['dependencies']} | set().union(*(ancestors(d['task']) for d in self.t[k]['dependencies']))
  for k in ('L01','L02','N01','N02','N03','N04','N05','M01'):self.assertNotIn('T01',ancestors(k))
  self.assertIn('T01',ancestors('Q01'));self.assertIn('FULL_TARGET',self.t['Q01']['acceptance'])
 def test_caps_and_unique_writes(self):
  writes=[]
  for t in self.t.values():
   self.assertEqual(t['review'],'required')
   self.assertTrue(t['cap']['jit_required'])
   for k in ('candidate_arms','optimizer_steps_all_arms','new_free_generation_requests'):self.assertIsInstance(t['cap'][k],int);self.assertGreaterEqual(t['cap'][k],0)
   writes+=t['write_set']
  self.assertEqual(len(writes),len(set(writes)))
  for key,total in [('optimizer_steps_all_arms','optimizer_steps_ceiling'),('new_free_generation_requests','new_free_generation_requests_ceiling')]:
   self.assertEqual(sum(t['cap'][key] for t in self.t.values()),self.x['totals'][total])
  self.assertEqual(self.t['Q01']['cap']['new_free_generation_requests'],606+3*400)
  self.assertEqual(self.t['Q02']['cap']['new_free_generation_requests'],0)
  self.assertEqual(self.t['Q02']['cap']['optimizer_steps_all_arms'],0)
 def test_source_register(self):
  e=read('evidence-register.json')
  self.assertEqual(len(e['evidence']),16)
  self.assertEqual(len(e['prior_terminal']),5)
  self.assertEqual(e['prior_terminal']['D01']['disposition'],'NO_GO')
  self.assertEqual(e['prior_terminal']['M01']['disposition'],'NO_GO')
  # Cross-ref branch objects must be fetched before this test. Missing object fails closed.
  for r in e['evidence']:
   obj=r['commit']+':'+r['path']; raw=git('show',obj)
   self.assertEqual(hashlib.sha256(raw).hexdigest(),r['sha256'])
   self.assertEqual(git('rev-parse',obj).decode().strip(),r['blob'])
   if r['ref']!='integration':self.assertEqual(r['status'],'UNMERGED_ACTUAL_RESEARCH_EVIDENCE_NOT_ACCEPTANCE')
 def test_invariants(self):
  s=(D/'product-scope.md').read_text()
  for k in ('11,294,002,976','18,236,702,240','39.069','21.135','16GiB','95%','110%','#13','#27','K48/K32'):self.assertIn(k,s)
  a=(D/'architecture-research.md').read_text()
  for k in ('A_c/A_t/D<=.002','local residual<=.005','2048','no future token','no tokenizer replacement','Omni eval-only'):self.assertIn(k,a)
  self.assertIn('PENDING_INDEPENDENT_REVIEW',self.x['status'])
  self.assertIn('no native materialization',self.x['execution'])
 def test_prior_unchanged(self):
  # exact original base tree is preserved. Only new R2 design/test paths permitted.
  base=self.x['base']
  self.assertEqual(git('rev-parse',base+'^{tree}').decode().strip(),self.x['base_tree'])
  paths=git('diff','--name-only',base).decode().splitlines()+git('ls-files','--others','--exclude-standard').decode().splitlines()
  self.assertTrue(all(p.startswith(('docs/research/r38-r2/','tests/r38_r2/')) for p in paths))
if __name__=='__main__':unittest.main()
