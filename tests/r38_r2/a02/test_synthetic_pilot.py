import importlib.util,json,pathlib as P,tempfile,unittest
ROOT=P.Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('pilot',ROOT/'scripts/r38_r2/a02/audit_synthetic_pilot.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
CONTRACT=ROOT/'docs/research/r38-r1/a01/final-research-contract.json'
def fixture(i,v):
    # Deliberately artificial parser-test tokens, never data candidates.
    d='zh-my' if i<=100 else 'my-zh'
    a='测'+str(i)+v;b='က'+str(i)+v
    if d=='my-zh':a,b=b,a
    g=f'G{i:03}'
    return dict(schema_version=M.SCHEMA,batch_id=M.BATCH,group_id=g,record_id=g+'-'+v,variant=v,direction=d,category=M.CATEGORIES[((i-1)%100)//10],length_bucket='short',source_text=a,target_text=b,contrast_feature='TEST_ONLY',semantic_invariants=[],ambiguity_note='',origin='gemini_synthetic',role='QUARANTINE_CANDIDATE_ONLY',reference_status='UNVERIFIED_SYNTHETIC',generator_model='TEST_FIXTURE',self_check='PASS')
class Intake(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.p=P.Path(self.tmp.name)
        self.rows=[[fixture(i,v) for i in range(1+j*50,51+j*50) for v in ('A','B')] for j in range(4)]
    def write(self):
        for n,rows in zip(M.FILES,self.rows):(self.p/n).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
        (self.p/'manifest.json').write_text(json.dumps(dict(batch_id=M.BATCH,group_count=200,files=[dict(name=n,rows=100) for n in M.FILES],uncertain_count=0)))
    def run_audit(self):self.write();return M.audit(self.p,CONTRACT)
    def test_complete(self):
        r=self.run_audit();self.assertEqual((r['groups'],r['records'],r['new_admitted_groups']),(200,400,0));self.assertEqual(r['direction_groups'],{'zh-my':100,'my-zh':100})
    def test_duplicate_key(self):
        with self.assertRaises(ValueError):M.loads('{"a":1,"a":2}')
    def test_wrong_role(self):
        self.rows[0][0]['role']='fit'
        with self.assertRaises(ValueError):self.run_audit()
    def test_missing_record(self):
        self.rows[0].pop()
        with self.assertRaises(ValueError):self.run_audit()
    def test_split_group(self):
        self.rows[0][1],self.rows[1][1]=self.rows[1][1],self.rows[0][1]
        with self.assertRaises(ValueError):self.run_audit()
    def test_wrong_direction(self):
        self.rows[0][0]['direction']='my-zh'
        with self.assertRaises(ValueError):self.run_audit()
    def test_reverse_overlap(self):
        r=self.rows[0][0];s=self.rows[2][0];s['source_text'],s['target_text']=r['target_text'],r['source_text']
        self.assertIn(('G001','G101'),[tuple(x) for x in self.run_audit()['cross_group_exact_or_reverse_pairs']])
    def test_within_variant_identity(self):
        self.rows[0][1]['target_text']=self.rows[0][0]['target_text']
        self.assertIn('G001',self.run_audit()['within_group_identical_side_groups'])
    def test_metadata_pin(self):
        self.write();p=self.p/'bad.json';p.write_text('{}')
        with self.assertRaises(ValueError):M.audit(self.p,p)
    def test_wrong_language(self):
        self.rows[0][0]['target_text']='latin only'
        with self.assertRaises(ValueError):self.run_audit()
    def test_duplicate_record(self):
        self.rows[0][1]=self.rows[0][0].copy()
        with self.assertRaises(ValueError):self.run_audit()
    def test_uncertain_manifest(self):
        self.rows[0][0]['self_check']='UNCERTAIN'
        with self.assertRaises(ValueError):self.run_audit()
