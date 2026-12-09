import json,sys,tempfile,unittest,shutil
from pathlib import Path
root=Path.cwd()
sys.path.insert(0,str(root/'scripts/r38_r2/l01'))
from preflight_ledger import aggregate
class TestLedger(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.r=Path(self.tmp.name)/'preflight';self.r.mkdir()
  src=root/'docs/research/r38-r2/l01/preflight'
  self.pins={}
  for k in ('L3_LOOP','L3_PAR','L15_18_LOOP'):
   shutil.copytree(src/k,self.r/k)
   self.pins[k]={str(i):json.loads((self.r/k/f'{i:02}.result.json').read_text())['checkpoint_sha256'] for i in (1,2)}
  self.plan=root/'.agent/execution/R38-R2-L01/bounded-plan.json'
 def tearDown(self):self.tmp.cleanup()
 def test_partial_no_authority(self):
  x=aggregate(self.plan,self.r,self.pins)
  self.assertEqual((x['completed_updates'],x['complete_arms']),(6,3))
  self.assertFalse(x['continuation_authority_created'])
  self.assertEqual(len(x['pairs']),1)
 def test_missing_source_pin(self):
  self.pins['L3_PAR']['2']='0'*64
  with self.assertRaises(ValueError):aggregate(self.plan,self.r,self.pins)
 def test_incomplete_attempt(self):
  (self.r/'L3_PAR'/'02.result.json').unlink()
  with self.assertRaises(ValueError):aggregate(self.plan,self.r,self.pins)
 def test_wrong_visit_count(self):
  p=self.r/'L3_PAR'/'02.result.json';x=json.loads(p.read_text());x['forward_routed_expert_calls']-=8;p.write_text(json.dumps(x))
  with self.assertRaises(ValueError):aggregate(self.plan,self.r,self.pins)
 def test_loss_mismatch(self):
  p=self.r/'L3_PAR'/'01.result.json';x=json.loads(p.read_text());x['losses'][0]['loss']+=1;p.write_text(json.dumps(x))
  with self.assertRaises(ValueError):aggregate(self.plan,self.r,self.pins)
