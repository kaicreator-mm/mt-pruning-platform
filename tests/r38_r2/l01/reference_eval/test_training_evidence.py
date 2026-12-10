import sys,tempfile,json,hashlib,unittest
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/reference_eval'))
from training_evidence import initial_seal,verify,ARMS
from segments import sha
def wr(p,x):p.write_text(json.dumps(x))
class TestTrainingEvidence(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory();self.s=Path(self.t.name)
        self.plan={'total_optimizer_steps':110,'arms':[dict(id=a,updates=22) for a in sorted(ARMS)]+[dict(id='FUSION_OFF',updates=0)]}
        wr(self.s/'bounded-plan.json',self.plan)
        self.pin=hashlib.sha256((self.s/'bounded-plan.json').read_bytes()).hexdigest()
        self.r=[];arms={}
        for a in sorted(ARMS):
            d=self.s/'runs'/a;d.mkdir(parents=True)
            for i in range(1,23):
                unit=f'{a}-{(i+1)//2}';cp=d/f'{i:02}.pt';cp.write_bytes(f'{a}-{i}'.encode());h=hashlib.sha256(cp.read_bytes()).hexdigest()
                att=dict(arm=a,update=i,plan_sha256=self.pin,lease=unit)
                wr(d/f'{i:02}.attempt.json',att);wr(d/f'{i:02}.result.json',{**att,'checkpoint_sha256':h})
                if i%2==0:self.r.append(dict(unit=unit,event='release',project='mt-pruning-platform',kind='gpu',batch='r38-r2-l01-'+unit,rc=0,tree_terminated=True))
            arms[a]=dict(verified=22,attempted=22,latest_checkpoint_sha256=h)
        self.snapshot=dict(status='IDLE_OR_OTHER_WORK',gpu_used_mib=0,other_lease=False,active_lease=None,pending=[],errors=[],verified_updates=110,attempted_updates=110,release_verified_updates=110,arms=arms)
    def tearDown(self):self.t.cleanup()
    def contiguous(self,d,a):return [json.loads((d/f'{i:02}.result.json').read_text()) for i in range(1,23)]
    def seal(self):return initial_seal(self.s,self.plan,self.pin,self.r,self.contiguous,self.snapshot)
    def test_all_release_binding(self):
        e=self.seal();self.assertEqual(len(e['release_sha256']),55)
        self.assertEqual(len(verify(self.s,self.plan,self.pin,self.r,self.contiguous,e,sha(e))),5)
        self.r[0]['rc']=1
        with self.assertRaises(ValueError):verify(self.s,self.plan,self.pin,self.r,self.contiguous,e,sha(e))
    def test_missing_release_and_monitor(self):
        self.snapshot['release_verified_updates']=108
        with self.assertRaises(ValueError):self.seal()
        self.snapshot['release_verified_updates']=110
        self.r.pop()
        with self.assertRaises(ValueError):self.seal()
    def test_valid_shaped_receipt_change(self):
        e=self.seal();p=self.s/'runs'/sorted(ARMS)[0]/'22.result.json';x=json.loads(p.read_text());x['extra']='changed';wr(p,x)
        with self.assertRaises(ValueError):verify(self.s,self.plan,self.pin,self.r,self.contiguous,e,sha(e))
    def test_no_partial_or_mixed_ledger(self):
        (self.s/'eval').mkdir()
        with self.assertRaises(ValueError):self.seal()
        (self.s/'eval').rmdir()
        (self.s/'runs'/sorted(ARMS)[0]/'22.partial').write_text('partial')
        with self.assertRaises(ValueError):self.seal()
