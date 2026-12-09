import sys,json,hashlib,tempfile,unittest
from pathlib import Path
from datetime import datetime,timezone
from unittest.mock import patch
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/supervision'))
import monitor as m
class Tests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.s=Path(self.tmp.name);self.now=datetime.now(timezone.utc)
  def wr(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x))
  self.wr=wr
  groups=[dict(direction='my-zh' if i<5 else 'zh-my',tokens=10,response_tokens=3) for i in range(10)]
  sch=[dict(update=i,tokens=100,groups=groups) for i in range(1,23)]
  self.plan=dict(total_optimizer_steps=110,max_new_generation_requests=192,arms=[dict(id=k,updates=22,extra_physical_block_visits=0) for k in m.ARMS],fit_schedule=sch)
  wr(self.s/'bounded-plan.json',self.plan);self.release={}
  self.gate=dict(review_id=7558885338,controller_id=7558941148,status='CONTROLLER_ACCEPTED_ACTUAL_PREFLIGHT_ALL_ARMS',source_hashes={},preflight_checkpoints={},preflight_receipts={})
  wr(self.s/'kv-forced-prefix-diagnostic-v1/terminal.json',dict(status='HOLD_NUMERICAL_OR_ARGMAX_MISMATCH'))
  for k in m.ARMS:
   for i in (1,2):self.add(k,i,'lease-'+k,0 if i==1 else 1)
   d=self.s/'runs'/k;self.gate['preflight_checkpoints'][k]=m.sha(d/'02.pt');self.gate['preflight_receipts'][k]=m.sha(d/'02.result.json')
   self.release['lease-'+k]=[dict(rc=0,tree_terminated=True)]
  wr(self.s/'continuation-authority.json',self.gate)
  self.p1=patch.object(m,'PLAN',m.sha(self.s/'bounded-plan.json'));self.p1.start()
  # Update attempt/result plan hashes to fixture PLAN after creation.
  for k in m.ARMS:
   for i in (1,2):
    for suffix in ('attempt','result'):
     f=self.s/'runs'/k/f'{i:02}.{suffix}.json';x=m.read(f);x['plan_sha256']=m.PLAN;wr(f,x)
   self.gate['preflight_receipts'][k]=m.sha(self.s/'runs'/k/'02.result.json')
  wr(self.s/'continuation-authority.json',self.gate)
  self.p2=patch.object(m,'GATE',m.sha(self.s/'continuation-authority.json'));self.p2.start()
 def tearDown(self):self.p2.stop();self.p1.stop();self.tmp.cleanup()
 def add(self,k,i,unit,ab,attempt_only=False):
  d=self.s/'runs'/k;d.mkdir(parents=True,exist_ok=True);s=self.plan['fit_schedule'][i-1]
  self.wr(d/f'{i:02}.attempt.json',dict(arm=k,update=i,lease=unit,plan_sha256=m.PLAN,schedule_sha256=hashlib.sha256(m.canon(s)).hexdigest()))
  if attempt_only:return
  ck=d/f'{i:02}.pt';ck.write_bytes(f'{k}-{i}'.encode())
  self.wr(d/f'{i:02}.result.json',dict(arm=k,update=i,lease=unit,plan_sha256=m.PLAN,checkpoint_sha256=m.sha(ck),groups=10,tokens=100,forward_routed_expert_calls=37600,losses=[dict(**g,loss=1.) for g in s['groups']],grads=dict(A=ab,B=ab,g=1,b=1),memory=dict(peak_allocated_mib=1,peak_reserved_mib=2),wall_seconds=1))
 def run_check(self,lease=None):return m.inspect(self.s,lease,self.release,self.now)
 def active(self):return dict(project='mt-pruning-platform',kind='gpu',batch='r38-r2-l01-fixture',unit='active',deadline_utc='2099-01-01T00:00:00Z')
 def test_sealed(self):
  r=self.run_check();self.assertEqual((r['verified_updates'],r['release_verified_updates'],r['status']),(10,10,'IDLE_OR_OTHER_WORK'))
 def test_pending(self):
  self.add(m.ARMS[0],3,'active',1,True);r=self.run_check(self.active());self.assertEqual(r['status'],'RUNNING');self.assertEqual(r['attempted_updates'],11)
  self.add(m.ARMS[0],3,'active',1);r=self.run_check(self.active());self.assertEqual((r['verified_updates'],r['release_verified_updates']),(11,10))
 def test_incomplete_after_release(self):
  self.add(m.ARMS[0],3,'active',1,True);self.assertEqual(self.run_check()['status'],'HOLD_ALERT')
 def test_bad_checkpoint(self):
  self.add(m.ARMS[0],3,'active',1);(self.s/'runs'/m.ARMS[0]/'03.pt').write_bytes(b'changed');self.assertEqual(self.run_check(self.active())['status'],'HOLD_ALERT')
 def test_failed_release(self):
  self.add(m.ARMS[0],3,'active',1);self.release['active']=[dict(rc=1,tree_terminated=True)];self.assertEqual(self.run_check()['status'],'HOLD_ALERT')
 def test_eval_hold(self):
  (self.s/'eval').mkdir()
  with self.assertRaises(ValueError):self.run_check()
