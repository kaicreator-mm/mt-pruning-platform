import pathlib as P,sys,json,unittest,tempfile,hashlib
from unittest.mock import patch
ROOT=P.Path(__file__).resolve().parents[3];S=ROOT/'scripts/r38_r2/t01';D=ROOT/'docs/research/r38-r2/t01/readiness-delta';sys.path.insert(0,str(S))
import readiness_probe as R
import readiness_successor as N
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def good():return dict(gpu_used_mib=0,gpu_apps=0,mt_procs=0,mt_units=[],free_bytes=R.MIN_FREE,load1=5.99,errors=[])
class Readiness(unittest.TestCase):
 def test_predicate_boundaries(self):
  self.assertEqual(R.classify(good()),[])
  for k,v in [('gpu_used_mib',1),('gpu_apps',1),('mt_procs',1),('mt_units',['r42-test']),('free_bytes',R.MIN_FREE-1),('load1',6),('load1',None),('load1',float('nan')),('errors',['command'])]:
   x=good();x[k]=v;self.assertTrue(R.classify(x),(k,v))
 def test_wait_transient_and_timeout(self):
  now=[0];out=[]
  def obs(deadline):return dict(ready=now[0]>=10)
  def sleep(t):now[0]+=t
  self.assertEqual(R.wait(obs,lambda:now[0],sleep,15,5,out.append),0)
  self.assertEqual(now[0],10);self.assertEqual(len(out),3)
  now[0]=0;out.clear()
  self.assertEqual(R.wait(lambda d:dict(ready=False),lambda:now[0],sleep,12,5,out.append),76)
  self.assertEqual(now[0],12);self.assertEqual(len(out),3)
 def test_deadline_not_ready(self):
  now=[0]
  def obs(d):now[0]=d;return dict(ready=True)
  self.assertEqual(R.wait(obs,lambda:now[0],lambda t:None,1,1,lambda x:None),76)
 def test_observation_error(self):
  import subprocess
  with patch.object(R.subprocess,'run',side_effect=subprocess.TimeoutExpired('test',1)):
   x=R.observe(R.time.monotonic()+60)
  self.assertFalse(x['ready']);self.assertTrue(x['errors']);self.assertIn('observation_error',x['reasons'])
 def test_model_body_preserved(self):
  a=(S/'dispatch_lease_wait_successor.py').read_text();b=(S/'dispatch_readiness_successor.py').read_text()
  self.assertEqual(a[a.index('def run('):a.index('def main():')],b[b.index('def run('):b.index('def main():')])
 def test_identity(self):
  self.assertEqual(N.units(18)[0],'lease-r38-r2-t01-repair-g3-19-s3')
  self.assertEqual(len({N.units(c) for c in range(18,38)}),20)
  for c in range(19,38):self.assertEqual(N.units(c),N.W.units(c))
  for c in (17,38):
   with self.assertRaises(AssertionError):N.units(c)
 def test_chain(self):
  xs=[dict(anchor_sha256=N.ANCHOR,authority_sha256=N.AUTH,checkpoint_sha256=N.L.INITIAL_CP,consumed=9,events=0)]
  for c in range(10,20):
   x=dict(xs[0],consumed=c,events=2*(c-9),completed=c-9,hold=False,lease_successor_sha256=N.W.OLD_SHA if c<=15 else N.PREV if c<=18 else 'new')
   if c>15:
    u,h=(N.W.units if c<=18 else N.units)(c-1)
    x.update(lease_release=dict(unit=u,holder=h,rc=0,tree_terminated=True),prelease_attempt_sha256='a'*64,readiness_sha256='b'*64)
   if c==15:x['checkpoint_sha256']=N.W.CP15
   if c==18:x['checkpoint_sha256']=N.CP18
   xs.append(x)
  with patch.object(N.old,'checkpoint_comments',return_value=xs):self.assertEqual(N.checkpoints({},'new'),xs[-1])
  for bad in (dict(xs[-1],lease_successor_sha256=N.PREV),dict(xs[-1],readiness_sha256='bad'),dict(xs[-1],lease_release=dict(xs[-1]['lease_release'],unit=N.W.units(18)[0]))):
   with patch.object(N.old,'checkpoint_comments',return_value=xs[:-1]+[bad]):
    with self.assertRaises(AssertionError):N.checkpoints({},'new')
 def test_attempt_receipt(self):
  with tempfile.TemporaryDirectory() as d,patch.object(N,'ATTEMPTS',P.Path(d)),patch.object(N.W,'ATTEMPTS',P.Path(d)/'old'),patch.object(N.L,'history'),patch.object(N,'absent_unit'):
   u,h=N.units(18);N.attempt(u,h,'unused')
   p=P.Path(d)/u;p.mkdir()
   with self.assertRaises(AssertionError):N.attempt(u,h,'unused')
   f=p/'events.ndjson';g=p/'readiness.ndjson'
   rows=[dict(event='PRELEASE_BEGIN',unit=u,holder=h,reason='readiness_and_locks_pass'),dict(event='LOCKS_ACQUIRED',unit=u,holder=h,reason='all_four_postlock_pass')]
   def write(a,b):f.write_text(''.join(json.dumps(x)+'\n' for x in a));g.write_text(''.join(json.dumps(x)+'\n' for x in b))
   ready=dict(good(),ready=True);bad=dict(ready,load1=6,ready=False)
   write(rows,[bad,ready,ready]);self.assertEqual(N.attempt(u,h,'active'),(sha(f),sha(g)))
   write(rows,[ready,bad]);self.assertRaises(AssertionError,N.attempt,u,h,'active')
   write(rows+[dict(rows[0],event='LEASE_TERMINAL',reason='rc=0 tree=true')],[ready,ready]);self.assertEqual(N.attempt(u,h,'released'),(sha(f),sha(g)))
 def test_evidence(self):
  p=json.loads((D/'readiness-successor.json').read_text())
  self.assertEqual((p['cap'],p['consumed_before'],p['remaining']),(38,18,20))
  self.assertEqual(p['candidate_sha256'],N.CAND_SHA)
  for n,h in p['runtime_scripts'].items():self.assertEqual(sha(S/n),h)
  for n,h in p['evidence_sha256'].items():self.assertEqual(sha(D/n),h)
  a=json.loads((D/'actual-readiness-observation.json').read_text());self.assertEqual(a['reasons'],R.classify(a))
  x=json.loads((D/'isolated-readiness-result.json').read_text());self.assertEqual([c['rc'] for c in x['cases']],[76,76,76,75,0]);self.assertTrue(all(not c['attempt_reserved'] and c['shared_history_unchanged'] and c['acquired_prefix_released'] for c in x['cases']))
