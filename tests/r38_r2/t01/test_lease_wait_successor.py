import pathlib as P,sys,json,unittest,tempfile,hashlib
from unittest.mock import patch
R=P.Path(__file__).resolve().parents[3];S=R/'scripts/r38_r2/t01';D=R/'docs/research/r38-r2/t01/lease-wait-delta';sys.path.insert(0,str(S))
import lease_wait_successor as W
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class BoundedWait(unittest.TestCase):
 def test_exact_model_body(self):
  a=(S/'dispatch_lease_successor.py').read_text();b=(S/'dispatch_lease_wait_successor.py').read_text()
  self.assertEqual(a[a.index('def run('):a.index('def main():')],b[b.index('def run('):b.index('def main():')])
 def test_frozen_proposal(self):
  p=json.loads((D/'lease-wait-successor.json').read_text())
  self.assertEqual((p['cap'],p['consumed_before'],p['remaining']),(38,15,23))
  self.assertEqual(p['checkpoint_sha256'],W.CP15)
  self.assertEqual(p['candidate_sha256'],W.CAND_SHA)
  for n,h in p['runtime_scripts'].items():self.assertEqual(sha(S/n),h)
  for n,h in p['evidence_sha256'].items():self.assertEqual(sha(D/n),h)
 def test_unique_id(self):
  self.assertEqual(len({W.units(i) for i in range(15,38)}),23)
  self.assertEqual(W.units(15)[0],'lease-r38-r2-t01-repair-g3-16-s2')
  for i in (9,14,38):
   with self.assertRaises(AssertionError):W.units(i)
 def test_attempt_guard(self):
  with tempfile.TemporaryDirectory() as d,patch.object(W,'ATTEMPTS',P.Path(d)),patch.object(W.L,'history'):
   u,h=W.units(15);W.attempt(u,h,'unused')
   p=P.Path(d)/u;p.mkdir()
   with self.assertRaises(AssertionError):W.attempt(u,h,'unused')
   f=p/'events.ndjson'
   rows=[dict(event='PRELEASE_BEGIN',unit=u,holder=h,reason='bounded_wait_30s'),dict(event='LOCKS_ACQUIRED',unit=u,holder=h,reason='all_four_postlock_pass')]
   def write(r):f.write_text(''.join(json.dumps(x)+'\n' for x in r))
   write(rows);self.assertEqual(W.attempt(u,h,'active'),sha(f))
   for bad in (rows[:1],rows+[dict(rows[0],event='PRELEASE_BUSY')],[dict(rows[0],holder='bad'),rows[1]]):
    write(bad)
    with self.assertRaises(AssertionError):W.attempt(u,h,'active')
   write(rows+[dict(rows[0],event='LEASE_TERMINAL',reason='rc=0 tree=true')])
   self.assertEqual(W.attempt(u,h,'released'),sha(f))
 def test_checkpoint_mixed_chain(self):
  xs=[dict(anchor_sha256=W.ANCHOR,authority_sha256=W.AUTH,checkpoint_sha256=W.L.INITIAL_CP,consumed=9,events=0)]
  for c in range(10,16):
   xs.append(dict(xs[0],consumed=c,events=2*(c-9),lease_successor_sha256=W.OLD_SHA,completed=c-9,hold=False))
  xs[-1]['checkpoint_sha256']=W.CP15
  u,h=W.units(15)
  y=dict(xs[-1],consumed=16,events=14,completed=7,lease_successor_sha256='new',prelease_attempt_sha256='a'*64,lease_release=dict(unit=u,holder=h,rc=0,tree_terminated=True))
  with patch.object(W.old,'checkpoint_comments',return_value=xs+[y]):self.assertEqual(W.checkpoints({},'new'),y)
  for bad in (dict(y,events=15),dict(y,lease_successor_sha256=W.OLD_SHA),dict(y,lease_release=dict(y['lease_release'],unit='old')),dict(y,anchor_sha256='bad')):
   with patch.object(W.old,'checkpoint_comments',return_value=xs+[bad]):
    with self.assertRaises(AssertionError):W.checkpoints({},'new')
 def test_actual_isolated_v100_fixture(self):
  x=json.loads((D/'isolated-lock-result.json').read_text())
  self.assertEqual([r['rc'] for r in x['cases']],[0,75,75,75])
  self.assertTrue(all(r['all_locks_released'] for r in x['cases']))
  self.assertEqual(x['model_configurations']+x['shared_lock_changes'],0)
 def test_actual_isolated_unit(self):
  x=json.loads((D/'isolated-unit-result.json').read_text())
  self.assertEqual(x['candidate_sha256'],W.CAND_SHA)
  self.assertEqual((x['rc'],x['duplicate_rc']),(0,75))
  self.assertTrue(x['all_locks_released'] and x['child']['all_four_locks_held'] and x['child']['actual_lease_json_valid'])
  self.assertFalse(x['production_locks_used'])
  self.assertEqual(x['child']['model_configurations'],0)
  self.assertTrue(x['receipts'][-1]['tree_terminated'])
  self.assertEqual([e['event'] for e in x['attempt_events']],['PRELEASE_BEGIN','LOCKS_ACQUIRED','LEASE_TERMINAL'])
