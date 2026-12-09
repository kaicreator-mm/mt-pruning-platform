import pathlib as P,sys,json,unittest,tempfile,hashlib
from unittest.mock import patch
R=P.Path(__file__).resolve().parents[3];S=R/'scripts/r38_r2/t01';D=R/'docs/research/r38-r2/t01/lease-json-prelaunch-delta';sys.path.insert(0,str(S))
import lease_successor as L
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Successor(unittest.TestCase):
 def test_exact_frozen_scope(self):
  p=json.loads((D/'lease-successor.json').read_text())
  self.assertEqual(p['original_claim'],7535430736)
  self.assertEqual(p['consumed_before']+p['remaining'],p['cap'])
  self.assertEqual(p['anchor_sha256'],L.ANCHOR)
  self.assertFalse(p['model_candidate_changed'] or p['model_plan_changed'])
  for n,h in p['runtime_scripts'].items():self.assertEqual(sha(S/n),h)
  for n,h in p['evidence_sha256'].items():self.assertEqual(sha(D/n),h)
  self.assertEqual(set(p['runtime_scripts']),L.SCRIPTS)
 def test_exact_model_body(self):
  a=(S/'dispatch_repaired_arm.py').read_text();b=(S/'dispatch_lease_successor.py').read_text()
  a=a[a.index('def run('):a.index('def main():')]
  b=b[b.index('def run('):b.index('def main():')].rstrip()
  a=a.replace('  assert unit==f\'lease-r38-r2-t01-repair-g3-{s["consumed"]+1:02d}\'\n  assert holder==f\'r38-r2-t01-repair-g3-{s["consumed"]+1:02d}\'','  assert (unit,holder)==units(s["consumed"])').replace('  live_authority(h,anchor=anchor,checkpoint=checkpoint)','  ph=live(h,anchor,checkpoint)').replace("'lease':lease}","'lease':lease,'lease_successor_sha256':ph}")
  self.assertEqual(a.rstrip(),b)
 def test_no_repeat_unit(self):
  u,h=L.units(9);self.assertEqual(u,'lease-r38-r2-t01-repair-g3-10-s1');self.assertEqual(len({L.units(i) for i in range(9,38)}),29)
  with tempfile.TemporaryDirectory() as q,patch.object(L,'SHARED',P.Path(q)):
   p=P.Path(q)/'history.ndjson';p.write_text('{"bad":"historic"}\n');L.history(u,h,'unused')
   a={'event':'acquire','unit':u,'holder':h};p.write_text(json.dumps(a,separators=(',',':'))+'\n');L.history(u,h,'active')
   with self.assertRaises(AssertionError):L.history(u,h,'unused')
   r=dict(a,event='release',rc=0,tree_terminated=True);p.write_text(''.join(json.dumps(z,separators=(',',':'))+'\n' for z in (a,r)))
   self.assertEqual(L.history(u,h,'released')['rc'],0)
   with self.assertRaises(AssertionError):L.history(u,h,'active')
   p.write_text(p.read_text()+json.dumps(r,separators=(',',':'))+'\n')
   with self.assertRaises(AssertionError):L.history(u,h,'released')
 def test_chain(self):
  x={'anchor_sha256':L.ANCHOR,'checkpoint_sha256':L.INITIAL_CP,'authority_sha256':L.AUTH,'events':0,'consumed':9}
  y=dict(x,events=2,consumed=10,lease_successor_sha256='exact')
  with patch.object(L.old,'checkpoint_comments',return_value=[x,y]):self.assertEqual(L.checkpoints({},'exact'),y)
  for bad in (dict(y,events=4),dict(y,lease_successor_sha256='forged'),dict(y,anchor_sha256='wrong')):
   with patch.object(L.old,'checkpoint_comments',return_value=[x,bad]):
    with self.assertRaises(AssertionError):L.checkpoints({},'exact')
 def test_actual_fixture(self):
  x=json.loads((D/'actual-fixture.json').read_text());self.assertTrue(x['all_four_locks_held']);self.assertEqual(x['gpu_used_mib']+x['model_configurations']+x['model_subprocesses'],0)
  lines=(D/'actual-lease-receipts.ndjson').read_text().splitlines()
  with self.assertRaises(json.JSONDecodeError):json.loads(lines[0])
  self.assertEqual(json.loads(lines[1])['rc'],1)
  r=json.loads(lines[3]);self.assertEqual(r['rc'],0);self.assertTrue(r['tree_terminated'])
