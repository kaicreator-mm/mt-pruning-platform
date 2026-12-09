import pathlib as P,sys,json,hashlib,unittest,tempfile,copy,os
from unittest.mock import patch
R=P.Path(__file__).resolve().parents[3];D=R/'docs/research/r38-r2/t01/complete-witness-delta';S=R/'scripts/r38_r2/t01';sys.path.insert(0,str(S))
import execution_authority as A
from dispatch_repaired_arm import admission
from observation_coverage import coverage,off_route
from repair_arm_runtime import expected_batches
PLAN=json.loads((D/'bound-plan.json').read_text())
def reject(test,fn):
 with test.assertRaises((AssertionError,RuntimeError,FileNotFoundError,KeyError,ValueError)):fn()
class Targeted(unittest.TestCase):
 def test_authority(self):
  plan=D/'bound-plan.json';prop=D/'frozen-execution-contract.json'
  A.proposal_check(plan,prop)
  reject(self,lambda:admission(plan,{'status':'ACTIVE_EXACT_REVIEWED_EXECUTION_CONTRACT'},{}))
  with tempfile.TemporaryDirectory() as t:
   p=P.Path(t)/'plan';c=P.Path(t)/'contract';x=copy.deepcopy(PLAN)
   x['configs'][0]['allocator']=next(z['allocator'] for z in x['configs'] if z['base']=='original');p.write_text(json.dumps(x))
   reject(self,lambda:A.proposal_check(p,prop))
   for key in ('gates','runtime_scripts'):
    q=json.loads(prop.read_text());q[key]={};c.write_text(json.dumps(q));reject(self,lambda:A.proposal_check(plan,c))
   reject(self,lambda:A.verified_handoff(plan,prop,{'status':'CANONICAL_GITHUB_AUTHORITY_VERIFIED'}))
 def test_canonical_ledger(self):
  with tempfile.TemporaryDirectory() as t:
   C=P.Path(t)/'control';O=P.Path(t)/'result';C.mkdir();O.mkdir()
   for n in ('lock','ledger.ndjson','authority.json'):(C/n).touch()
   anchor={'authority_sha256':A.sha(C/'authority.json'),'control_inode':A.identity(C),'result_inode':A.identity(O),'ledger_inode':A.identity(C/'ledger.ndjson'),'lock_inode':A.identity(C/'lock'),'initial_consumed':9}
   A.atomic(C/'anchor.json',anchor);h=A.sha(C/'anchor.json')
   A.atomic(C/'checkpoint.json',{'anchor_sha256':h,'ledger_sha256':A.sha(C/'ledger.ndjson'),'events':0,'consumed':9})
   e,s=A.state_at(C,O,PLAN,h);a=s['next'];(O/a).mkdir()
   A.event(C,PLAN,e,{'event':'LAUNCH','config':a,'cumulative_consumed':10},h)
   self.assertTrue(A.state_at(C,O,PLAN,h)[1]['hold'])
   A.event(C,PLAN,e,{'event':'RESULT','config':a,'verdict':'HOLD'},h)
   self.assertTrue(A.state_at(C,O,PLAN,h)[1]['hold'])
   other=P.Path(t)/'other';other.mkdir();reject(self,lambda:A.state_at(C,other,PLAN,h))
   (C/'ledger.ndjson').write_text('');reject(self,lambda:A.state_at(C,O,PLAN,h))
 def test_raw_evidence(self):
  with tempfile.TemporaryDirectory() as t:
   p=P.Path(t);(p/'outputs').mkdir();f=p/'outputs/a.f32';f.write_bytes(b'a');log=p/'run.log';log.write_bytes(b'log')
   r={'status':'PASS_CONFIG','hashes':{'a.f32':A.sha(f)},'run_log_sha256':A.sha(log),'artifact_sha256':A.artifact_manifest(p)}
   A.verify_artifacts(p,r);f.write_bytes(b'b');reject(self,lambda:A.verify_artifacts(p,r));f.write_bytes(b'a');log.unlink();reject(self,lambda:A.verify_artifacts(p,r))
   f.write_bytes(b'a');log.write_bytes(b'log')
   rec={'path':'outputs/a.f32','sha256':A.sha(f),'bytes':1};A.verify_reference_assets(p,{'reference_assets':[rec]});f.write_bytes(b'b');reject(self,lambda:A.verify_reference_assets(p,{'reference_assets':[rec]}))
 def test_full_access_and_off(self):
  # Actual frozen lengths sum to (2617-16)/3 = 867. Synthetic schedules exercise full coverage.
  p={'rows':[{'tokens':216},{'tokens':217},{'tokens':217},{'tokens':217}]}
  lines=[]
  for i,s,pos,n in sorted(expected_batches(p,False)):
   lines.append(f'R38_BRIDGE_BATCH {i} {s} {pos} {n}')
   lines.extend(f'R38_BRIDGE_INDEX {j} -1 -1 -1 -1' for j in range(pos,pos+n))
  self.assertEqual(coverage(lines,p,False)['indices'],2617)
  reject(self,lambda:coverage(lines[33:],p,False))
  reject(self,lambda:coverage([],p,False))
  reject(self,lambda:off_route({},{}));reject(self,lambda:off_route({'a':1},{'a':2}));self.assertTrue(off_route({'a':1},{'a':1}))
 def test_no_current_lease(self):
  # No actual model launch, missing live state must fail before inspecting CUDA.
  with tempfile.TemporaryDirectory() as t:
   with patch.object(A,'SHARED',P.Path(t)),patch.object(A,'sha',return_value=A.LEASE_SHA):
    reject(self,lambda:A.lease_check('bad','bad'))
 def test_native_lookup_and_source_authority(self):
  from observation_coverage import lookup_coverage
  from dispatch_repaired_arm import live_authority
  p={'rows':[{'tokens':216},{'tokens':217},{'tokens':217},{'tokens':217}]}
  lines=[f'R38_ENGRAM_LOOKUP {pos} {n} 1' for _,s,pos,n in expected_batches(p,False)]
  self.assertEqual(lookup_coverage(lines,p,False)['lookup_batches'],len(lines))
  reject(self,lambda:lookup_coverage(lines[1:],p,False))
  reject(self,lambda:lookup_coverage(lines,p,False,reject=True))
  with patch('trusted_repair_launch.verify',return_value={'real':'authority'}):
   reject(self,lambda:live_authority({'fake':'authority'},initial=True))
