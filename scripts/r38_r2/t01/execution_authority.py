"""Source-host admission for the one canonical T01 execution. No self-activation."""
import pathlib as P,json,hashlib,os,fcntl,datetime,subprocess,sys,re
from complete_repair_controller import sha,write,ledger_state,ordered
PROJECT='mt-pruning-platform'
ROOT=P.Path('/home/cc/.cache/mt-pruning')
CONTROL=ROOT/'r38-r2-t01-repair-execution-authority-v1'
RESULT=ROOT/'r38-r2-t01-repair-execution-v1'
LEASE=P.Path('/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh')
LEASE_SHA='29b3efbdc9f751963686f5d7abac112fc20803973fc6f3bdd0aa703a6fe84ad8'
SHARED=P.Path('/home/cc/.cache/v100-shared-lease')
PLAN_SHA='180bb06ce2096812645103bbec32a584deadc2ba5cb7c14ab6012c123456a752'
CANDIDATE='d2f1180b66ee1ee0a1c8e9cf7e84f36a6f272ea2'
CANDIDATE_LIB='da15680a276a280fe2d090f1b8165d90a56fa842756984127a13250c4161a8e9'
GATES={'direct_full_vocab','same_arm_observer_parity','route_scope','local_bridge','logical_kv_causal','off_visit_lookup','resource','exact_activation'}
SCRIPTS={'complete_repair_controller.py','compare_route_audit.py','repair_direct_gates.py','repair_arm_runtime.py','repair_single_bridge.py','dispatch_repaired_arm.py','execution_authority.py','trusted_repair_launch.py','observation_coverage.py'}
def read(p):return json.loads(p.read_text())
def sync_dir(p):
 fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)
def atomic(p,x):
 write(p,x);sync_dir(p.parent)
def digest_bytes(b):return hashlib.sha256(b).hexdigest()
def pin(R,x):
 p=R/x['path'];assert p.is_file() and p.stat().st_size==x['bytes'] and sha(p)==x['sha256'],str(p);return p
def proposal_check(plan,proposal):
 p=read(plan);c=read(proposal)
 assert sha(plan)==PLAN_SHA==c['bound_plan_sha256']
 assert c['status']=='FROZEN_PROPOSED_EXECUTION_CONTRACT_NOT_ACTIVE' and c['launch_allowed'] is False
 assert c['candidate_head']==p['candidate_head']==CANDIDATE and c['candidate_changed'] is False
 assert c['cap_current']==17 and c['consumed_before']==p['consumed']==9 and c['proposed_cap']==p['proposed_cap']==38 and c['additional_configurations']==29
 assert set(c['gates'])==GATES and all(v['state']=='BOUND' for k,v in c['gates'].items() if k!='exact_activation')
 assert c['gates']['exact_activation']['state']=='PENDING_REVIEW_AND_OWNER_ACTIVATION'
 assert set(c['runtime_scripts'])==SCRIPTS and set(c['causal_runner'])=={'path','sha256','bytes'}
 assert c['lease_script_sha256']==LEASE_SHA
 assert c['canonical_result_root']==str(RESULT) and c['canonical_control_root']==str(CONTROL)
 assert len(ordered(p))==29
 for x in p['configs']:
  assert (x['base']=='candidate')==(x['allocator']['sha256']==CANDIDATE_LIB)
  assert x['base']==('original' if x['id'].startswith('route_old__') else 'candidate')
 return p,c
def verified_handoff(plan,proposal,h):
 p,c=proposal_check(plan,proposal)
 assert set(h)=={'status','repository','review_id','owner_id','review_head','review_tree','integration','jit','claim_id','claim_generation','request_id','proposal_sha256','bound_plan_sha256','runtime_scripts','causal_runner','root','control','activation_manifest_sha256'}
 assert h['status']=='CANONICAL_GITHUB_AUTHORITY_VERIFIED' and h['repository']=='kaicreator-mm/mt-pruning-platform'
 assert all(type(h[k]) is int and h[k]>0 for k in ('review_id','owner_id','claim_id','request_id')) and h['claim_generation']==3
 assert all(re.fullmatch(r'[0-9a-f]{40}',h[k]) for k in ('review_head','review_tree','integration','jit'))
 assert re.fullmatch(r'[0-9a-f]{64}',h['activation_manifest_sha256'])
 assert h['proposal_sha256']==sha(proposal) and h['bound_plan_sha256']==PLAN_SHA
 assert h['runtime_scripts']==c['runtime_scripts'] and h['causal_runner']==c['causal_runner']
 assert h['root']==str(RESULT) and h['control']==str(CONTROL)
 return p,c
def identity(path):
 s=path.stat();return [s.st_dev,s.st_ino]
def init_canonical(control,result,handoff,plan,proposal):
 # Called exactly once by the trusted controller after live GitHub activation/claim verification.
 # Never called by dispatch. Existing root or control => refuse, including partial initialization.
 p,c=verified_handoff(plan,proposal,handoff)
 assert control==CONTROL and result==RESULT
 control.mkdir(mode=0o700);result.mkdir(mode=0o700)
 atomic(control/'authority.json',handoff)
 for n in ('lock','ledger.ndjson'):
  with (control/n).open('xb') as f:f.flush();os.fsync(f.fileno())
 sync_dir(control)
 anchor={'authority_sha256':sha(control/'authority.json'),'control_inode':identity(control),'result_inode':identity(result),'ledger_inode':identity(control/'ledger.ndjson'),'lock_inode':identity(control/'lock'),'initial_consumed':9}
 atomic(control/'anchor.json',anchor)
 atomic(control/'checkpoint.json',{'anchor_sha256':sha(control/'anchor.json'),'ledger_sha256':sha(control/'ledger.ndjson'),'events':0,'consumed':9})
 return {'anchor_sha256':sha(control/'anchor.json'),'authority_sha256':anchor['authority_sha256']}
def state_at(control,result,plan,anchor_sha):
 # No mkdir or empty-ledger fallback here. Anchor is committed to GitHub once.
 anchor=read(control/'anchor.json');assert sha(control/'anchor.json')==anchor_sha
 assert sha(control/'authority.json')==anchor['authority_sha256']
 for n,path in [('control',control),('result',result),('ledger',control/'ledger.ndjson'),('lock',control/'lock')]:
  assert identity(path)==anchor[n+'_inode'],('changed canonical identity',n)
 cp=read(control/'checkpoint.json');assert cp['anchor_sha256']==anchor_sha
 l=control/'ledger.ndjson';assert sha(l)==cp['ledger_sha256']
 entries=[json.loads(s) for s in l.read_text().splitlines()]
 state=ledger_state(plan,entries)
 assert len(entries)==cp['events'] and state['consumed']==cp['consumed']
 assert set(x.name for x in result.iterdir())==set(state['launched']), 'orphan/missing arm directory'
 return entries,state
def event(control,plan,entries,e,anchor_sha):
 # fsync append first, then atomic checkpoint. A crash between them is HOLD, never reset.
 next_entries=entries+[e];state=ledger_state(plan,next_entries)
 l=control/'ledger.ndjson'
 with l.open('a') as f:f.write(json.dumps(e,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
 atomic(control/'checkpoint.json',{'anchor_sha256':anchor_sha,'ledger_sha256':sha(l),'events':len(next_entries),'consumed':state['consumed']})
 entries.append(e)
 return state
def artifact_manifest(out):
 files={}
 for p in out.rglob('*'):
  if p.is_file() and not p.is_symlink() and p!=out/'result.json':
   files[str(p.relative_to(out))]=sha(p)
 # Raw arrays, log, local gather and generated evaluator inputs included.
 return files
def verify_artifacts(out,r):
 assert r['status']=='PASS_CONFIG' and r['artifact_sha256']
 assert artifact_manifest(out)==r['artifact_sha256']
 for n,h in r['hashes'].items():assert sha(out/'outputs'/n)==h
 assert sha(out/'run.log')==r['run_log_sha256']
def lease_check(unit,holder):
 assert sha(LEASE)==LEASE_SHA
 l=read(SHARED/'lease.json')
 assert l['format']=='v100-shared-lease/1' and l['project']==PROJECT and l['kind']=='gpu'
 assert l['unit']==unit and l['holder']==l['batch']==holder and l['max_minutes']==15
 assert set(l['locks_held'])=={'shared','mt-pipeline','mt-batch','akg-manual-full'}
 assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime.fromisoformat(l['deadline_utc'].replace('Z','+00:00'))
 cmd=['systemctl','--user','show',unit+'.service','-p','ControlGroup','-p','ActiveState','-p','SubState','-p','KillMode']
 fields=dict(s.split('=',1) for s in subprocess.check_output(cmd,text=True).splitlines())
 assert fields['ActiveState']=='active' and fields['SubState']=='running' and fields['KillMode']=='control-group'
 cg=P.Path('/proc/self/cgroup').read_text().splitlines();assert any(x.split(':',2)[-1]==fields['ControlGroup'] for x in cg)
 for p in [SHARED/'lease.lock',ROOT/'r23-admissions/pipeline.lock',ROOT/'r23-admissions/batch.lock',P.Path('/home/cc/audio-kg-full-two-r10/manual-full.lock')]:
  with p.open('rb') as f:
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   raise RuntimeError('required lease lock not held '+str(p))
 return l
def verify_reference_assets(R,c):
 for r in c['reference_assets']:pin(R,r)
