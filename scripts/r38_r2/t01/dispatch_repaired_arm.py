"""Canonical source-host runner. Only trusted_repair_launch.py may initialize/dispatch."""
import pathlib as P,os,json,fcntl,sys,subprocess,shutil,tempfile
from complete_repair_controller import sha,ordered,ledger_state
from repair_arm_runtime import environment,command,monitor,gate,gpu_mib,pin
from repair_single_bridge import evaluate
from execution_authority import (ROOT,CONTROL,RESULT,SHARED,SCRIPTS,read,atomic,verified_handoff,init_canonical,state_at,event,artifact_manifest,verify_artifacts,lease_check,verify_reference_assets,sync_dir)
from observation_coverage import coverage,off_route,lookup_coverage
from compare_route_audit import parse
STAGE=ROOT/'r38-r2-t01-complete-witness-v1'
def admission(plan,contract,activation):
 # Legacy interface explicitly disabled, including superficially "active" local JSON.
 raise RuntimeError('HOLD: caller-provided authority disabled; use canonical GitHub controller')
def context(initial=False):
 p=STAGE/'bound-plan.json';c=STAGE/'frozen-execution-contract.json'
 h=read(STAGE/'verified-handoff.json' if initial else CONTROL/'authority.json')
 plan,proposal=verified_handoff(p,c,h)
 for name,digest in proposal['runtime_scripts'].items():
  assert sha(STAGE/name)==digest
 verify_reference_assets(ROOT,proposal)
 pin(ROOT,proposal['causal_runner'])
 return plan,proposal,h
def live_authority(h,initial=False,anchor=None,checkpoint=None):
 # V100 has authenticated GitHub read access. Independently revalidate the
 # trusted jump handoff from canonical GitHub, never trust local JSON alone.
 from trusted_repair_launch import verify,checkpoint_comments
 with tempfile.TemporaryDirectory(prefix='t01-source-auth-') as q:
  assert verify(P.Path(q))==h
 cs=checkpoint_comments(h)
 if initial:assert not cs
 else:
  assert cs and cs[-1]['anchor_sha256']==anchor and cs[-1]['checkpoint_sha256']==checkpoint
def status(anchor,plan):
 entries,s=state_at(CONTROL,RESULT,plan,anchor)
 cp=read(CONTROL/'checkpoint.json')
 return dict(s,anchor_sha256=anchor,checkpoint_sha256=sha(CONTROL/'checkpoint.json'),authority_sha256=sha(CONTROL/'authority.json'),events=len(entries))
def prior_check(entries,h):
 for e in entries:
  path=RESULT/e['config']/('launch-plan.json' if e['event']=='LAUNCH' else 'result.json')
  field='launch_plan_sha256' if e['event']=='LAUNCH' else 'result_sha256'
  assert sha(path)==e[field]
  r=read(path)
  if e['event']=='RESULT':
   assert r['status']==e['verdict'] and r['config']==e['config']
   if r['status']=='PASS_CONFIG':verify_artifacts(path.parent,r)
  else:assert r['authority_sha256']==sha(CONTROL/'authority.json') and r['config']['id']==e['config']
def run(anchor,checkpoint,unit,holder):
 plan,proposal,h=context()
 with (CONTROL/'lock').open('rb') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  entries,s=state_at(CONTROL,RESULT,plan,anchor)
  assert sha(CONTROL/'checkpoint.json')==checkpoint
  prior_check(entries,h)
  if s['hold'] or s['next'] is None:raise RuntimeError('HOLD: no next configuration')
  assert unit==f'lease-r38-r2-t01-repair-g3-{s["consumed"]+1:02d}'
  assert holder==f'r38-r2-t01-repair-g3-{s["consumed"]+1:02d}'
  lease=lease_check(unit,holder)
  live_authority(h,anchor=anchor,checkpoint=checkpoint)
  cfg=next(x for x in ordered(plan) if x['id']==s['next'])
  assert gpu_mib()==0 and shutil.disk_usage(RESULT).free>=16*(1<<30)
  out=RESULT/cfg['id'];assert not out.exists()
  env=environment(ROOT,cfg,out);argv=command(ROOT,cfg,out,proposal['causal_runner']);panel=read(pin(ROOT,cfg['panel']))
  # Check all evidence dependencies before any model attempt, again under actual lease.
  verify_reference_assets(ROOT,proposal)
  lease_check(unit,holder)
  out.mkdir(mode=0o700);sync_dir(RESULT)
  atomic(out/'launch-plan.json',{'config':cfg,'argv':argv,'runtime_env':{k:v for k,v in env.items() if k.startswith(('MT_R','CUDA_VISIBLE','LLAMA_EXPERT','R38_T01_','LD_LIBRARY_PATH'))},'authority_sha256':sha(CONTROL/'authority.json'),'lease':lease})
  rec={'event':'LAUNCH','config':cfg['id'],'cumulative_consumed':s['consumed']+1,'launch_plan_sha256':sha(out/'launch-plan.json')}
  event(CONTROL,plan,entries,rec,anchor)
  result={'status':'HOLD','config':cfg['id'],'cumulative_consumed':rec['cumulative_consumed']}
  try:
   with (out/'run.log').open('x') as f:
    proc=subprocess.Popen(argv,env=env,stdout=f,stderr=subprocess.STDOUT)
    result['resource']=monitor(proc)
   prior_check(entries[:-1],h) # check raw comparator inputs again before paired evaluation
   verify_reference_assets(ROOT,proposal)
   result.update(gate(ROOT,cfg,out,RESULT,panel))
   if cfg['module']=='engram' and cfg['mode'] in ('zero','reject','trained'):
    with (out/'run.log').open() as f:
     result['native_lookup_coverage']=lookup_coverage(f,panel,cfg['full_context'],cfg['observer']=='none',cfg['mode']=='reject')
   if cfg['id'] in ('route_repaired__loop_off','route_repaired__engram_off'):
    # Repaired off vs repaired original, not only off vs its own historical arm.
    with (RESULT/'route_repaired__original/run.log').open() as a,(out/'run.log').open() as b:
     assert off_route(parse(a),parse(b))
    result['actual_off_route_equal_original']=True
   if cfg['observer']=='local_callback':
    direct=read(RESULT/('direct_repaired__'+cfg['arm'])/'result.json')
    assert direct['status']=='PASS_CONFIG'
    if cfg['module']=='engram':
     with (out/'run.log').open() as f:result['access_coverage']=coverage(f,panel,cfg['full_context'])
    ev=evaluate(ROOT,cfg['module'],cfg['mode'],out,out/'local-evaluation',out/'outputs',direct['hashes'])
    if cfg['module']=='engram':assert ev['arms'][cfg['mode']]['index_count']==result['access_coverage']['indices']
    result['local_evaluation_sha256']=sha(out/'local-evaluation/bridge-evaluation.json');assert ev['local_bridge_pass']
   result['run_log_sha256']=sha(out/'run.log')
   result['artifact_sha256']=artifact_manifest(out)
   for n in result['artifact_sha256']:
    with (out/n).open('rb') as f:os.fsync(f.fileno())
   for q in sorted((p for p in out.rglob('*') if p.is_dir() and not p.is_symlink()),key=lambda p:len(p.parts),reverse=True):sync_dir(q)
   sync_dir(out)
   result['status']='PASS_CONFIG'
  except Exception as ex:result['error']=repr(ex)
  finally:
   atomic(out/'result.json',result)
   event(CONTROL,plan,entries,{'event':'RESULT','config':cfg['id'],'verdict':result['status'],'result_sha256':sha(out/'result.json')},anchor)
  return result
def main():
 if not __debug__:raise RuntimeError('HOLD: assertions must be enabled')
 mode=sys.argv[1]
 if mode=='initialize':
  assert len(sys.argv)==2
  plan,proposal,h=context(True);live_authority(h,initial=True);a=init_canonical(CONTROL,RESULT,h,STAGE/'bound-plan.json',STAGE/'frozen-execution-contract.json')
  x=status(a['anchor_sha256'],plan)
 elif mode=='run':
  assert len(sys.argv)==6
  x=run(*sys.argv[2:])
 elif mode=='status':
  assert len(sys.argv)==3
  plan,_,_=context();x=status(sys.argv[2],plan)
 elif mode=='release':
  assert len(sys.argv)==5
  unit,holder,anchor=sys.argv[2:];plan,_,_=context()
  records=[]
  for line in (SHARED/'history.ndjson').read_text().splitlines():
   if '"event":"release"' in line and '"unit":"'+unit+'"' in line:records.append(json.loads(line))
  assert len(records)==1 and records[0]['holder']==holder and records[0]['rc']==0 and records[0]['tree_terminated'] is True
  x=status(anchor,plan);x['lease_release']=records[0]
 else:raise ValueError('unknown mode')
 print(json.dumps(x,indent=2))
if __name__=='__main__':main()
