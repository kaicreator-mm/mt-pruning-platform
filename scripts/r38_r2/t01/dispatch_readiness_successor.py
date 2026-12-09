"""Source-host successor: exact previously reviewed model/gate body, new lease producer only."""
import pathlib as P,sys,os,json,fcntl,tempfile,shutil,subprocess
# Source host successor directory is separate from immutable genesis runtime.
oldstage=P.Path('/home/cc/.cache/mt-pruning/r38-r2-t01-complete-witness-v1')
if oldstage.is_dir():sys.path.append(str(oldstage))
from dispatch_repaired_arm import context,status,prior_check
from execution_authority import ROOT,CONTROL,RESULT,read,atomic,state_at,event,artifact_manifest,verify_reference_assets,sync_dir,sha,ordered
from repair_arm_runtime import environment,command,monitor,gate,gpu_mib,pin
from repair_single_bridge import evaluate
from observation_coverage import coverage,off_route,lookup_coverage
from compare_route_audit import parse
from readiness_successor import *
def live(h,anchor,checkpoint):
 with tempfile.TemporaryDirectory(prefix='t01-successor-source-') as q:
  tmp=P.Path(q);assert old.verify(tmp)==h
  p,ph=verify(tmp,h);pin_local(p,ph,tmp)
  cp=checkpoints(h,ph);assert cp['anchor_sha256']==anchor and cp['checkpoint_sha256']==checkpoint
 return ph
def run(anchor,checkpoint,unit,holder):
 plan,proposal,h=context()
 with (CONTROL/'lock').open('rb') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  entries,s=state_at(CONTROL,RESULT,plan,anchor)
  assert sha(CONTROL/'checkpoint.json')==checkpoint
  prior_check(entries,h)
  if s['hold'] or s['next'] is None:raise RuntimeError('HOLD: no next configuration')
  assert (unit,holder)==units(s["consumed"])
  lease=lease_check(unit,holder)
  ph=live(h,anchor,checkpoint)
  cfg=next(x for x in ordered(plan) if x['id']==s['next'])
  assert gpu_mib()==0 and shutil.disk_usage(RESULT).free>=16*(1<<30)
  out=RESULT/cfg['id'];assert not out.exists()
  env=environment(ROOT,cfg,out);argv=command(ROOT,cfg,out,proposal['causal_runner']);panel=read(pin(ROOT,cfg['panel']))
  # Check all evidence dependencies before any model attempt, again under actual lease.
  verify_reference_assets(ROOT,proposal)
  lease_check(unit,holder)
  out.mkdir(mode=0o700);sync_dir(RESULT)
  atomic(out/'launch-plan.json',{'config':cfg,'argv':argv,'runtime_env':{k:v for k,v in env.items() if k.startswith(('MT_R','CUDA_VISIBLE','LLAMA_EXPERT','R38_T01_','LD_LIBRARY_PATH'))},'authority_sha256':sha(CONTROL/'authority.json'),'lease':lease,'lease_successor_sha256':ph})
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
 if not __debug__:raise RuntimeError('assertions required')
 mode=sys.argv[1];plan,proposal,h=context()
 if mode=='unused':
  assert len(sys.argv)==4
  unit,holder=sys.argv[2:];attempt(unit,holder,'unused');print('UNUSED');return
 if mode=='run':
  assert len(sys.argv)==6
  x=run(*sys.argv[2:])
 elif mode=='release':
  assert len(sys.argv)==5
  unit,holder,anchor=sys.argv[2:]
  x=status(anchor,plan);assert (unit,holder)==units(x['consumed']-1)
  x['lease_release']=L.history(unit,holder,'released')
  x['prelease_attempt_sha256'],x['readiness_sha256']=attempt(unit,holder,'released')
  assert subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip()=='0'
  assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
  x['lease_successor_sha256']=sha(STAGE4/'readiness-successor.json')
 else:raise ValueError('No initialize or alternate root allowed')
 print(json.dumps(x,indent=2))
if __name__=='__main__':main()
