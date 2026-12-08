"""One configuration per cooperative GPU lease, with a durable no-retry ledger.
This version is intentionally held by the prospective admission record."""
import pathlib as P,os,json,fcntl,sys,subprocess,time,shutil
from complete_repair_controller import sha,write,ordered,ledger_state
from repair_arm_runtime import environment,command,monitor,gate,gpu_mib,pin
from repair_single_bridge import evaluate
def read(p):return json.loads(p.read_text())
def append(p,x):
 with p.open('a') as f:f.write(json.dumps(x,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def admission(plan,contract,activation):
 # The activation file must be the exact future frozen integration receipt.
 # This proposed code cannot self-authorize even if an arbitrary activation JSON is provided.
 if contract.get('status')!='ACTIVE_EXACT_REVIEWED_EXECUTION_CONTRACT':
  raise RuntimeError('HOLD: prospective contract, no model dispatch')
 assert activation['status']=='ACTIVE_EXACT_REVIEWED_DELTA'
 assert activation['cap']==38 and activation['consumed_before']==9
 assert activation['bound_plan_sha256']==sha(plan) and activation['contract_sha256']==sha(contract['contract_path'])
 assert activation['independent_review'] and activation['owner_activation'] and activation['integration_sha'] and activation['claim']
 assert contract['launch_allowed'] is True and contract['candidate_changed'] is False
 assert activation['runtime_scripts']==contract['runtime_scripts']
 assert activation['causal_runner']==contract['causal_runner']
 assert activation['reviewed_execution_contract_sha256']==contract['reviewed_execution_contract_sha256']
def dispatch(R,plan_path,contract_path,activation_path,O):
 if not __debug__:raise RuntimeError('HOLD: assertions must be enabled')
 p=read(plan_path);c=read(contract_path);a=read(activation_path)
 # Require activation and contract to be explicitly bound; do not infer from user continuation.
 c['contract_path']=contract_path
 admission(plan_path,c,a)
 assert all(v['state']=='BOUND' for v in c['gates'].values())
 for name,h in a['runtime_scripts'].items():
  assert sha(P.Path(__file__).parent/name)==h
 assert a['causal_runner']['sha256']==c['causal_runner']['sha256']
 O.mkdir(mode=0o700,exist_ok=True)
 with (O/'controller.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  ledger=O/'ledger.ndjson';entries=[json.loads(s) for s in ledger.read_text().splitlines()] if ledger.exists() else []
  state=ledger_state(p,entries)
  # Verify every previous receipt before using it to admit the next configuration.
  for e in entries:
   path=O/e['config']/('launch-plan.json' if e['event']=='LAUNCH' else 'result.json')
   field='launch_plan_sha256' if e['event']=='LAUNCH' else 'result_sha256'
   assert sha(path)==e[field]
   if e['event']=='RESULT':
    r=read(path);assert r['status']==e['verdict'] and r['config']==e['config']
   else:assert read(path)['activation_sha256']==sha(activation_path)
  if state['hold'] or state['next'] is None:return state
  cfg=next(x for x in ordered(p) if x['id']==state['next'])
  # All prelaunch checks before recording configuration consumption.
  assert gpu_mib()==0
  assert shutil.disk_usage(O).free>=12*(1<<30)+4*(1<<30)
  out=O/cfg['id'];assert not out.exists();out.mkdir(mode=0o700)
  env=environment(R,cfg,out);argv=command(R,cfg,out,a['causal_runner'])
  panel=read(pin(R,cfg['panel']))
  write(out/'launch-plan.json',{'config':cfg,'argv':argv,'runtime_env':{k:v for k,v in env.items() if k.startswith(('MT_R','CUDA_VISIBLE','LLAMA_EXPERT','R38_T01_','LD_LIBRARY_PATH'))},'activation_sha256':sha(activation_path)})
  # Every attempted model subprocess is counted, including Popen failure.
  rec={'event':'LAUNCH','config':cfg['id'],'cumulative_consumed':state['consumed']+1,'launch_plan_sha256':sha(out/'launch-plan.json')}
  ledger_state(p,entries+[rec]);append(ledger,rec)
  result={'status':'HOLD','config':cfg['id'],'cumulative_consumed':rec['cumulative_consumed']}
  try:
   with (out/'run.log').open('x') as f:
    proc=subprocess.Popen(argv,env=env,stdout=f,stderr=subprocess.STDOUT)
    result['resource']=monitor(proc)
   result.update(gate(R,cfg,out,O,panel))
   if cfg['observer']=='local_callback':
    direct=read(O/('direct_repaired__'+cfg['arm'])/'result.json')
    assert direct['status']=='PASS_CONFIG'
    ev=evaluate(R,cfg['module'],cfg['mode'],out,out/'local-evaluation',out/'outputs',direct['hashes'])
    result['local_evaluation_sha256']=sha(out/'local-evaluation/bridge-evaluation.json')
    assert ev['local_bridge_pass']
   result['status']='PASS_CONFIG'
  except Exception as ex:result['error']=repr(ex)
  finally:
   write(out/'result.json',result)
   append(ledger,{'event':'RESULT','config':cfg['id'],'verdict':result['status'],'result_sha256':sha(out/'result.json')})
  return result
if __name__=='__main__':
 print(json.dumps(dispatch(*map(P.Path,sys.argv[1:6])),indent=2))
