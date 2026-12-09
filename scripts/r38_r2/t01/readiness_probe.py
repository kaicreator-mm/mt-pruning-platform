"""Read-only resource observation; no flock, model, attempt reservation or writes."""
import json, time, subprocess, pathlib, re, sys
LOAD_MAX=6.0; MIN_FREE=12*(1<<30)
WAIT_SECONDS=300; INTERVAL=5
ROOT=pathlib.Path('/home/cc/.cache/v100-shared-lease')
PROC=re.compile(r'^/home/cc/\.cache/mt-pruning/|^/home/cc/miniconda3/envs/mt-pruning/bin/python .*(/home/cc/\.cache/mt-pruning/|/opt/mt-pruning/|r[0-9]+-)')
def classify(x):
 reasons=[]
 for k in ('gpu_used_mib','gpu_apps','mt_procs'):
  if type(x.get(k)) is not int or x[k]!=0:reasons.append(k)
 if x.get('mt_units')!=[]:reasons.append('mt_units')
 if type(x.get('free_bytes')) is not int or x['free_bytes']<MIN_FREE:reasons.append('free_bytes')
 if type(x.get('load1')) not in (int,float) or not 0<=x['load1']<LOAD_MAX:reasons.append('load1')
 if x.get('errors')!=[]:reasons.append('observation_error')
 return reasons
def observe(deadline):
 x={'time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'errors':[],'command_rc':{}}
 def call(key,argv,parse):
  try:
   remaining=deadline-time.monotonic()
   if remaining<=0:raise TimeoutError('deadline')
   p=subprocess.run(argv,text=True,capture_output=True,timeout=min(5,remaining))
   x['command_rc'][key]=p.returncode
   if p.returncode:raise ValueError('nonzero status')
   return parse(p.stdout)
  except (ValueError,OSError,TimeoutError,subprocess.TimeoutExpired) as e:
   x['errors'].append(key+':'+type(e).__name__);return None
 x['gpu_used_mib']=call('gpu_used_mib',['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],lambda s:int(s.strip()))
 x['gpu_apps']=call('gpu_apps',['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],lambda s:len([int(l.strip()) for l in s.splitlines() if l.strip()]))
 units=[]
 for kind,extra in [('system_units',[]),('user_units',['--user'])]:
  v=call(kind,['systemctl',*extra,'list-units','--state=activating,active','--no-legend','--plain'],lambda s:[l.split()[0] for l in s.splitlines() if l.split() and re.match(r'^r[0-9]+-',l.split()[0])])
  if v is not None:units.extend(v)
 x['mt_units']=sorted(set(units)) if all(x['command_rc'].get(k)==0 for k in ('system_units','user_units')) else None
 x['mt_procs']=call('mt_procs',['ps','-eo','args'],lambda s:sum(bool(PROC.search(l)) for l in s.splitlines()))
 x['load1']=call('load1',['cat','/proc/loadavg'],lambda s:float(s.split()[0]))
 x['free_bytes']=call('free_bytes',['df','-B1','--output=avail',str(ROOT)],lambda s:int(s.splitlines()[1].strip()))
 x['reasons']=classify(x);x['ready']=not x['reasons'];return x
def wait(observe_fn=observe,clock=time.monotonic,sleep=time.sleep,limit=WAIT_SECONDS,interval=INTERVAL,emit=lambda x:print(json.dumps(x,sort_keys=True),flush=True)):
 deadline=clock()+limit
 while clock()<deadline:
  x=observe_fn(deadline);emit(x)
  if x['ready'] and clock()<deadline:return 0
  remaining=deadline-clock()
  if remaining>0:sleep(min(interval,remaining))
 return 76
def main():
 assert len(sys.argv)==2
 if sys.argv[1]=='wait':return wait()
 if sys.argv[1]=='once':
  x=observe(time.monotonic()+30);print(json.dumps(x,sort_keys=True));return 0 if x['ready'] else 76
 raise ValueError('unsupported')
if __name__=='__main__':sys.exit(main())
