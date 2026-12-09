"""One foreground non-model fixture using the candidate and real shared locks."""
import pathlib as P,json,hashlib,fcntl,os,datetime,subprocess,sys,shutil
R=P.Path('/home/cc/.cache/mt-pruning')
S=P.Path('/home/cc/.cache/v100-shared-lease')
D=R/'r38-r2-t01-lease-json-candidate-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(D/'candidate.sh')=='94d860a07defdbc509018b231def86be58ec115deacfda0503ec7d4bf59442e3'
assert sha(P.Path('/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh'))=='29b3efbdc9f751963686f5d7abac112fc20803973fc6f3bdd0aa703a6fe84ad8'
holder='r38-r2-t01-lease-json-fixture-v1';unit='lease-'+holder
raw=(S/'lease.json').read_bytes();l=json.loads(raw)
assert l['format']=='v100-shared-lease/1' and l['project']=='mt-pruning-platform' and l['kind']=='gpu'
assert l['unit']==unit and l['holder']==l['batch']==holder and l['max_minutes']==15
assert set(l['locks_held'])=={'shared','mt-pipeline','mt-batch','akg-manual-full'}
assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime.fromisoformat(l['deadline_utc'].replace('Z','+00:00'))
fields=dict(s.split('=',1) for s in subprocess.check_output(['systemctl','--user','show',unit+'.service','-p','ControlGroup','-p','ActiveState','-p','SubState','-p','KillMode','-p','MainPID'],text=True).splitlines())
assert fields['ActiveState']=='active' and fields['SubState']=='running' and fields['KillMode']=='control-group'
assert int(fields['MainPID'])==os.getpid()
assert any(s.split(':',2)[-1]==fields['ControlGroup'] for s in P.Path('/proc/self/cgroup').read_text().splitlines())
for p in [S/'lease.lock',R/'r23-admissions/pipeline.lock',R/'r23-admissions/batch.lock',P.Path('/home/cc/audio-kg-full-two-r10/manual-full.lock')]:
 with p.open('rb') as f:
  try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:continue
  raise RuntimeError('required lock not held '+str(p))
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip()
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
assert gpu=='0' and not apps and shutil.disk_usage(R).free>=16*(1<<30)
mem=dict(s.split(':',1) for s in P.Path('/proc/meminfo').read_text().splitlines())
cg=P.Path('/sys/fs/cgroup'+fields['ControlGroup']+'/cgroup.procs')
assert cg.read_text().split()==[str(os.getpid())]
x={'status':'ACTUAL_NONMODEL_LEASE_FIXTURE_PASS','lease':l,'lease_json_sha256':hashlib.sha256(raw).hexdigest(),'cgroup':fields,'all_four_locks_held':True,'gpu_used_mib':int(gpu),'gpu_compute_apps':0,'free_disk_bytes':shutil.disk_usage(R).free,'memory_available_kib':int(mem['MemAvailable'].split()[0]),'model_configurations':0,'model_subprocesses':0}
with (D/'actual-fixture.json').open('x') as f:json.dump(x,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
print(json.dumps(x),flush=True)
