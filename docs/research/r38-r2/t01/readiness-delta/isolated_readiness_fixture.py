import pathlib as P, subprocess as S,tempfile,json,fcntl,sys
c=P.Path(sys.argv[1]);body=c.read_text().split('case ${1:-status} in')[0]
def case(mode):
 with tempfile.TemporaryDirectory(prefix='r38-ready-fixture-') as d:
  p=P.Path(d);(p/'attempts').mkdir();(p/'readiness').mkdir()
  locks=[p/n for n in ('lock','pipeline','batch','akg')]
  for f in locks:f.touch()
  (p/'history').touch()
  if mode=='residual':(p/'state').write_text('preserve')
  probe=p/'probe.py'
  probe.write_text('import sys,json\nmode='+repr(mode)+'\nready=not (mode=="pre" or (mode=="post" and sys.argv[1]=="once"))\nprint(json.dumps(dict(ready=ready,load1=1 if ready else 6.1)))\nsys.exit(0 if ready else 76)\n')
  # Change only isolation paths, selectors and shortened fixture lock deadline.
  s=body.replace('$LEASE_DIR == /home/cc/.cache/v100-shared-lease','$LEASE_DIR == "$FIXTURE_ROOT"')
  s=s.replace('WAIT_MS=30000','WAIT_MS=200')
  # For READY case stop exactly before reservation; no fake systemd/model run.
  cut=s.index('  mkdir -m700 "$ATTEMPT"')
  s=s[:cut]+'  echo READY_BEFORE_RESERVATION; exit 0\n}\n'
  harness=s+"""
FIXTURE_ROOT=$1; LEASE_DIR=$1; LOCK=$1/lock; STATE=$1/state; HISTORY=$1/history
MT_LOCKS=("$1/pipeline" "$1/batch"); AKG_LOCK=$1/akg; ATTEMPTS=$1/attempts; READINESS=$1/readiness; PROBE=$1/probe.py
run --holder r38-r2-t01-repair-g3-19-s3 --project mt-pruning-platform --batch r38-r2-t01-repair-g3-19-s3 --unit lease-r38-r2-t01-repair-g3-19-s3 --kind gpu --max-minutes 15 --hold-akg-lock -- /bin/false
"""
  # Probe output includes complete fields for positive observation.
  probe.write_text(probe.read_text().replace('load1=1 if ready else 6.1','load1=1 if ready else 6.1,gpu_used_mib=0,gpu_apps=0,mt_procs=0,free_bytes=20000000000'))
  holder=None
  if mode=='lock':
   holder=(p/'batch').open('rb');fcntl.flock(holder,fcntl.LOCK_EX|fcntl.LOCK_NB)
  x=S.run(['bash','-s','--',d],input=harness,text=True,capture_output=True,timeout=8)
  expected={'pre':76,'post':76,'lock':76,'residual':75,'ready':0}[mode]
  assert x.returncode==expected,(mode,x.returncode,x.stdout,x.stderr)
  assert not list((p/'attempts').iterdir()) and not (p/'history').read_text()
  logs=list((p/'readiness').iterdir());assert len(logs)==1
  for f in locks:
   if mode=='lock' and f==p/'batch':continue
   with f.open('rb') as q:fcntl.flock(q,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if holder:holder.close()
  if mode=='residual':assert (p/'state').read_text()=='preserve'
  return dict(mode=mode,rc=x.returncode,attempt_reserved=False,shared_history_unchanged=True,acquired_prefix_released=True,observation_rows=[json.loads(l) for l in logs[0].read_text().splitlines()])
print(json.dumps(dict(kind='isolated_actual_flock_mocked_resource_observations',cases=[case(k) for k in ('pre','post','lock','residual','ready')],model_configurations=0),indent=2))
