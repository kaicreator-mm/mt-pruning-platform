"""Actual V100 user-unit nonmodel fixture; isolated paths and fixture-only unit selector.
All wait, resource, reservation, lease serialization and release code is exact."""
import pathlib as P,subprocess as S,tempfile,json,sys,os,uuid,fcntl,hashlib
c=P.Path(sys.argv[1]);body=c.read_text().split('case ${1:-status} in')[0]
with tempfile.TemporaryDirectory(prefix='r38-wait-unit-') as d:
 p=P.Path(d);locks=[p/n for n in ('shared.lock','pipeline.lock','batch.lock','akg.lock')]
 for f in locks:f.touch()
 (p/'history').touch();(p/'attempts').mkdir()
 unit='lease-r38-r2-t01-wait-fixture-'+uuid.uuid4().hex[:10];holder=unit[6:]
 # Only replace two production selectors, never dispatch production unit identities.
 body=body.replace('$LEASE_DIR == /home/cc/.cache/v100-shared-lease','$LEASE_DIR == "$FIXTURE_ROOT"')
 body=body.replace('^lease-r38-r2-t01-repair-g3-(1[6-9]|2[0-9]|3[0-8])-s2$','^lease-r38-r2-t01-wait-fixture-[a-f0-9]+$')
 assert body.count('$FIXTURE_ROOT')==1
 harness=body+"""
FIXTURE_ROOT=$1; LEASE_DIR=$1; LOCK=$1/shared.lock; STATE=$1/state; HISTORY=$1/history
MT_LOCKS=("$1/pipeline.lock" "$1/batch.lock"); AKG_LOCK=$1/akg.lock; ATTEMPTS=$1/attempts
unit_name=$2; shift 2
run --holder "${unit_name#lease-}" --project mt-pruning-platform --batch "${unit_name#lease-}" --unit "$unit_name" --kind gpu --max-minutes 15 --hold-akg-lock -- "$@"
"""
 child=p/'child.py';child.write_text("""import pathlib,fcntl,json,sys,subprocess
p=pathlib.Path(sys.argv[1]);l=json.loads((p/'state').read_text())
assert len(l['locks_held'])==4
for n in ('shared.lock','pipeline.lock','batch.lock','akg.lock'):
 with (p/n).open('rb') as f:
  try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:continue
  raise RuntimeError('lock missing')
assert subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip()=='0'
(p/'child-result.json').write_text(json.dumps({'all_four_locks_held':True,'actual_lease_json_valid':True,'gpu_used_mib':0,'model_configurations':0}))
""")
 h=S.Popen(['bash','-c','exec 9>"$1"; flock -x 9; echo ready; sleep .6','bash',str(locks[0])],stdout=S.PIPE,text=True)
 assert h.stdout.readline().strip()=='ready'
 argv=['bash','-s','--',d,unit,'/usr/bin/python3','-B',str(child),d]
 x=S.run(argv,input=harness,text=True,capture_output=True,timeout=45);h.wait(timeout=5)
 if x.returncode: print("FIXTURE_DIAGNOSTIC", [f.read_text() for f in (p/"attempts").glob("*/events.ndjson")],file=sys.stderr)
 assert x.returncode==0,(x.returncode,x.stdout,x.stderr)
 duplicate=S.run(argv,input=harness,text=True,capture_output=True,timeout=10);assert duplicate.returncode==75
 receipts=[json.loads(x) for x in (p/'history').read_text().splitlines()]
 events=[json.loads(x) for x in (p/'attempts'/unit/'events.ndjson').read_text().splitlines()]
 assert [x['event'] for x in receipts]==['acquire','release']
 assert receipts[-1]['rc']==0 and receipts[-1]['tree_terminated'] is True
 assert [x['event'] for x in events]==['PRELEASE_BEGIN','LOCKS_ACQUIRED','LEASE_TERMINAL']
 assert not (p/'state').exists()
 for f in locks:
  with f.open('rb') as q:fcntl.flock(q,fcntl.LOCK_EX|fcntl.LOCK_NB)
 print(json.dumps({'kind':'actual_v100_isolated_user_unit','candidate_sha256':hashlib.sha256(c.read_bytes()).hexdigest(),'rc':x.returncode,'duplicate_rc':duplicate.returncode,'child':json.loads((p/'child-result.json').read_text()),'receipts':receipts,'attempt_events':events,'all_locks_released':True,'production_locks_used':False},indent=2))
