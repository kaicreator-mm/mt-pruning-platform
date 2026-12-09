"""Run real flock against isolated temporary files, not shared production locks."""
import pathlib as P, subprocess as S, tempfile, time, json, sys, fcntl, os
C=P.Path(sys.argv[1]).resolve()
# Source exact function bodies without executing the CLI dispatch.
body=C.read_text().split('case ${1:-status} in')[0]
def run_case(name,held_index,hold_seconds,wait_ms,stale=False,expected=0):
 with tempfile.TemporaryDirectory(prefix='r38-lock-fixture-') as d:
  p=P.Path(d); locks=[p/str(i) for i in range(4)]
  for f in locks:f.touch()
  if stale:(p/'state').write_text('retained evidence')
  h=None
  if held_index is not None:
   # Parent waits for explicit lock-ready handshake, then contender releases itself.
   h=S.Popen(['bash','-c','exec 9>"$1"; flock -x 9; echo ready; sleep "$2"','bash',str(locks[held_index]),str(hold_seconds)],stdout=S.PIPE,text=True)
   assert h.stdout.readline().strip()=='ready'
  harness=body+"""
LOCK=$1/0; MT_LOCKS=("$1/1" "$1/2"); AKG_LOCK=$1/3; STATE=$1/state
WAIT_MS=$2; HOLD_AKG=1
if acquire; then
 for f in "$LOCK" "${MT_LOCKS[@]}" "$AKG_LOCK"; do
   if flock -n "$f" true; then exit 99; fi
 done
 close_fds
else
 close_fds; exit 75
fi
"""
  start=time.monotonic()
  x=S.run(['bash','-s','--',d,str(wait_ms)],input=harness,text=True,capture_output=True,timeout=10)
  elapsed=time.monotonic()-start
  assert x.returncode==expected,(name,x.returncode,x.stderr)
  # Check all acquired-prefix locks released before the competing holder releases.
  for i,f in enumerate(locks):
   if i==held_index and h.poll() is None:continue
   with f.open('rb') as q:fcntl.flock(q,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if h is not None:h.wait(timeout=5)
  for f in locks:
   with f.open('rb') as q:fcntl.flock(q,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if stale:assert (p/'state').read_text()=='retained evidence'
  return dict(case=name,rc=x.returncode,wall_ms=round(elapsed*1000),all_locks_released=True,stale_preserved=stale)
cases=[run_case('transient_shared',0,.25,1000),run_case('persistent_shared',0,1,200,expected=75),run_case('third_lock_timeout',2,1,200,expected=75),run_case('stale_state',None,0,1000,True,75)]
assert cases[0]['wall_ms']>=200 and cases[1]['wall_ms']<700 and cases[2]['wall_ms']<700
print(json.dumps({'kind':'actual_isolated_linux_flock','cases':cases,'model_configurations':0,'shared_lock_changes':0},indent=2))
