import pathlib as P,sys,json,hashlib,os,subprocess
sys.path.append('/home/cc/.cache/mt-pruning/r38-r2-t01-complete-witness-v1')
from lease_successor import lease_check,history
u='lease-r38-r2-t01-lease-successor-guard-fixture-v1';h=u.removeprefix('lease-')
l=lease_check(u,h)
assert subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip()=='0'
with P.Path('exact-guard-result.json').open('x') as f:json.dump({'status':'ACTUAL_SUCCESSOR_LEASE_GUARD_PASS_NONMODEL','lease':l,'model_configurations':0,'successor_source_sha256':hashlib.sha256(P.Path('lease_successor.py').read_bytes()).hexdigest()},f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
