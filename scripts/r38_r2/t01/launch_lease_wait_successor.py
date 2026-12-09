"""Jump-host launcher for exact additive T01 lease maintenance; no initialize."""
import pathlib as P,sys,tempfile,json,subprocess as SP
from lease_wait_successor import *
def main(mode):
 if not __debug__:raise RuntimeError('assertions required')
 assert mode in ('verify','stage','run')
 with tempfile.TemporaryDirectory(prefix='t01-successor-') as q:
  tmp=P.Path(q);h=old.verify(tmp);p,ph=verify(tmp,h);last=checkpoints(h,ph)
  if mode=='verify':print(json.dumps({'successor_sha256':ph,'last':last}));return
  x=json.loads(old.remote(old.PYTHON,'-B',old.STAGE/'dispatch_repaired_arm.py','status',ANCHOR))
  for k in ('anchor_sha256','checkpoint_sha256','authority_sha256','consumed','events'):assert x[k]==last[k]
  assert not x['hold'] and x['next']
  assert old.remote('sha256sum',CAND).split()[0]==CAND_SHA
  if mode=='stage':
   # Create only a separate code staging directory, never canonical ledger/results.
   old.remote('mkdir','-m','700',S3)
   SP.run(['scp','-q','-P','22022',str(tmp/'lease-wait-successor.json'),*[str(tmp/n) for n in SCRIPTS],f'cc@localhost:{S3}/'],check=True)
   print('STAGED_NOT_LAUNCHED');return
  for n,d in p['runtime_scripts'].items():assert old.remote('sha256sum',S3/n).split()[0]==d
  assert old.remote('sha256sum',S3/'lease-wait-successor.json').split()[0]==ph
  assert old.remote('sha256sum',CAND).split()[0]==CAND_SHA and old.remote('sha256sum',L.LEASE).split()[0]==L.LEASE_SHA
  unit,holder=units(x['consumed'])
  assert old.remote(old.PYTHON,'-B',S3/'dispatch_lease_wait_successor.py','unused',unit,holder).strip()=='UNUSED'
  old.remote('/bin/bash',CAND,'run','--holder',holder,'--project','mt-pruning-platform','--batch',holder,'--unit',unit,'--kind','gpu','--max-minutes','15','--hold-akg-lock','--',old.PYTHON,'-B',S3/'dispatch_lease_wait_successor.py','run',ANCHOR,last['checkpoint_sha256'],unit,holder)
  receipt=json.loads(old.remote(old.PYTHON,'-B',S3/'dispatch_lease_wait_successor.py','release',unit,holder,ANCHOR))
  assert receipt['events']==last['events']+2 and receipt['consumed']==last['consumed']+1 and receipt['lease_successor_sha256']==ph
  old.post_checkpoint(dict(receipt,claim_id=h['claim_id'],proposal_sha256=h['proposal_sha256']))
  print(json.dumps(receipt,indent=2))
if __name__=='__main__':main(sys.argv[1])
