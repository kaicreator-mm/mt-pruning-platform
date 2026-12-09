"""T01-only additive maintenance authority; preserve immutable gen3 genesis."""
import pathlib as P,json,datetime,fcntl,subprocess,hashlib,re,sys
from execution_authority import ROOT,CONTROL,RESULT,SHARED,sha,read,state_at,LEASE,LEASE_SHA,PLAN_SHA
import trusted_repair_launch as old
BRANCH='research/r38-r2-t01-lease-json-delta-v1'
DIR='docs/research/r38-r2/t01/lease-json-prelaunch-delta'
S2=ROOT/'r38-r2-t01-lease-successor-v1'
CAND=ROOT/'r38-r2-t01-lease-json-candidate-v1/candidate.sh'
CAND_SHA='94d860a07defdbc509018b231def86be58ec115deacfda0503ec7d4bf59442e3'
ANCHOR='e668cc882e57247c48ced0a384a7e10cd8932a8515b4df77f3da94efa680d774'
INITIAL_CP='121caf1fdbf1f745ffac6e6172cc3ad7a1b92dfe6307fdfc1a3b4c54bc7075e0'
AUTH='84bdf865a1ab5e14053d8f9fff5f3be96e2895d0e6ea0f6fc86be84d2c577ee0'
ORIGINAL_CLAIM=7535430736
INITIAL_ID=7535719480
SCRIPTS={'lease_successor.py','dispatch_lease_successor.py','launch_lease_successor.py'}
def units(consumed):
 assert 9<=consumed<38
 h=f'r38-r2-t01-repair-g3-{consumed+1:02d}-s1'
 return 'lease-'+h,h
def verify(tmp,h):
 # old.verify(tmp) must already have completed on this same host. No replacement
 # of original activation or JIT refs; successor exists only on maintenance branch.
 assert sha(tmp/'verified-handoff.json')==AUTH and h['claim_id']==ORIGINAL_CLAIM
 assert h['integration']=='3ab1c63835d50aa8801a02594c1e177fcdd67433' and h['jit']=='f1d47d6470622c53937c64fd11bccef16179c139'
 rev=old.ref(BRANCH)
 a=old.json_at(DIR+'/active-lease-successor.json',rev)
 assert a['status']=='ACTIVE_T01_LEASE_SERIALIZATION_SUCCESSOR' and a['claim_id']==ORIGINAL_CLAIM
 head,tree=a['review_head'],a['review_tree']
 assert old.gh(f'repos/{old.REPO}/git/commits/{head}')['tree']['sha']==tree
 prop=tmp/'lease-successor.json';prop.write_bytes(old.content(DIR+'/lease-successor.json',head))
 assert old.content(DIR+'/lease-successor.json',rev)==prop.read_bytes()
 p=read(prop);ph=sha(prop)
 assert a['proposal_sha256']==ph and p['status']=='PROPOSED_T01_LEASE_SUCCESSOR_NOT_ACTIVE'
 assert p['anchor_sha256']==ANCHOR and p['initial_checkpoint_sha256']==INITIAL_CP and p['authority_sha256']==AUTH and p['initial_checkpoint_comment']==INITIAL_ID
 assert p['original_claim']==ORIGINAL_CLAIM and p['consumed_before']==9 and p['cap']==38 and p['bound_plan_sha256']==PLAN_SHA
 assert p['old_lease_sha256']==LEASE_SHA and p['candidate_lease_sha256']==CAND_SHA and p['candidate_path']==str(CAND)
 assert set(p['runtime_scripts'])==SCRIPTS
 rv=old.comment(a['review_id'],30);r=old.fields(rv['body'])
 assert r['OUTPUT_LABEL']=='MT_PRUNING_R38_R2_T01_LEASE_SERIALIZATION_SUCCESSOR_INDEPENDENT_ACCEPTANCE'
 assert r['VERDICT']=='ACCEPT_SCOPED' and all(r[k]=='0' for k in ('P0','P1','P2'))
 assert r['EXACT_HEAD']==head and r['EXACT_TREE']==tree and r['SUCCESSOR_SHA256']==ph
 own=old.comment(a['owner_id'],30);o=old.fields(own['body'])
 assert own['id']>rv['id'] and own['user']['login']==old.REPO.split('/')[0]
 assert o=={'OUTPUT_LABEL':'MT_PRUNING_R38_R2_T01_LEASE_SUCCESSOR_OWNER_ACTIVATION','OWNER_SCOPE':'ACTIVATE_LEASE_SERIALIZATION_ONLY','REVIEW_ID':str(rv['id']),'EXACT_HEAD':head,'EXACT_TREE':tree,'SUCCESSOR_SHA256':ph,'ANCHOR_SHA256':ANCHOR,'CLAIM_ID':str(ORIGINAL_CLAIM),'CAP':'38'}
 for n,d in p['runtime_scripts'].items():
  path='scripts/r38_r2/t01/'+n;q=tmp/n;q.write_bytes(old.content(path,head))
  assert sha(q)==d and old.content(path,rev)==q.read_bytes()
 for n,d in p['evidence_sha256'].items():assert hashlib.sha256(old.content(DIR+'/'+n,head)).hexdigest()==d
 # Bind actual initial external checkpoint identity, not a new genesis.
 initial=old.comment(INITIAL_ID,96)
 assert initial['body'].startswith('MT_PRUNING_R38_R2_T01_CANONICAL_EXECUTION_CHECKPOINT\n')
 x=json.loads(initial['body'].split('\n',1)[1])
 assert x['anchor_sha256']==ANCHOR and x['checkpoint_sha256']==INITIAL_CP and x['authority_sha256']==AUTH and x['events']==0 and x['consumed']==9 and x['claim_id']==ORIGINAL_CLAIM
 return p,ph
def checkpoints(h,ph):
 cs=old.checkpoint_comments(h)
 assert cs and cs[0]['anchor_sha256']==ANCHOR and cs[0]['checkpoint_sha256']==INITIAL_CP and cs[0]['authority_sha256']==AUTH and cs[0]['events']==0 and cs[0]['consumed']==9
 assert all(x['anchor_sha256']==ANCHOR and x['authority_sha256']==AUTH for x in cs)
 assert all(b['events']==a['events']+2 and b['consumed']==a['consumed']+1 and b['lease_successor_sha256']==ph for a,b in zip(cs,cs[1:]))
 return cs[-1]
def history(unit,holder,mode):
 rows=[]
 for line in (SHARED/'history.ndjson').read_text().splitlines():
  if ('"unit":"'+unit+'"' in line or '"holder":"'+holder+'"' in line):
   rows.append(json.loads(line)) # only our exact unique identity; historical malformed rows untouched
 if mode=='unused':assert not rows
 elif mode=='active':
  assert len(rows)==1 and rows[0]['event']=='acquire' and rows[0]['unit']==unit and rows[0]['holder']==holder
 elif mode=='released':
  assert len(rows)==2 and [x['event'] for x in rows]==['acquire','release']
  assert all(x['unit']==unit and x['holder']==holder for x in rows)
  assert rows[1]['rc']==0 and rows[1]['tree_terminated'] is True
  return rows[1]
 else:raise ValueError(mode)
def pin_local(p,ph):
 assert sha(S2/'lease-successor.json')==ph
 assert all(sha(S2/n)==h for n,h in p['runtime_scripts'].items())
 assert sha(CAND)==CAND_SHA and sha(LEASE)==LEASE_SHA
 assert sha(CONTROL/'authority.json')==AUTH and sha(CONTROL/'anchor.json')==ANCHOR
 # Preserve and revalidate the original failed prelaunch receipt verbatim.
 raw=[l for l in (SHARED/'history.ndjson').read_bytes().splitlines() if b'"unit":"lease-r38-r2-t01-repair-g3-10"' in l]
 assert [hashlib.sha256(l).hexdigest() for l in raw]==p['old_prelaunch_receipt_line_sha256']
 failed=json.loads(raw[1]);assert failed['rc']==1 and failed['tree_terminated'] is True

def lease_check(unit,holder):
 assert sha(CAND)==CAND_SHA and sha(LEASE)==LEASE_SHA
 history(unit,holder,'active')
 l=read(SHARED/'lease.json')
 assert l['format']=='v100-shared-lease/1' and l['project']=='mt-pruning-platform' and l['kind']=='gpu'
 assert l['unit']==unit and l['holder']==l['batch']==holder and l['max_minutes']==15
 assert set(l['locks_held'])=={'shared','mt-pipeline','mt-batch','akg-manual-full'}
 assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime.fromisoformat(l['deadline_utc'].replace('Z','+00:00'))
 cmd=['systemctl','--user','show',unit+'.service','-p','ControlGroup','-p','ActiveState','-p','SubState','-p','KillMode']
 fields=dict(s.split('=',1) for s in subprocess.check_output(cmd,text=True).splitlines())
 assert fields['ActiveState']=='active' and fields['SubState']=='running' and fields['KillMode']=='control-group'
 cg=P.Path('/proc/self/cgroup').read_text().splitlines();assert any(x.split(':',2)[-1]==fields['ControlGroup'] for x in cg)
 for p in [SHARED/'lease.lock',ROOT/'r23-admissions/pipeline.lock',ROOT/'r23-admissions/batch.lock',P.Path('/home/cc/audio-kg-full-two-r10/manual-full.lock')]:
  with p.open('rb') as f:
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   raise RuntimeError('required lease lock not held '+str(p))
 return l
