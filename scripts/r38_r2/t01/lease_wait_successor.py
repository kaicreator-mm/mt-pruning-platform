"""T01-only pre-acquisition recovery. Preserve all six accepted checkpoints."""
import pathlib as P, json, hashlib, subprocess, sys
sys.path.append('/home/cc/.cache/mt-pruning/r38-r2-t01-lease-successor-v1')
import lease_successor as L
from execution_authority import ROOT,CONTROL,RESULT,SHARED,sha,read,PLAN_SHA
old=L.old
BRANCH='research/r38-r2-t01-lease-wait-v1'
DIR='docs/research/r38-r2/t01/lease-wait-delta'
S3=ROOT/'r38-r2-t01-lease-wait-successor-v1'
CAND=ROOT/'r38-r2-t01-lease-wait-candidate-v1/candidate.sh'
ATTEMPTS=CAND.parent/'attempts'
ANCHOR=L.ANCHOR;AUTH=L.AUTH;CLAIM=L.ORIGINAL_CLAIM
OLD_SHA='0dc807cba1eb7f4a59b91b5370ebeec56a45824d158b37bac3655b2c86bfaa15'
CAND_SHA='c1db2fc8d5fe9409ad55d7a62d016321c8978542b0b7812b0da34dbebd2a4a6f'
CP15='b31dab75c18156914f797b3a07ce8f4e5f157dcd48d8532a38fc6b88fcf7f957'
OWNER_ID=7536693669;HOLD_ID=7536661074;CP15_ID=7536602228
SCRIPTS={'lease_wait_successor.py','dispatch_lease_wait_successor.py','launch_lease_wait_successor.py'}
def units(consumed):
 assert 15<=consumed<38
 h=f'r38-r2-t01-repair-g3-{consumed+1:02d}-s2'
 return 'lease-'+h,h
def verify(tmp,h):
 p0,ph0=L.verify(tmp,h);assert ph0==OLD_SHA
 rev=old.ref(BRANCH);a=old.json_at(DIR+'/active-lease-wait-successor.json',rev)
 assert a['status']=='ACTIVE_T01_BOUNDED_PRELEASE_WAIT' and a['claim_id']==CLAIM
 head,tree=a['review_head'],a['review_tree']
 assert old.gh(f'repos/{old.REPO}/git/commits/{head}')['tree']['sha']==tree
 prop=tmp/'lease-wait-successor.json';prop.write_bytes(old.content(DIR+'/lease-wait-successor.json',head))
 assert old.content(DIR+'/lease-wait-successor.json',rev)==prop.read_bytes()
 p=read(prop);ph=sha(prop)
 assert a['proposal_sha256']==ph and p['status']=='PROPOSED_T01_BOUNDED_PRELEASE_WAIT_NOT_ACTIVE'
 assert (p['anchor_sha256'],p['authority_sha256'],p['checkpoint_sha256'],p['previous_successor_sha256'])==(ANCHOR,AUTH,CP15,OLD_SHA)
 assert (p['claim_id'],p['cap'],p['consumed_before'],p['remaining'],p['checkpoint_comment'],p['hold_comment'],p['owner_comment'])==(CLAIM,38,15,23,CP15_ID,HOLD_ID,OWNER_ID)
 assert p['bound_plan_sha256']==PLAN_SHA and p['candidate_sha256']==CAND_SHA and p['wait_ms']==30000
 assert set(p['runtime_scripts'])==SCRIPTS
 assert a['owner_id']==OWNER_ID
 own=old.comment(OWNER_ID,30);o=old.fields(own['body'])
 assert own['user']['login']==old.REPO.split('/')[0]
 assert o=={'OUTPUT_LABEL':'MT_PRUNING_R38_R2_T01_PRELEASE_CONTENTION_OWNER_REPAIR_AUTHORIZATION','OWNER_SCOPE':'BOUNDED_PREACQUISITION_RECOVERY_ONLY','PREVIOUS_HOLD':str(HOLD_ID),'PREVIOUS_PROPOSAL':'7536677043','CLAIM_ID':str(CLAIM),'CAP':'38','CONSUMED':'15','REMAINING':'23','CHECKPOINT_SHA256':CP15}
 rv=old.comment(a['review_id'],30);r=old.fields(rv['body'])
 assert rv['id']>OWNER_ID
 assert r['OUTPUT_LABEL']=='MT_PRUNING_R38_R2_T01_BOUNDED_PRELEASE_WAIT_INDEPENDENT_ACCEPTANCE'
 assert r['VERDICT']=='ACCEPT_SCOPED' and all(r[k]=='0' for k in ('P0','P1','P2'))
 assert (r['EXACT_HEAD'],r['EXACT_TREE'],r['SUCCESSOR_SHA256'])==(head,tree,ph)
 for n,d in p['runtime_scripts'].items():
  path='scripts/r38_r2/t01/'+n;q=tmp/n;q.write_bytes(old.content(path,head))
  assert sha(q)==d and old.content(path,rev)==q.read_bytes()
 for n,d in p['evidence_sha256'].items():
  raw=old.content(DIR+'/'+n,head)
  assert hashlib.sha256(raw).hexdigest()==d and old.content(DIR+'/'+n,rev)==raw
 assert p['evidence_sha256']['candidate.sh']==CAND_SHA
 hold=old.comment(HOLD_ID,96)
 assert hashlib.sha256(hold['body'].encode()).hexdigest()==p['hold_body_sha256']
 cp=old.comment(CP15_ID,96)
 assert cp['body'].startswith('MT_PRUNING_R38_R2_T01_CANONICAL_EXECUTION_CHECKPOINT\n')
 x=json.loads(cp['body'].split('\n',1)[1])
 assert (x['checkpoint_sha256'],x['anchor_sha256'],x['authority_sha256'],x['consumed'],x['events'],x['completed'],x['hold'],x['next'])==(CP15,ANCHOR,AUTH,15,12,6,False,'direct_repaired__engram_off')
 return p,ph
def checkpoints(h,ph):
 cs=old.checkpoint_comments(h)
 assert len(cs)>=7
 assert (cs[0]['checkpoint_sha256'],cs[0]['consumed'],cs[0]['events'])==(L.INITIAL_CP,9,0)
 assert all(x['anchor_sha256']==ANCHOR and x['authority_sha256']==AUTH for x in cs)
 for a,b in zip(cs,cs[1:]):
  assert b['events']==a['events']+2 and b['consumed']==a['consumed']+1
  assert b['lease_successor_sha256']==(OLD_SHA if b['consumed']<=15 else ph)
  if b['consumed']>15:
   u,holder=units(b['consumed']-1)
   assert b['lease_release']['unit']==u and b['lease_release']['holder']==holder
   assert b['lease_release']['rc']==0 and b['lease_release']['tree_terminated'] is True
   assert len(b['prelease_attempt_sha256'])==64
 assert cs[6]['checkpoint_sha256']==CP15 and cs[6]['completed']==6 and not cs[6]['hold']
 return cs[-1]
def pin_local(p,ph,tmp):
 L.pin_local(read(tmp/'lease-successor.json'),OLD_SHA)
 assert sha(S3/'lease-wait-successor.json')==ph
 assert all(sha(S3/n)==d for n,d in p['runtime_scripts'].items())
 assert sha(CAND)==CAND_SHA and sha(CONTROL/'anchor.json')==ANCHOR and sha(CONTROL/'authority.json')==AUTH
 # Prove the failed old identity has no successful or refused acquisition record.
 u,h=L.units(15);L.history(u,h,'unused')
 fields=subprocess.check_output(['systemctl','--user','show',u+'.service','-p','MainPID','-p','ActiveState','-p','SubState'],text=True)
 assert 'MainPID=0' in fields and 'ActiveState=inactive' in fields and 'SubState=dead' in fields
 assert subprocess.check_output(['journalctl','--user','-u',u+'.service','--no-pager','-o','cat','-q'],text=True).strip()==''
def attempt(unit,holder,phase):
 p=ATTEMPTS/unit
 if phase=='unused':
  assert not p.exists();L.history(unit,holder,'unused');return
 f=p/'events.ndjson';rows=[json.loads(x) for x in f.read_text().splitlines()]
 assert all(x['unit']==unit and x['holder']==holder for x in rows)
 expected=['PRELEASE_BEGIN','LOCKS_ACQUIRED']+(['LEASE_TERMINAL'] if phase=='released' else [])
 assert [x['event'] for x in rows]==expected
 assert rows[0]['reason']=='bounded_wait_30s' and rows[1]['reason']=='all_four_postlock_pass'
 if phase=='released':assert rows[-1]['reason']=='rc=0 tree=true'
 return sha(f)
def lease_check(unit,holder):
 assert sha(CAND)==CAND_SHA
 attempt(unit,holder,'active')
 return L.lease_check(unit,holder)
