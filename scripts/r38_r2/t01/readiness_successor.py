"""Additive readiness-only maintenance, original model execution body unchanged."""
import pathlib as P,json,hashlib,subprocess,sys,re
sys.path.append('/home/cc/.cache/mt-pruning/r38-r2-t01-lease-wait-successor-v1')
sys.path.append('/home/cc/.cache/mt-pruning/r38-r2-t01-lease-successor-v1')
import lease_wait_successor as W
import readiness_probe as R
L=W.L;old=W.old
from execution_authority import ROOT,CONTROL,RESULT,SHARED,sha,read,PLAN_SHA
ANCHOR=W.ANCHOR;AUTH=W.AUTH;CLAIM=W.CLAIM
PREV='e498e7a8d41a88999a8629c6c881ac0211f673588552d2142c8c3a1336cc735e'
CP18='1df54ebf922c35d3e5737894db591b1be77386511ba26e47a153a73e37917b92'
FAIL19='6310ef93e54fba751604754ba3878d13a1d82c02debf38866d3beb8d512e93b9'
OWNER_ID=7537495842;HOLD_ID=7537435028;CP18_ID=7537365817
BRANCH='research/r38-r2-t01-readiness-v1';DIR='docs/research/r38-r2/t01/readiness-delta'
STAGE4=ROOT/'r38-r2-t01-readiness-successor-v1'
CAND=ROOT/'r38-r2-t01-readiness-candidate-v1/candidate.sh'
ATTEMPTS=CAND.parent/'attempts'
CAND_SHA='e281a780eb97bcb79e95a6f7adfe1848fc6bf946838b7035355f88875db72ce8'
SCRIPTS={'readiness_probe.py','readiness_successor.py','dispatch_readiness_successor.py','launch_readiness_successor.py'}
def units(consumed):
 assert 18<=consumed<38
 if consumed==18:
  h='r38-r2-t01-repair-g3-19-s3';return 'lease-'+h,h
 return W.units(consumed)
def verify(tmp,h):
 prev,ph0=W.verify(tmp,h);assert ph0==PREV
 rev=old.ref(BRANCH);a=old.json_at(DIR+'/active-readiness-successor.json',rev)
 assert a['status']=='ACTIVE_T01_READINESS_BEFORE_ATTEMPT' and a['claim_id']==CLAIM
 head,tree=a['review_head'],a['review_tree']
 assert old.gh(f'repos/{old.REPO}/git/commits/{head}')['tree']['sha']==tree
 prop=tmp/'readiness-successor.json';prop.write_bytes(old.content(DIR+'/readiness-successor.json',head))
 assert old.content(DIR+'/readiness-successor.json',rev)==prop.read_bytes()
 p=read(prop);ph=sha(prop)
 assert a['proposal_sha256']==ph and p['status']=='PROPOSED_T01_READINESS_BEFORE_ATTEMPT_NOT_ACTIVE'
 assert (p['anchor_sha256'],p['authority_sha256'],p['checkpoint_sha256'],p['previous_successor_sha256'])==(ANCHOR,AUTH,CP18,PREV)
 assert (p['claim_id'],p['cap'],p['consumed_before'],p['remaining'],p['checkpoint_comment'],p['hold_comment'],p['owner_comment'])==(CLAIM,38,18,20,CP18_ID,HOLD_ID,OWNER_ID)
 assert p['bound_plan_sha256']==PLAN_SHA and p['candidate_sha256']==CAND_SHA and p['old_slot19_attempt_sha256']==FAIL19
 assert p['wait_seconds']==R.WAIT_SECONDS and p['poll_seconds']==R.INTERVAL and p['load_max']==R.LOAD_MAX and p['min_free_bytes']==R.MIN_FREE and p['lock_wait_ms']==30000
 assert a['owner_id']==OWNER_ID and set(p['runtime_scripts'])==SCRIPTS
 own=old.comment(OWNER_ID,30);o=old.fields(own['body'])
 assert own['user']['login']==old.REPO.split('/')[0]
 assert o=={'OUTPUT_LABEL':'MT_PRUNING_R38_R2_T01_READINESS_OWNER_REPAIR_AUTHORIZATION','OWNER_SCOPE':'READINESS_BEFORE_ATTEMPT_SLOT19_RECOVERY_ONLY','PREVIOUS_HOLD':str(HOLD_ID),'PREVIOUS_PROPOSAL':'7537439615','CLAIM_ID':str(CLAIM),'CAP':'38','CONSUMED':'18','REMAINING':'20','CHECKPOINT_SHA256':CP18}
 rv=old.comment(a['review_id'],30);r=old.fields(rv['body'])
 assert rv['id']>OWNER_ID and r['OUTPUT_LABEL']=='MT_PRUNING_R38_R2_T01_READINESS_INDEPENDENT_ACCEPTANCE'
 assert r['VERDICT']=='ACCEPT_SCOPED' and all(r[k]=='0' for k in ('P0','P1','P2'))
 assert (r['EXACT_HEAD'],r['EXACT_TREE'],r['SUCCESSOR_SHA256'])==(head,tree,ph)
 for n,d in p['runtime_scripts'].items():
  path='scripts/r38_r2/t01/'+n;q=tmp/n;q.write_bytes(old.content(path,head))
  assert sha(q)==d and old.content(path,rev)==q.read_bytes()
 for n,d in p['evidence_sha256'].items():
  raw=old.content(DIR+'/'+n,head)
  assert hashlib.sha256(raw).hexdigest()==d and old.content(DIR+'/'+n,rev)==raw
 assert p['evidence_sha256']['candidate.sh']==CAND_SHA
 assert hashlib.sha256(old.comment(HOLD_ID,96)['body'].encode()).hexdigest()==p['hold_body_sha256']
 cp=old.comment(CP18_ID,96);assert cp['body'].startswith('MT_PRUNING_R38_R2_T01_CANONICAL_EXECUTION_CHECKPOINT\n')
 x=json.loads(cp['body'].split('\n',1)[1])
 assert (x['checkpoint_sha256'],x['anchor_sha256'],x['authority_sha256'],x['consumed'],x['events'],x['completed'],x['hold'],x['next'])==(CP18,ANCHOR,AUTH,18,18,9,False,'direct_repaired__loop_zero')
 return p,ph
def checkpoints(h,ph):
 cs=old.checkpoint_comments(h);assert len(cs)>=10
 assert (cs[0]['checkpoint_sha256'],cs[0]['consumed'],cs[0]['events'])==(L.INITIAL_CP,9,0)
 assert all(x['anchor_sha256']==ANCHOR and x['authority_sha256']==AUTH for x in cs)
 for a,b in zip(cs,cs[1:]):
  c=b['consumed'];assert b['events']==a['events']+2 and c==a['consumed']+1
  assert b['lease_successor_sha256']==(W.OLD_SHA if c<=15 else PREV if c<=18 else ph)
  if c>15:
   u,holder=(W.units if c<=18 else units)(c-1)
   assert b['lease_release']['unit']==u and b['lease_release']['holder']==holder
   assert b['lease_release']['rc']==0 and b['lease_release']['tree_terminated'] is True
   assert re.fullmatch('[0-9a-f]{64}',b['prelease_attempt_sha256'])
   if c>=19:assert re.fullmatch('[0-9a-f]{64}',b['readiness_sha256'])
 assert cs[6]['checkpoint_sha256']==W.CP15 and cs[6]['completed']==6 and not cs[6]['hold']
 assert cs[9]['checkpoint_sha256']==CP18 and cs[9]['completed']==9 and not cs[9]['hold']
 return cs[-1]
def absent_unit(u):
 fields=subprocess.check_output(['systemctl','--user','show',u+'.service','-p','MainPID','-p','ActiveState','-p','SubState'],text=True)
 assert 'MainPID=0' in fields and 'ActiveState=inactive' in fields and 'SubState=dead' in fields
 assert subprocess.check_output(['journalctl','--user','-u',u+'.service','--no-pager','-o','cat','-q'],text=True).strip()==''
def pin_local(p,ph,tmp):
 W.pin_local(read(tmp/'lease-wait-successor.json'),PREV,tmp)
 assert sha(STAGE4/'readiness-successor.json')==ph
 assert all(sha(STAGE4/n)==d for n,d in p['runtime_scripts'].items())
 assert sha(CAND)==CAND_SHA and sha(CONTROL/'anchor.json')==ANCHOR and sha(CONTROL/'authority.json')==AUTH
 u,h=W.units(18);f=W.ATTEMPTS/u/'events.ndjson'
 assert sha(f)==FAIL19
 rows=[json.loads(x) for x in f.read_text().splitlines()]
 assert [x['event'] for x in rows]==['PRELEASE_BEGIN','PRELEASE_REFUSED'] and rows[-1]['reason']=='precheck_busy_or_unknown'
 assert all(x['unit']==u and x['holder']==h for x in rows)
 L.history(u,h,'unused');absent_unit(u)
def attempt(unit,holder,phase):
 p=ATTEMPTS/unit
 if phase=='unused':
  assert not p.exists() and not (W.ATTEMPTS/unit).exists()
  L.history(unit,holder,'unused');absent_unit(unit);return
 f=p/'events.ndjson';rows=[json.loads(x) for x in f.read_text().splitlines()]
 assert all(x['unit']==unit and x['holder']==holder for x in rows)
 assert [x['event'] for x in rows]==['PRELEASE_BEGIN','LOCKS_ACQUIRED']+(['LEASE_TERMINAL'] if phase=='released' else [])
 assert rows[0]['reason']=='readiness_and_locks_pass' and rows[1]['reason']=='all_four_postlock_pass'
 if phase=='released':assert rows[-1]['reason']=='rc=0 tree=true'
 readiness=p/'readiness.ndjson';obs=[json.loads(x) for x in readiness.read_text().splitlines()]
 assert len(obs)>=2 and all(x['ready']==(not R.classify(x)) for x in obs)
 assert obs[-1]['ready'] and obs[-2]['ready']
 return sha(f),sha(readiness)
def lease_check(unit,holder):
 assert sha(CAND)==CAND_SHA;attempt(unit,holder,'active')
 return L.lease_check(unit,holder)
